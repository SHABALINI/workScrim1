# -*- coding: utf-8 -*-
"""
analyze.py — поиск нетипичного поведения заявок на закупку.
Запуск:  python analyze.py
Вход:    students.csv  (в той же папке)
Выход:   anomalies.csv, summary_by_type.csv, route_patterns.csv,
         norm_stats.json, checks_log.txt
Требования: Python 3.10+, pandas.
"""

import json
import logging
from collections import Counter, defaultdict
from datetime import datetime, timedelta

import pandas as pd

# ---------------------------------------------------------------------------
# 0. Настройки
# ---------------------------------------------------------------------------
CSV_IN = "students.csv"
CUTOFF = pd.Timestamp("2026-07-01T00:00:00+03:00")   # срез наблюдения
WORK_START = 9      # 09:00
WORK_END = 18       # 18:00
P_LOW, P_HIGH = 0.01, 0.99   # коридор для длительностей и сумм

logging.basicConfig(
    filename="checks_log.txt", filemode="w", level=logging.INFO,
    format="%(message)s", encoding="utf-8",
)
log = logging.getLogger()

# Ожидаемая роль для каждого этапа (по бизнес-схеме из task.md)
EXPECTED_ROLE = {
    "Проверка заявки": "specialist",
    "Согласование руководителем": "manager",
    "Согласование бюджета": "finance",
    "Проверка договора": "legal",
    "Исполнение заявки": "procurement",
    "Доработка заявки": "requester",
    "Внеплановая проверка": "auditor",
    "Регистрация заявки": "system",   # auto-этап
    "Завершение": None,               # процессное, роли нет
}

# Обязательные этапы успешной заявки по типам (ActivityName)
REQUIRED_STAGES = {
    "standard": ["Проверка заявки", "Согласование руководителем",
                 "Согласование бюджета", "Исполнение заявки"],
    "urgent":   ["Проверка заявки", "Согласование руководителем",
                 "Согласование бюджета", "Исполнение заявки"],
    "contract": ["Проверка заявки", "Согласование руководителем",
                 "Согласование бюджета", "Проверка договора",
                 "Исполнение заявки"],
}


# ---------------------------------------------------------------------------
# 1. Загрузка и базовые проверки
# ---------------------------------------------------------------------------
def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], utc=True).dt.tz_convert("Europe/Moscow")
    df["EventIndex"] = df["EventIndex"].astype(int)
    df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")
    # EventId и TaskId могут быть пустыми у авто-событий — это норма
    log.info(f"Строк: {len(df)}, процессов: {df['ProcessInstanceId'].nunique()}")
    log.info(f"Типы: {df['RequestType'].value_counts().to_dict()}")
    log.info(f"EventType: {df['EventType'].value_counts().to_dict()}")
    log.info(f"Диапазон: {df['Timestamp'].min()} .. {df['Timestamp'].max()}")
    log.info(f"EventId уникальны: {df['EventId'].is_unique}")
    return df


def build_process_tables(df: pd.DataFrame):
    """Возвращает (tasks, procs):
    tasks — по одному заданию (TaskId): создание, закрытие, длительность, роль.
    procs — по одному процессу: тип, маршрут, метрики.
    """
    # --- задания ---
    created = df[df.EventType == "task_created"][
        ["ProcessInstanceId", "TaskId", "ActivityName", "Timestamp", "EventIndex"]
    ].rename(columns={"Timestamp": "created_ts", "EventIndex": "created_idx"})
    completed = df[df.EventType == "task_completed"][
        ["ProcessInstanceId", "TaskId", "ActivityName", "Timestamp", "UserId",
         "Role", "Result", "EventIndex"]
    ].rename(columns={"Timestamp": "completed_ts", "EventIndex": "completed_idx",
                      "UserId": "completed_by", "Role": "completed_role"})

    # одно задание может (ошибочно) закрываться >1 раза — берём первое закрытие,
    # но фиксируем count для правила A4
    comp_counts = completed.groupby("TaskId").size().rename("n_completions")
    completed_first = completed.sort_values("completed_idx").drop_duplicates("TaskId", keep="first")

    tasks = created.merge(completed_first, on=["ProcessInstanceId", "TaskId", "ActivityName"],
                          how="outer", suffixes=("", "_c"))
    tasks = tasks.merge(comp_counts, on="TaskId", how="left")
    tasks["n_completions"] = tasks["n_completions"].fillna(0).astype(int)
    tasks["duration_cal"] = tasks["completed_ts"] - tasks["created_ts"]
    tasks["duration_min"] = tasks["duration_cal"].dt.total_seconds() / 60

    # рабочая длительность: считаем только минуты в пн-пт 09:00-18:00
    def work_minutes(row):
        if pd.isna(row["created_ts"]) or pd.isna(row["completed_ts"]):
            return None
        return _work_minutes(row["created_ts"], row["completed_ts"])
    tasks["duration_work_min"] = tasks.apply(work_minutes, axis=1)
    rt_map = df.groupby("ProcessInstanceId")["RequestType"].first()
    tasks["RequestType"] = tasks["ProcessInstanceId"].map(rt_map)
    return tasks, completed


def _work_minutes(start: pd.Timestamp, end: pd.Timestamp) -> float:
    """Минуты пересечения [start, end] с рабочим календарём пн-пт 09:00-18:00."""
    if end <= start:
        return 0.0
    total = 0.0
    cur = start
    while cur < end:
        if cur.weekday() < 5:  # пн-пт
            day_start = cur.replace(hour=WORK_START, minute=0, second=0, microsecond=0)
            day_end = cur.replace(hour=WORK_END, minute=0, second=0, microsecond=0)
            seg_start = max(cur, day_start)
            seg_end = min(end, day_end)
            if seg_end > seg_start:
                total += (seg_end - seg_start).total_seconds() / 60
        cur = (cur + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return total


def build_processes(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pid, g in df.groupby("ProcessInstanceId", sort=False):
        g = g.sort_values("EventIndex")
        rtype = g["RequestType"].iloc[0]
        amount = g["Amount"].iloc[0]
        route = g["ActivityName"].tolist()
        last = g.iloc[-1]
        completed_row = g[g.EventType == "process_completed"]
        rows.append({
            "ProcessInstanceId": pid,
            "RequestType": rtype,
            "Amount": amount,
            "route": route,
            "n_events": len(g),
            "start_ts": g["Timestamp"].iloc[0],
            "last_ts": last["Timestamp"],
            "last_event": last["EventType"],
            "last_result": last["Result"] if pd.notna(last["Result"]) else "",
            "finished": len(completed_row) > 0,
            "final_result": completed_row["Result"].iloc[0] if len(completed_row) else "",
            "has_auto_reg": "automatic_completed" in g["EventType"].values,
            "return_count": int((g["Result"] == "return").sum()),
            "reject_count": int((g["Result"] == "reject").sum()),
            "has_auditor": "Внеплановая проверка" in route,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. Норма: распределения по этапам и типам
# ---------------------------------------------------------------------------
def compute_norms(tasks: pd.DataFrame) -> dict:
    norms = {}
    t = tasks.dropna(subset=["duration_min"])
    t = t[t["duration_min"] > 0]          # нули — отдельный паттерн (A7), не норма
    for (rtype, act), g in t.groupby(["RequestType", "ActivityName"]):
        d = g.drop_duplicates("TaskId")["duration_min"]
        if len(d) < 5:
            continue
        p01 = float(d.quantile(P_LOW))
        p99 = float(d.quantile(P_HIGH))
        norms[f"{rtype}|{act}"] = {
            "n": int(len(d)),
            "median": float(d.median()),
            "p01": p01,
            "p99": p99,
            "low_gate": p01 * 0.8,        # запас 20% снизу
            "high_gate": p99 * 1.2,       # запас 20% сверху
            "max": float(d.max()),
        }
    return norms


def compute_amount_norms(procs: pd.DataFrame) -> dict:
    norms = {}
    for rtype, g in procs.groupby("RequestType"):
        a = g["Amount"].dropna()
        if len(a) < 5:
            continue
        p01 = float(a.quantile(P_LOW))
        p99 = float(a.quantile(P_HIGH))
        norms[rtype] = {
            "n": int(len(a)),
            "median": float(a.median()),
            "p01": p01,
            "p99": p99,
            "low_gate": p01 * 0.8,
            "high_gate": p99 * 1.2,
            "min": float(a.min()),
            "max": float(a.max()),
        }
    return norms


# ---------------------------------------------------------------------------
# 3. Правила A1–A15
# ---------------------------------------------------------------------------
def find_anomalies(df, tasks, procs, norms, amount_norms) -> list[dict]:
    out = []

    def add(pid, atype, expl):
        out.append({"ProcessInstanceId": pid, "AnomalyType": atype, "Explanation": expl})

    P = procs.set_index("ProcessInstanceId")

    # --- A1: нарушение порядка этапов ---
    ORDER = ["Проверка заявки", "Согласование руководителем",
             "Согласование бюджета", "Проверка договора", "Исполнение заявки"]
    for pid, g in df.groupby("ProcessInstanceId"):
        g = g.sort_values("EventIndex")
        pos = {}
        for act in ORDER:
            idx = g.index[g["ActivityName"] == act].tolist()
            if idx:
                pos[act] = g.loc[idx[0], "EventIndex"]
        seq = [a for a in ORDER if a in pos]
        for i in range(len(seq) - 1):
            if pos[seq[i]] > pos[seq[i + 1]]:
                add(pid, "Нарушение порядка этапов",
                    f"'{seq[i]}' (EventIndex {pos[seq[i]]}) идёт после "
                    f"'{seq[i + 1]}' (EventIndex {pos[seq[i + 1]]}), хотя должен раньше")

    # --- A2: пропуск обязательного этапа у fulfilled ---
    for pid, row in P[P["finished"] & (P["final_result"] == "fulfilled")].iterrows():
        for act in REQUIRED_STAGES.get(row["RequestType"], []):
            if act not in row["route"]:
                add(pid, "Пропуск обязательного этапа",
                    f"Заявка {row['RequestType']} завершена fulfilled, но нет этапа '{act}'")

    # --- A3: роль не соответствует этапу ---
    t = tasks.dropna(subset=["completed_role"])
    for _, r in t.iterrows():
        exp = EXPECTED_ROLE.get(r["ActivityName"])
        if exp and r["completed_role"] != exp:
            add(r["ProcessInstanceId"], "Роль не соответствует этапу",
                f"'{r['ActivityName']}' закрыт ролью '{r['completed_role']}', "
                f"ожидалась '{exp}' (TaskId {r['TaskId']})")

    # --- A4: двойное закрытие задания ---
    for _, r in tasks[tasks["n_completions"] > 1].iterrows():
        add(r["ProcessInstanceId"], "Двойное закрытие задания",
            f"TaskId {r['TaskId']} ('{r['ActivityName']}') закрыт {r['n_completions']} раз(а)")

    # --- A5: закрытие без создания ---
    for _, r in tasks[tasks["created_ts"].isna()].iterrows():
        add(r["ProcessInstanceId"], "Задание без создания",
            f"TaskId {r['TaskId']} ('{r['ActivityName']}') закрыт, но task_created отсутствует")

    # --- A6: длительность вне коридора с запасом 20% (нули пропускаем) ---
    for _, r in tasks.dropna(subset=["duration_min"]).iterrows():
        if r["n_completions"] != 1 or r["duration_min"] == 0:
            continue
        n = norms.get(f"{r['RequestType']}|{r['ActivityName']}")
        if not n:
            continue
        if r["duration_min"] > n["high_gate"]:
            add(r["ProcessInstanceId"], "Длительность выше нормы",
                f"'{r['ActivityName']}' длился {r['duration_min']:.0f} мин, "
                f"порог {n['high_gate']:.0f} мин (P99={n['p99']:.0f}, медиана {n['median']:.0f})")
        elif r["duration_min"] < n["low_gate"]:
            add(r["ProcessInstanceId"], "Длительность ниже нормы",
                f"'{r['ActivityName']}' длился {r['duration_min']:.0f} мин, "
                f"порог {n['low_gate']:.0f} мин (P1={n['p01']:.0f}, медиана {n['median']:.0f})")

    # --- A7: аномально быстрое закрытие (все этапы за секунды, в рабочее время) ---
    for _, r in tasks.dropna(subset=["duration_min"]).iterrows():
        if r["n_completions"] != 1:
            continue
        if r["duration_min"] < 1 and pd.notna(r["created_ts"]) \
                and r["created_ts"].weekday() < 5 \
                and WORK_START <= r["created_ts"].hour < WORK_END:
            add(r["ProcessInstanceId"], "Аномально быстрое закрытие",
                f"'{r['ActivityName']}' закрыт за {r['duration_min']*60:.0f} сек "
                f"в рабочее время (TaskId {r['TaskId']})")

    # --- A8: закрытие в нерабочее время / выходной (<2% случаев для этапа) ---
    t2 = tasks.dropna(subset=["completed_ts"]).copy()
    t2["offhours"] = t2["completed_ts"].apply(
        lambda x: x.weekday() >= 5 or not (WORK_START <= x.hour < WORK_END))
    share = t2.groupby("ActivityName")["offhours"].mean()
    for _, r in t2[t2["offhours"]].iterrows():
        act = r["ActivityName"]
        if share.get(act, 0) < 0.02:
            add(r["ProcessInstanceId"], "Закрытие в нерабочее время",
                f"'{act}' закрыт {r['completed_ts']:%Y-%m-%d %H:%M} "
                f"(выходной/вне 09–18); для этапа это <2% случаев")

    # --- A9: незавершённый процесс, возраст >> P99 времени жизни ---
    life = []
    for _, r in P[P["finished"]].iterrows():
        life.append((r["RequestType"], (r["last_ts"] - r["start_ts"]).total_seconds() / 3600))
    life_df = pd.DataFrame(life, columns=["RequestType", "hours"])
    life_p99 = life_df.groupby("RequestType")["hours"].quantile(P_HIGH).to_dict()
    for pid, r in P[~P["finished"]].iterrows():
        age_h = (CUTOFF - r["start_ts"]).total_seconds() / 3600
        p99 = life_p99.get(r["RequestType"])
        if p99 and age_h > p99 * 2:          # запас: вдвое больше P99
            add(pid, "Долго открытая заявка",
                f"Не завершена; возраст {age_h:.0f} ч, P99 жизни {r['RequestType']} = {p99:.0f} ч "
                f"(в {age_h/p99:.0f} раз больше); последнее событие — '{r['last_event']}'")

    # --- A10: сумма вне коридора с запасом 20% ---
    for pid, r in P.iterrows():
        n = amount_norms.get(r["RequestType"])
        if not n or pd.isna(r["Amount"]):
            continue
        if r["Amount"] <= 0:
            add(pid, "Некорректная сумма", f"Amount = {r['Amount']}")
        elif r["Amount"] > n["high_gate"] or r["Amount"] < n["low_gate"]:
            add(pid, "Сумма вне нормы",
                f"Amount = {r['Amount']:.2f}, порог [{n['low_gate']:.2f}, "
                f"{n['high_gate']:.2f}] для {r['RequestType']} "
                f"(медиана {n['median']:.2f})")

    # --- A12: auditor в нетипичном месте ---
    for pid, g in df.groupby("ProcessInstanceId"):
        g = g.sort_values("EventIndex")
        aud = g[g["ActivityName"] == "Внеплановая проверка"]
        if len(aud) == 0:
            continue
        aud_idx = aud["EventIndex"].iloc[0]
        mgr = g[g["ActivityName"] == "Согласование руководителем"]
        bud = g[g["ActivityName"] == "Согласование бюджета"]
        ok = (len(mgr) and len(bud)
              and mgr["EventIndex"].min() < aud_idx < bud["EventIndex"].min())
        if not ok:
            add(pid, "Внеплановая проверка в нетипичном месте",
                f"'Внеплановая проверка' (EventIndex {aud_idx}) не между "
                f"согласованием руководителя и бюджетом")

    # --- A13: возврат без доработки / доработка без возврата ---
    for pid, g in df.groupby("ProcessInstanceId"):
        g = g.sort_values("EventIndex")
        rets = g[(g["EventType"] == "task_completed") & (g["Result"] == "return")]
        dor = g[g["ActivityName"] == "Доработка заявки"]
        if len(rets) and len(dor) == 0:
            add(pid, "Возврат без доработки",
                f"Есть return (EventIndex {rets['EventIndex'].tolist()}), но нет 'Доработка заявки'")
        if len(dor) and len(rets) == 0:
            add(pid, "Доработка без возврата",
                f"Есть 'Доработка заявки' (EventIndex {dor['EventIndex'].tolist()}), но нет return")

    # --- A14: fulfilled без исполнения ---
    for pid, r in P[P["finished"] & (P["final_result"] == "fulfilled")].iterrows():
        if "Исполнение заявки" not in r["route"]:
            add(pid, "Завершение без исполнения",
                "process_completed(fulfilled), но нет 'Исполнение заявки'")

    # --- A15 (остаток): закрытие раньше создания ---
    for _, r in tasks.dropna(subset=["created_ts", "completed_ts"]).iterrows():
        if r["completed_ts"] < r["created_ts"]:
            add(r["ProcessInstanceId"], "Закрытие раньше создания",
                f"TaskId {r['TaskId']}: completed_ts < created_ts")

    return out


# ---------------------------------------------------------------------------
# 4. Сохранение и сводки
# ---------------------------------------------------------------------------
def save_all(df, tasks, procs, norms, amount_norms, anomalies):
    # anomalies.csv
    an = pd.DataFrame(anomalies)
    if an.empty:
        an = pd.DataFrame(columns=["ProcessInstanceId", "AnomalyType", "Explanation"])
    # убираем полные дубли
    an = an.drop_duplicates()
    an.to_csv("anomalies.csv", index=False, encoding="utf-8", quoting=1)  # quoting=1 = QUOTE_ALL

    # summary_by_type.csv
    rows = []
    for rtype, g in procs.groupby("RequestType"):
        rows.append({
            "RequestType": rtype,
            "processes": len(g),
            "finished": int(g["finished"].sum()),
            "fulfilled": int((g["final_result"] == "fulfilled").sum()),
            "rejected": int((g["final_result"] == "rejected").sum()),
            "with_return": int((g["return_count"] > 0).sum()),
            "with_auditor": int(g["has_auditor"].sum()),
        })
    pd.DataFrame(rows).to_csv("summary_by_type.csv", index=False, encoding="utf-8-sig")

    # route_patterns.csv
    pat = procs.copy()
    def canon(route):
        seen, out_ = set(), []
        for a in route:
            if a in seen:
                continue
            seen.add(a); out_.append(a)
        return " → ".join(out_)
    pat["canon"] = pat["route"].apply(canon)
    pat.groupby(["RequestType", "canon"]).size().reset_index(name="n") \
        .sort_values(["RequestType", "n"], ascending=[True, False]) \
        .to_csv("route_patterns.csv", index=False, encoding="utf-8-sig")

    # norm_stats.json
    with open("norm_stats.json", "w", encoding="utf-8") as f:
        json.dump({"durations": norms, "amounts": amount_norms,
                   "cutoff": str(CUTOFF),
                   "p_low": P_LOW, "p_high": P_HIGH}, f,
                  ensure_ascii=False, indent=2)

    # лог по критериям
    if len(an):
        counts = an["AnomalyType"].value_counts().to_dict()
        log.info("\n=== Кандидаты по типам ===")
        for k, v in counts.items():
            log.info(f"{k}: {v}")
        log.info(f"\nВсего строк: {len(an)}, процессов с аномалиями: "
                 f"{an['ProcessInstanceId'].nunique()}")
    else:
        log.info("Аномалий не найдено")


def main():
    df = load(CSV_IN)
    tasks, _ = build_process_tables(df)
    procs = build_processes(df)
    norms = compute_norms(tasks)
    amount_norms = compute_amount_norms(procs)
    log.info(f"\nЭтапов с нормами: {len(norms)}")
    anomalies = find_anomalies(df, tasks, procs, norms, amount_norms)
    save_all(df, tasks, procs, norms, amount_norms, anomalies)
    print("Готово. Файлы: anomalies.csv, summary_by_type.csv, "
          "route_patterns.csv, norm_stats.json, checks_log.txt")


if __name__ == "__main__":
    main()