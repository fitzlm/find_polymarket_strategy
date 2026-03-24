"""
Flip入场策略 × 不同盈利比例 详细统计
====================================
反转已发生后立即入场(direction flip), 无确认.
分别测试盈利比例 60%, 70%, 80%, 90%.
"""

import psycopg2
import pandas as pd
import numpy as np
from collections import defaultdict
import warnings
warnings.filterwarnings("ignore")


def fetch_1s():
    conn = psycopg2.connect(dbname="trading_bot", user="fitztalbot",
                            password="fitz-1992", host="localhost",
                            sslmode="disable")
    df = pd.read_sql("""
        SELECT time, open, close FROM klines
        WHERE symbol='BTCUSDT' AND interval='1s'
        ORDER BY time ASC
    """, conn, parse_dates=["time"])
    conn.close()
    df["time"] = df["time"].dt.tz_convert("Asia/Shanghai")
    return df


def build_bars(df_1s):
    df = df_1s.copy()
    df["bar_5m"] = df["time"].dt.floor("5min")
    bars = []
    for bar_time, grp in df.groupby("bar_5m"):
        if len(grp) < 250:
            continue
        o = grp.iloc[0]["open"]
        c = grp.iloc[-1]["close"]
        final_dir = 1 if c > o else (-1 if c < o else 0)
        snaps = {}
        for sec in range(300, 0, -1):
            t = bar_time + pd.Timedelta(seconds=sec)
            before = grp[grp["time"] <= t]
            if len(before) == 0:
                continue
            price = before.iloc[-1]["close"]
            spread = price - o
            snaps[sec] = {
                "price": price, "spread": spread,
                "dir": 1 if spread > 0 else (-1 if spread < 0 else 0),
            }
        bars.append({
            "time": bar_time, "open": o, "close": c,
            "final_dir": final_dir, "snaps": snaps,
            "date": bar_time.date(), "hour": bar_time.hour,
        })
    return bars


def get_stable_dir(snaps, stable_start, stable_end, min_stable_pct):
    dir_counts = {1: 0, -1: 0, 0: 0}
    for sec in range(stable_start, stable_end + 1):
        s = snaps.get(sec)
        if s:
            dir_counts[s["dir"]] += 1
    total = dir_counts[1] + dir_counts[-1] + dir_counts[0]
    if total < (stable_end - stable_start) * 0.5:
        return None
    if dir_counts[1] > dir_counts[-1]:
        ed = 1
        nz = total - dir_counts[0]
        sr = dir_counts[1] / nz if nz > 0 else 0
    elif dir_counts[-1] > dir_counts[1]:
        ed = -1
        nz = total - dir_counts[0]
        sr = dir_counts[-1] / nz if nz > 0 else 0
    else:
        return None
    if sr < min_stable_pct:
        return None
    return ed, sr


def main():
    print("加载数据...")
    df_1s = fetch_1s()
    bars = build_bars(df_1s)
    print(f"数据: {len(df_1s)}条, 有效5min K线: {len(bars)}根")

    dates = sorted(set(b["date"] for b in bars))
    mid = len(dates) // 2
    train_dates = set(dates[:mid])
    test_dates = set(dates[mid:])
    n_train = len(dates[:mid])
    n_test = len(dates[mid:])
    print(f"训练: {dates[0]}~{dates[mid-1]} ({n_train}天)")
    print(f"测试: {dates[mid]}~{dates[-1]} ({n_test}天)")

    # 策略配置: (stable_start, stable_end, rev_window_start, rev_window_end, label)
    flip_configs = [
        (180, 200, 201, 295, "3:00-3:20稳(70%) 3:20后flip"),
        (180, 210, 211, 295, "3:00-3:30稳(70%) 3:30后flip"),
        (180, 220, 221, 295, "3:00-3:40稳(70%) 3:40后flip"),
        (180, 230, 231, 295, "3:00-3:50稳(70%) 3:50后flip"),
        (180, 240, 241, 295, "3:00-4:00稳(70%) 4:00后flip"),
        (180, 250, 251, 295, "3:00-4:10稳(70%) 4:10后flip"),
        (180, 260, 261, 295, "3:00-4:20稳(70%) 4:20后flip"),
        (180, 270, 271, 296, "3:00-4:30稳(70%) 4:30后flip"),
        (180, 280, 281, 296, "3:00-4:40稳(70%) 4:40后flip"),
    ]

    profit_ratios = [0.60, 0.70, 0.80, 0.90]

    # 先收集所有策略的原始交易数据 (与盈利比例无关)
    all_trades = {}  # key: label -> {"train": [...], "test": [...]}

    for ss, se, rws, rwe, label in flip_configs:
        train_trades = []
        test_trades = []

        for bar in bars:
            if bar["final_dir"] == 0:
                continue
            snaps = bar["snaps"]
            is_train = bar["date"] in train_dates
            is_test = bar["date"] in test_dates
            if not is_train and not is_test:
                continue

            sd = get_stable_dir(snaps, ss, se, 0.70)
            if sd is None:
                continue
            ed, sr = sd

            # 找direction flip
            entry_sec = None
            for sec in range(rws, rwe + 1):
                s = snaps.get(sec)
                s_prev = snaps.get(sec - 1)
                if s is None or s_prev is None:
                    continue
                if s_prev["dir"] == ed and s["dir"] == -ed:
                    entry_sec = sec
                    break
            if entry_sec is None:
                continue

            secs_before = 300 - entry_sec
            bet_dir = -ed
            win = (bar["final_dir"] == bet_dir)

            trade = {
                "win": win,
                "entry_sec": entry_sec,
                "secs_before": secs_before,
                "date": bar["date"],
            }
            if is_train:
                train_trades.append(trade)
            else:
                test_trades.append(trade)

        all_trades[label] = {"train": train_trades, "test": test_trades}

    # 输出: 每个盈利比例一个大表
    for pr in profit_ratios:
        print(f"\n\n{'='*145}")
        print(f"盈利比例 = {pr:.0%} (赢+{pr:.0%}, 亏-100%)")
        print(f"盈亏平衡胜率 = {1/(1+pr):.1%}")
        print(f"{'='*145}\n")

        print(f"{'策略':<32}│ {'训笔':>5} {'训日均':>6} {'训胜率':>6} {'训日EV':>7} {'训总PnL':>8} │"
              f" {'测笔':>5} {'测日均':>6} {'测胜率':>6} {'测日EV':>7} {'测总PnL':>8} │"
              f" {'距盘':>4}  盈利天数")
        print("─" * 145)

        for ss, se, rws, rwe, label in flip_configs:
            data = all_trades[label]

            for split_name, trades, n_days in [
                    ("train", data["train"], n_train),
                    ("test", data["test"], n_test)]:
                pass  # just to verify

            # 训练集统计
            tr = data["train"]
            tr_n = len(tr)
            tr_w = sum(1 for t in tr if t["win"])
            tr_wr = tr_w / tr_n if tr_n > 0 else 0
            tr_pnl = tr_w * pr - (tr_n - tr_w) * 1.0
            tr_daily = tr_n / n_train
            tr_daily_ev = tr_pnl / n_train

            # 训练集盈利天数
            tr_day_pnl = defaultdict(float)
            for t in tr:
                tr_day_pnl[t["date"]] += pr if t["win"] else -1.0
            tr_profit_days = sum(1 for v in tr_day_pnl.values() if v > 0)

            # 测试集统计
            te = data["test"]
            te_n = len(te)
            te_w = sum(1 for t in te if t["win"])
            te_wr = te_w / te_n if te_n > 0 else 0
            te_pnl = te_w * pr - (te_n - te_w) * 1.0
            te_daily = te_n / n_test
            te_daily_ev = te_pnl / n_test

            # 测试集盈利天数
            te_day_pnl = defaultdict(float)
            for t in te:
                te_day_pnl[t["date"]] += pr if t["win"] else -1.0
            te_profit_days = sum(1 for v in te_day_pnl.values() if v > 0)

            # 平均距盘
            avg_secs = np.mean([t["secs_before"] for t in te]) if te else 0

            star = ""
            if te_daily_ev > 5: star = " ★★"
            elif te_daily_ev > 2: star = " ★"

            print(f"  {label:<30}│ {tr_n:>4} {tr_daily:>5.1f} {tr_wr:>5.1%} {tr_daily_ev:>+6.2f} {tr_pnl:>+7.1f} │"
                  f" {te_n:>4} {te_daily:>5.1f} {te_wr:>5.1%} {te_daily_ev:>+6.2f} {te_pnl:>+7.1f} │"
                  f" {avg_secs:>3.0f}s  {tr_profit_days:>1}/{n_train}   {te_profit_days:>1}/{n_test}{star}")

    # 汇总对比: 每个策略在不同盈利比例下的测试日EV
    print(f"\n\n{'='*120}")
    print("汇总对比: 各策略 × 各盈利比例 → 测试集日EV")
    print(f"{'='*120}\n")

    print(f"{'策略':<32}│ {'测胜率':>6} {'测日均':>6} {'距盘':>4} │"
          f" {'60%日EV':>8} {'70%日EV':>8} {'80%日EV':>8} {'90%日EV':>8}")
    print("─" * 120)

    for ss, se, rws, rwe, label in flip_configs:
        te = all_trades[label]["test"]
        te_n = len(te)
        te_w = sum(1 for t in te if t["win"])
        te_wr = te_w / te_n if te_n > 0 else 0
        te_daily = te_n / n_test
        avg_secs = np.mean([t["secs_before"] for t in te]) if te else 0

        evs = []
        for pr in profit_ratios:
            pnl = te_w * pr - (te_n - te_w) * 1.0
            ev = pnl / n_test
            evs.append(ev)

        best_idx = max(range(len(evs)), key=lambda i: evs[i])
        parts = []
        for i, ev in enumerate(evs):
            marker = " ◀" if i == best_idx and ev > 0 else ""
            parts.append(f"{ev:>+7.2f}{marker}")

        print(f"  {label:<30}│ {te_wr:>5.1%} {te_daily:>5.1f} {avg_secs:>3.0f}s │ {'  '.join(parts)}")

    print(f"\n\n{'='*120}")
    print("完成!")
    print(f"{'='*120}")


if __name__ == "__main__":
    main()
