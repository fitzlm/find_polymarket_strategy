"""
简化反转策略: 只要在最后50-30秒发生方向反转，直接买反转后方向，统计胜率
不限价差，不限赔率档位，纯看胜率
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
    """构建5min K线, 提取每秒快照"""
    df = df_1s.copy()
    df["bar_5m"] = df["time"].dt.floor("5min")

    bars = []
    for bar_time, grp in df.groupby("bar_5m"):
        if len(grp) < 200:
            continue

        bar_end = bar_time + pd.Timedelta(minutes=5)
        o = grp.iloc[0]["open"]
        c = grp.iloc[-1]["close"]
        final_dir = 1 if c > o else (-1 if c < o else 0)

        # 最后60秒的快照
        snaps = {}
        for sec in range(60, 0, -1):
            t = bar_end - pd.Timedelta(seconds=sec)
            before = grp[grp["time"] <= t]
            if len(before) == 0:
                continue
            price = before.iloc[-1]["close"]
            spread = price - o
            snaps[sec] = {
                "price": price,
                "spread": spread,
                "abs_spread": abs(spread),
                "dir": 1 if spread > 0 else (-1 if spread < 0 else 0),
            }

        bars.append({
            "time": bar_time,
            "open": o, "close": c,
            "final_dir": final_dir,
            "final_spread": abs(c - o),
            "snaps": snaps,
            "date": bar_time.date(),
        })

    return bars


def detect_reversal(bar, window_start, window_end):
    """
    检测在 window_start ~ window_end 秒前是否发生了方向反转
    返回: (反转后方向, 反转时刻的价差, 反转发生在几秒前) 或 None
    """
    snaps = bar["snaps"]

    s_start = snaps.get(window_start)
    if s_start is None or s_start["dir"] == 0:
        return None

    # 在窗口内找反转点
    dir_before = s_start["dir"]
    for sec in range(window_start - 1, window_end - 1, -1):
        s = snaps.get(sec)
        if s is None or s["dir"] == 0:
            continue
        if s["dir"] != dir_before:
            # 反转发生了! 新方向 = s["dir"]
            return {
                "new_dir": s["dir"],
                "spread_at_reversal": s["abs_spread"],
                "reversed_at_sec": sec,
            }

    return None


def main():
    print("加载1s数据...")
    df_1s = fetch_1s()
    print(f"数据: {len(df_1s)}条, {df_1s['time'].min()} ~ {df_1s['time'].max()}")

    print("\n构建5min K线...")
    bars = build_bars(df_1s)
    print(f"有效5min K线: {len(bars)}根")

    dates = sorted(set(b["date"] for b in bars))
    mid = len(dates) // 2
    train_dates = set(dates[:mid])
    test_dates = set(dates[mid:])
    train = [b for b in bars if b["date"] in train_dates]
    test = [b for b in bars if b["date"] in test_dates]

    print(f"训练集: {sorted(train_dates)[0]} ~ {sorted(train_dates)[-1]} ({len(train_dates)}天, {len(train)}根)")
    print(f"测试集: {sorted(test_dates)[0]} ~ {sorted(test_dates)[-1]} ({len(test_dates)}天, {len(test)}根)")

    # ===== 1. 纯胜率统计: 不同反转窗口 =====
    print(f"\n{'='*80}")
    print("策略: 检测到反转 → 直接买反转后方向 → 统计胜率")
    print(f"{'='*80}")

    windows = [
        (55, 30), (50, 30), (50, 25), (50, 20),
        (45, 25), (45, 20), (40, 20), (40, 15),
        (35, 15), (35, 10), (30, 10), (30, 5),
    ]

    print(f"\n{'反转窗口':>10} │ {'训练集':^25} │ {'测试集':^25}")
    print(f"{'':>10} │ {'笔数':>5} {'胜':>4} {'负':>4} {'胜率':>6} │ {'笔数':>5} {'胜':>4} {'负':>4} {'胜率':>6}")
    print("─" * 70)

    for ws, we in windows:
        for label, data in [("train", train), ("test", test)]:
            w, l = 0, 0
            for bar in data:
                if bar["final_dir"] == 0:
                    continue
                rev = detect_reversal(bar, ws, we)
                if rev is None:
                    continue
                if rev["new_dir"] == bar["final_dir"]:
                    w += 1
                else:
                    l += 1
            if label == "train":
                tr_w, tr_l = w, l
            else:
                te_w, te_l = w, l

        tr_t = tr_w + tr_l
        te_t = te_w + te_l
        tr_wr = tr_w / tr_t if tr_t > 0 else 0
        te_wr = te_w / te_t if te_t > 0 else 0
        mark = " ★" if te_wr > 0.70 and te_t > 30 else ""
        print(f"  {ws:>2}-{we:<2}s    │ {tr_t:>5} {tr_w:>4} {tr_l:>4} {tr_wr:>5.1%} │ "
              f"{te_t:>5} {te_w:>4} {te_l:>4} {te_wr:>5.1%}{mark}")

    # ===== 2. 按最终价差区间分组看胜率 =====
    print(f"\n{'='*80}")
    print("按收盘价差分组看胜率 (测试集, 反转窗口50-30s)")
    print(f"{'='*80}")

    spread_bins = [(0, 3), (3, 6), (6, 10), (10, 20), (20, 50), (50, 200), (0, 999)]
    print(f"\n{'价差区间':>10} │ {'笔数':>5} {'胜':>4} {'负':>4} {'胜率':>6}")
    print("─" * 40)

    for slo, shi in spread_bins:
        w, l = 0, 0
        for bar in test:
            if bar["final_dir"] == 0:
                continue
            rev = detect_reversal(bar, 50, 30)
            if rev is None:
                continue
            if slo <= rev["spread_at_reversal"] < shi:
                if rev["new_dir"] == bar["final_dir"]:
                    w += 1
                else:
                    l += 1
        t = w + l
        wr = w / t if t > 0 else 0
        label = f"${slo}-{shi}" if shi < 999 else "全部"
        print(f"  {label:>8} │ {t:>5} {w:>4} {l:>4} {wr:>5.1%}")

    # ===== 3. 按反转后方向(涨/跌)分组 =====
    print(f"\n{'='*80}")
    print("按反转后方向分组 (测试集, 反转窗口50-30s)")
    print(f"{'='*80}")

    for dir_label, dir_val in [("反转后看涨", 1), ("反转后看跌", -1)]:
        w, l = 0, 0
        for bar in test:
            if bar["final_dir"] == 0:
                continue
            rev = detect_reversal(bar, 50, 30)
            if rev is None:
                continue
            if rev["new_dir"] == dir_val:
                if rev["new_dir"] == bar["final_dir"]:
                    w += 1
                else:
                    l += 1
        t = w + l
        wr = w / t if t > 0 else 0
        print(f"  {dir_label}: {t}笔, 胜率 {wr:.1%}")

    # ===== 4. 也测试"不反转"(方向维持)的胜率 =====
    print(f"\n{'='*80}")
    print("对比: 没有反转(方向维持)时，跟随原方向的胜率")
    print(f"{'='*80}")

    for ws, we in [(50, 30), (40, 20), (30, 10)]:
        w, l = 0, 0
        rev_count = 0
        for bar in test:
            if bar["final_dir"] == 0:
                continue
            s_start = bar["snaps"].get(ws)
            if s_start is None or s_start["dir"] == 0:
                continue

            rev = detect_reversal(bar, ws, we)
            if rev is not None:
                rev_count += 1
                continue  # 有反转的跳过

            # 没有反转, 跟随原方向
            if s_start["dir"] == bar["final_dir"]:
                w += 1
            else:
                l += 1
        t = w + l
        wr = w / t if t > 0 else 0
        print(f"  窗口{ws}-{we}s, 无反转跟随: {t}笔, 胜率 {wr:.1%} (反转了{rev_count}笔)")

    # ===== 5. 每日明细 (最佳窗口) =====
    print(f"\n{'='*80}")
    print("每日明细 (反转窗口50-30s, 全部价差)")
    print(f"{'='*80}")

    daily = defaultdict(lambda: {"w": 0, "l": 0})
    for bar in bars:
        if bar["final_dir"] == 0:
            continue
        rev = detect_reversal(bar, 50, 30)
        if rev is None:
            continue
        d = bar["date"]
        if rev["new_dir"] == bar["final_dir"]:
            daily[d]["w"] += 1
        else:
            daily[d]["l"] += 1

    print(f"\n  {'日期':<12} {'数据集':>4} {'笔数':>4} {'胜':>3} {'负':>3} {'胜率':>6}")
    print(f"  {'─'*42}")
    for d in sorted(daily.keys()):
        dd = daily[d]
        t = dd["w"] + dd["l"]
        wr = dd["w"] / t if t > 0 else 0
        split = "训练" if d in train_dates else "测试"
        bar_vis = "█" * dd["w"] + "░" * dd["l"]
        print(f"  {str(d):<12} {split:>4} {t:>4} {dd['w']:>3} {dd['l']:>3} {wr:>5.0%}  {bar_vis}")

    # ===== 6. 变体: 反转后等N秒确认再买 =====
    print(f"\n{'='*80}")
    print("变体: 反转后等N秒确认 (确认=反转后方向仍维持)")
    print(f"{'='*80}")

    print(f"\n{'反转窗口':>10} {'确认延迟':>8} │ {'测试笔数':>8} {'胜率':>6}")
    print("─" * 45)

    for ws, we in [(50, 30), (50, 25), (45, 25), (40, 20)]:
        for confirm_wait in [0, 3, 5, 8, 10]:
            w, l, skip = 0, 0, 0
            for bar in test:
                if bar["final_dir"] == 0:
                    continue
                rev = detect_reversal(bar, ws, we)
                if rev is None:
                    continue

                if confirm_wait > 0:
                    # 等confirm_wait秒后检查方向是否维持
                    check_sec = rev["reversed_at_sec"] - confirm_wait
                    if check_sec < 1:
                        skip += 1
                        continue
                    s_check = bar["snaps"].get(check_sec)
                    if s_check is None or s_check["dir"] != rev["new_dir"]:
                        skip += 1
                        continue

                if rev["new_dir"] == bar["final_dir"]:
                    w += 1
                else:
                    l += 1
            t = w + l
            wr = w / t if t > 0 else 0
            mark = " ★" if wr > 0.75 and t > 20 else ""
            print(f"  {ws:>2}-{we:<2}s    {confirm_wait:>5}s   │ {t:>8} {wr:>5.1%}{mark}")
        print()

    # ===== 7. 连续方向变化模式 =====
    print(f"\n{'='*80}")
    print("模式: 最后N秒方向变化次数 vs 胜率")
    print(f"{'='*80}")

    for last_n in [30, 20, 15, 10]:
        flips_wins = defaultdict(lambda: {"w": 0, "l": 0})
        for bar in test:
            if bar["final_dir"] == 0:
                continue
            snaps = bar["snaps"]
            # 数最后last_n秒内方向变化次数
            prev_dir = None
            flip_count = 0
            for sec in range(last_n, 0, -1):
                s = snaps.get(sec)
                if s is None or s["dir"] == 0:
                    continue
                if prev_dir is not None and s["dir"] != prev_dir:
                    flip_count += 1
                prev_dir = s["dir"]

            if prev_dir is None:
                continue

            # 最后时刻的方向
            last_s = snaps.get(1) or snaps.get(2) or snaps.get(3)
            if last_s is None or last_s["dir"] == 0:
                continue

            bucket = min(flip_count, 6)
            if last_s["dir"] == bar["final_dir"]:
                flips_wins[bucket]["w"] += 1
            else:
                flips_wins[bucket]["l"] += 1

        print(f"\n  最后{last_n}秒: 方向变化次数 → 跟随最后方向的胜率")
        for fc in sorted(flips_wins.keys()):
            dd = flips_wins[fc]
            t = dd["w"] + dd["l"]
            wr = dd["w"] / t if t > 0 else 0
            label = f"{fc}次" if fc < 6 else "≥6次"
            print(f"    {label}: {t}笔, 胜率 {wr:.1%}")


if __name__ == "__main__":
    main()
