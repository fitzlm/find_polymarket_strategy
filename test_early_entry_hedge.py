"""
优化策略: 提前反转检测 + 对冲
==============================
关键发现: 纯速度信号噪声太大 (胜率16-36%), 原始方向翻转检测胜率80%才是基石.

本脚本三个优化方向:
1. 更早的反转窗口 — 从4:00就开始检测方向翻转, 比4:30/4:40更早入场
   更早入场 = Polymarket上更好的赔率, 但胜率可能下降
2. 反转质量信号 — 反转前价差深度、反转速度、连续反转秒数
   用这些质量维度筛选更可靠的反转, 或过滤掉低质量信号
3. 对冲 — 入场后如果在后续几秒检测到方向再次翻转回去, 下对冲单
   把100%亏损降为50%, 关键是只对冲"可能输的"

赔率: 赢+50%, 输-100%
"""

import psycopg2
import pandas as pd
import numpy as np
from collections import defaultdict
import warnings
warnings.filterwarnings("ignore")

from test_late_reversal import fetch_1s, build_bars


def detect_reversal_enhanced(bar, stable_start=180, stable_end=270,
                              reversal_window_start=240, reversal_window_end=295,
                              confirm_secs=0, min_stable_pct=0.7):
    """
    增强版反转检测 — 返回丰富的反转质量信息

    与原detect_late_reversal逻辑相同, 但额外返回:
    - pre_reversal_spread: 反转前价差 (反转前方向建立得多深)
    - reversal_speed: 反转发生后的价格变化速度
    - consecutive_reversal: 反转后连续保持新方向的秒数
    - time_to_cross_zero: 从反转点到价格真正穿过开盘价的时间
    """
    snaps = bar["snaps"]

    # Step 1: 稳定期方向
    dir_counts = {1: 0, -1: 0, 0: 0}
    for sec in range(stable_start, stable_end + 1):
        s = snaps.get(sec)
        if s:
            dir_counts[s["dir"]] += 1

    total_samples = dir_counts[1] + dir_counts[-1] + dir_counts[0]
    if total_samples < (stable_end - stable_start) * 0.5:
        return None

    if dir_counts[1] > dir_counts[-1]:
        established_dir = 1
        stable_ratio = dir_counts[1] / (total_samples - dir_counts[0]) if (total_samples - dir_counts[0]) > 0 else 0
    elif dir_counts[-1] > dir_counts[1]:
        established_dir = -1
        stable_ratio = dir_counts[-1] / (total_samples - dir_counts[0]) if (total_samples - dir_counts[0]) > 0 else 0
    else:
        return None

    if stable_ratio < min_stable_pct:
        return None

    # Step 2: 检测方向翻转
    reversal_sec = None
    for sec in range(reversal_window_start, reversal_window_end + 1):
        s = snaps.get(sec)
        s_prev = snaps.get(sec - 1)
        if s is None or s_prev is None:
            continue
        if s_prev["dir"] == established_dir and s["dir"] == -established_dir:
            reversal_sec = sec
            break

    if reversal_sec is None:
        return None

    new_dir = -established_dir

    # Step 3: 确认
    for sec in range(reversal_sec + 1, min(reversal_sec + confirm_secs + 1, 300)):
        s = snaps.get(sec)
        if s is None:
            continue
        if s["dir"] != new_dir:
            return None

    entry_sec = min(reversal_sec + confirm_secs, 299)
    entry_snap = snaps.get(entry_sec)
    if entry_snap is None:
        return None

    # === 质量信号 ===

    # 反转前价差 (方向建立得多深)
    pre_snap = snaps.get(reversal_sec - 1)
    pre_reversal_spread = pre_snap["abs_spread"] if pre_snap else 0

    # 反转后连续保持新方向的秒数
    consecutive = 0
    for sec in range(reversal_sec, min(reversal_sec + 30, 300)):
        s = snaps.get(sec)
        if s and s["dir"] == new_dir:
            consecutive += 1
        else:
            break

    # 反转后5秒的平均价差变化
    s_rev = snaps.get(reversal_sec)
    s_rev5 = snaps.get(min(reversal_sec + 5, 299))
    reversal_speed = 0
    if s_rev and s_rev5:
        reversal_speed = abs(s_rev5["spread"] - s_rev["spread"]) / 5

    # 距离K线收盘还有多少秒
    secs_before_close = 300 - entry_sec

    return {
        "established_dir": established_dir,
        "new_dir": new_dir,
        "reversal_sec": reversal_sec,
        "entry_sec": entry_sec,
        "stable_ratio": stable_ratio,
        "spread_at_entry": entry_snap["abs_spread"],
        "secs_before_close": secs_before_close,
        # 质量信号
        "pre_reversal_spread": pre_reversal_spread,
        "consecutive_reversal": consecutive,
        "reversal_speed": reversal_speed,
    }


def check_counter_reversal(bar, entry_sec, new_dir, watch_window=15):
    """
    入场后监测: 方向是否又翻回去 (反转失败)

    如果在watch_window秒内, 方向从new_dir翻回established_dir,
    则触发对冲信号.
    """
    snaps = bar["snaps"]

    for sec in range(entry_sec + 2, min(entry_sec + watch_window + 1, 299)):
        s = snaps.get(sec)
        s_prev = snaps.get(sec - 1)
        if s is None or s_prev is None:
            continue
        # 方向从new_dir翻回-new_dir (即原方向)
        if s_prev["dir"] == new_dir and s["dir"] == -new_dir:
            return {
                "counter_sec": sec,
                "secs_after_entry": sec - entry_sec,
            }

    return None


def main():
    print("=" * 110)
    print("优化策略: 更早反转窗口 + 质量筛选 + 对冲")
    print("=" * 110)

    print("\n加载1s数据...")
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

    # ========================================================================
    # 第一部分: 不同反转窗口的翻转检测 (使用原始方向翻转逻辑)
    # ========================================================================
    print(f"\n\n{'='*110}")
    print("第一部分: 不同反转窗口 — 使用原始方向翻转检测, 测试更早入场")
    print("更早入场 = 距离收盘更远 = Polymarket赔率更好, 但胜率可能下降")
    print(f"{'='*110}")

    configs = [
        # (stable_start, stable_end, rev_start, rev_end, confirm, min_stable, desc)
        # 基准: 原最佳策略
        (60,  270, 280, 296, 0, 0.9, "基准: 1:00-4:30(90%) 4:40反转 无确认"),
        (180, 270, 280, 296, 0, 0.8, "基准: 3:00-4:30(80%) 4:40反转 无确认"),
        (180, 270, 270, 295, 0, 0.7, "基准: 3:00-4:30(70%) 4:30反转 无确认"),

        # 更早反转窗口 (从4:00/4:10/4:20开始)
        (180, 240, 240, 270, 0, 0.7, "3:00-4:00稳 4:00反转 无确认"),
        (180, 240, 240, 270, 0, 0.8, "3:00-4:00稳(80%) 4:00反转 无确认"),
        (180, 240, 240, 270, 0, 0.9, "3:00-4:00稳(90%) 4:00反转 无确认"),

        (180, 250, 250, 280, 0, 0.7, "3:00-4:10稳 4:10反转 无确认"),
        (180, 250, 250, 280, 0, 0.8, "3:00-4:10稳(80%) 4:10反转 无确认"),
        (180, 250, 250, 280, 0, 0.9, "3:00-4:10稳(90%) 4:10反转 无确认"),

        (180, 260, 260, 290, 0, 0.7, "3:00-4:20稳 4:20反转 无确认"),
        (180, 260, 260, 290, 0, 0.8, "3:00-4:20稳(80%) 4:20反转 无确认"),
        (180, 260, 260, 290, 0, 0.9, "3:00-4:20稳(90%) 4:20反转 无确认"),

        # 更长稳定期 + 更早反转
        (60, 240, 240, 270, 0, 0.7, "1:00-4:00稳 4:00反转 无确认"),
        (60, 240, 240, 270, 0, 0.8, "1:00-4:00稳(80%) 4:00反转 无确认"),
        (60, 240, 240, 270, 0, 0.9, "1:00-4:00稳(90%) 4:00反转 无确认"),

        (60, 250, 250, 280, 0, 0.7, "1:00-4:10稳 4:10反转 无确认"),
        (60, 250, 250, 280, 0, 0.8, "1:00-4:10稳(80%) 4:10反转 无确认"),
        (60, 250, 250, 280, 0, 0.9, "1:00-4:10稳(90%) 4:10反转 无确认"),

        (60, 260, 260, 290, 0, 0.7, "1:00-4:20稳 4:20反转 无确认"),
        (60, 260, 260, 290, 0, 0.8, "1:00-4:20稳(80%) 4:20反转 无确认"),
        (60, 260, 260, 290, 0, 0.9, "1:00-4:20稳(90%) 4:20反转 无确认"),

        # 带确认的早期反转
        (180, 240, 240, 270, 3, 0.7, "3:00-4:00稳 4:00反转 确认3s"),
        (180, 240, 240, 270, 5, 0.7, "3:00-4:00稳 4:00反转 确认5s"),
        (180, 240, 240, 270, 8, 0.7, "3:00-4:00稳 4:00反转 确认8s"),
        (180, 250, 250, 280, 3, 0.7, "3:00-4:10稳 4:10反转 确认3s"),
        (180, 250, 250, 280, 5, 0.7, "3:00-4:10稳 4:10反转 确认5s"),
        (180, 260, 260, 290, 3, 0.7, "3:00-4:20稳 4:20反转 确认3s"),
        (180, 260, 260, 290, 5, 0.7, "3:00-4:20稳 4:20反转 确认5s"),

        # 很短稳定期 + 早期反转 (2分钟就够?)
        (120, 240, 240, 270, 0, 0.7, "2:00-4:00稳 4:00反转 无确认"),
        (120, 240, 240, 270, 0, 0.8, "2:00-4:00稳(80%) 4:00反转 无确认"),
        (120, 250, 250, 280, 0, 0.7, "2:00-4:10稳 4:10反转 无确认"),
        (120, 250, 250, 280, 0, 0.8, "2:00-4:10稳(80%) 4:10反转 无确认"),
    ]

    print(f"\n{'描述':<45} │ {'训笔':>4} {'训胜率':>6} │ {'测笔':>4} {'测胜率':>6} │ {'日均':>4} │ {'EV/笔':>7} │ {'日EV':>6} │ {'剩余秒':>5}")
    print("─" * 110)

    part1_results = []

    for ss, se, rws, rwe, cs, msp, desc in configs:
        for label, data in [("train", train), ("test", test)]:
            w, l = 0, 0
            daily = defaultdict(lambda: {"w": 0, "l": 0})
            secs_left_list = []

            for bar in data:
                if bar["final_dir"] == 0:
                    continue
                rev = detect_reversal_enhanced(bar, ss, se, rws, rwe, cs, msp)
                if rev is None:
                    continue
                win = (rev["new_dir"] == bar["final_dir"])
                if win:
                    w += 1
                    daily[bar["date"]]["w"] += 1
                else:
                    l += 1
                    daily[bar["date"]]["l"] += 1
                secs_left_list.append(rev["secs_before_close"])

            if label == "train":
                tr_w, tr_l = w, l
            else:
                te_w, te_l, te_daily, te_secs = w, l, daily, secs_left_list

        tr_t = tr_w + tr_l
        te_t = te_w + te_l
        if tr_t < 5 or te_t < 5:
            continue

        tr_wr = tr_w / tr_t
        te_wr = te_w / te_t
        per_day = te_t / len(test_dates)
        ev = (te_wr * 0.5) - ((1 - te_wr) * 1.0)
        daily_ev = ev * per_day
        avg_secs = np.mean(te_secs) if te_secs else 0

        mark = " ★★" if ev > 0 and per_day >= 10 else (" ★" if ev > 0 else "")

        print(f"  {desc:<43} │ {tr_t:>4} {tr_wr:>5.1%} │ {te_t:>4} {te_wr:>5.1%} │ {per_day:>4.1f} │ {ev:>6.1%} │ {daily_ev:>5.2f} │ {avg_secs:>4.1f}s{mark}")

        part1_results.append({
            "desc": desc, "params": (ss, se, rws, rwe, cs, msp),
            "tr_wr": tr_wr, "te_wr": te_wr, "te_t": te_t,
            "per_day": per_day, "ev": ev, "daily_ev": daily_ev,
            "avg_secs": avg_secs, "te_daily": te_daily,
        })

    # ========================================================================
    # 第二部分: 反转质量信号分析
    # ========================================================================
    print(f"\n\n{'='*110}")
    print("第二部分: 反转质量信号分析 — 什么特征的反转更可靠?")
    print("使用基准策略 (3:00-4:30稳70%, 4:30反转, 无确认), 按质量维度分组")
    print(f"{'='*110}")

    # 收集所有测试集的反转信号
    quality_trades = []
    for bar in test:
        if bar["final_dir"] == 0:
            continue
        rev = detect_reversal_enhanced(bar, 180, 270, 270, 295, 0, 0.7)
        if rev is None:
            continue
        win = (rev["new_dir"] == bar["final_dir"])
        quality_trades.append({**rev, "win": win, "date": bar["date"]})

    print(f"\n  总信号: {len(quality_trades)}笔")

    # 按反转前价差分组
    print(f"\n  A. 按反转前价差 (反转前方向建立得多深):")
    print(f"     {'价差区间':<15} │ {'笔数':>4} {'胜率':>6} │ {'EV':>7}")
    print("     " + "─" * 40)
    for lo, hi in [(0, 3), (3, 6), (6, 10), (10, 20), (20, 40), (40, 999)]:
        grp = [t for t in quality_trades if lo <= t["pre_reversal_spread"] < hi]
        if len(grp) < 5:
            continue
        wr = sum(1 for t in grp if t["win"]) / len(grp)
        ev = (wr * 0.5) - ((1 - wr) * 1.0)
        print(f"     ${lo}-{hi:<10} │ {len(grp):>4} {wr:>5.1%} │ {ev:>6.1%}")

    # 按连续反转秒数分组
    print(f"\n  B. 按反转后连续保持新方向的秒数:")
    print(f"     {'连续秒数':<15} │ {'笔数':>4} {'胜率':>6} │ {'EV':>7}")
    print("     " + "─" * 40)
    for lo, hi in [(0, 2), (2, 5), (5, 10), (10, 20), (20, 999)]:
        grp = [t for t in quality_trades if lo <= t["consecutive_reversal"] < hi]
        if len(grp) < 5:
            continue
        wr = sum(1 for t in grp if t["win"]) / len(grp)
        ev = (wr * 0.5) - ((1 - wr) * 1.0)
        print(f"     {lo}-{hi}s{'':<10} │ {len(grp):>4} {wr:>5.1%} │ {ev:>6.1%}")

    # 按反转速度分组
    print(f"\n  C. 按反转速度 (反转后5秒的平均价差变化/秒):")
    print(f"     {'速度区间':<15} │ {'笔数':>4} {'胜率':>6} │ {'EV':>7}")
    print("     " + "─" * 40)
    for lo, hi in [(0, 0.5), (0.5, 1), (1, 2), (2, 5), (5, 999)]:
        grp = [t for t in quality_trades if lo <= t["reversal_speed"] < hi]
        if len(grp) < 5:
            continue
        wr = sum(1 for t in grp if t["win"]) / len(grp)
        ev = (wr * 0.5) - ((1 - wr) * 1.0)
        print(f"     {lo}-{hi}/s{'':<8} │ {len(grp):>4} {wr:>5.1%} │ {ev:>6.1%}")

    # 按稳定度分组
    print(f"\n  D. 按稳定期方向一致性:")
    print(f"     {'稳定度':<15} │ {'笔数':>4} {'胜率':>6} │ {'EV':>7}")
    print("     " + "─" * 40)
    for lo, hi in [(0.7, 0.8), (0.8, 0.9), (0.9, 0.95), (0.95, 1.01)]:
        grp = [t for t in quality_trades if lo <= t["stable_ratio"] < hi]
        if len(grp) < 5:
            continue
        wr = sum(1 for t in grp if t["win"]) / len(grp)
        ev = (wr * 0.5) - ((1 - wr) * 1.0)
        print(f"     {lo:.0%}-{hi:.0%}{'':<10} │ {len(grp):>4} {wr:>5.1%} │ {ev:>6.1%}")

    # 组合质量过滤
    print(f"\n  E. 组合质量过滤 (测试集):")
    print(f"     {'过滤条件':<40} │ {'笔数':>4} {'胜率':>6} │ {'EV':>7} │ {'日均':>4}")
    print("     " + "─" * 70)

    quality_filters = [
        (lambda t: True, "无过滤 (基线)"),
        (lambda t: t["pre_reversal_spread"] >= 5, "反转前价差≥5"),
        (lambda t: t["pre_reversal_spread"] >= 10, "反转前价差≥10"),
        (lambda t: t["consecutive_reversal"] >= 3, "连续反转≥3s"),
        (lambda t: t["consecutive_reversal"] >= 5, "连续反转≥5s"),
        (lambda t: t["consecutive_reversal"] >= 10, "连续反转≥10s"),
        (lambda t: t["reversal_speed"] >= 1, "反转速度≥1/s"),
        (lambda t: t["reversal_speed"] >= 2, "反转速度≥2/s"),
        (lambda t: t["stable_ratio"] >= 0.9, "稳定度≥90%"),
        (lambda t: t["pre_reversal_spread"] >= 5 and t["consecutive_reversal"] >= 3, "价差≥5 + 连续≥3s"),
        (lambda t: t["pre_reversal_spread"] >= 5 and t["consecutive_reversal"] >= 5, "价差≥5 + 连续≥5s"),
        (lambda t: t["pre_reversal_spread"] >= 10 and t["consecutive_reversal"] >= 3, "价差≥10 + 连续≥3s"),
        (lambda t: t["stable_ratio"] >= 0.9 and t["consecutive_reversal"] >= 3, "稳定≥90% + 连续≥3s"),
        (lambda t: t["stable_ratio"] >= 0.9 and t["pre_reversal_spread"] >= 5, "稳定≥90% + 价差≥5"),
        (lambda t: t["pre_reversal_spread"] >= 5 and t["reversal_speed"] >= 1, "价差≥5 + 速度≥1"),
        (lambda t: t["stable_ratio"] >= 0.8 and t["consecutive_reversal"] >= 5 and t["pre_reversal_spread"] >= 5,
         "稳定≥80% + 连续≥5s + 价差≥5"),
    ]

    for filt, fdesc in quality_filters:
        grp = [t for t in quality_trades if filt(t)]
        if len(grp) < 5:
            continue
        wr = sum(1 for t in grp if t["win"]) / len(grp)
        ev = (wr * 0.5) - ((1 - wr) * 1.0)
        days = len(set(t["date"] for t in grp))
        per_day = len(grp) / len(test_dates) if test_dates else 0
        mark = " ★" if ev > 0 else ""
        print(f"     {fdesc:<38} │ {len(grp):>4} {wr:>5.1%} │ {ev:>6.1%} │ {per_day:>4.1f}{mark}")

    # ========================================================================
    # 第三部分: 对冲策略 — 在原始高胜率策略上加对冲
    # ========================================================================
    print(f"\n\n{'='*110}")
    print("第三部分: 对冲策略 — 在高胜率策略上检测反转失败, 及时对冲")
    print("核心逻辑: 入场后如果方向又翻回去 → 下对冲单 → 把100%亏损降为50%")
    print(f"{'='*110}")

    # 使用几个有代表性的基础策略
    base_strategies = [
        (60,  270, 280, 296, 0, 0.9, "1:00-4:30(90%) 4:40反转"),
        (180, 270, 280, 296, 0, 0.8, "3:00-4:30(80%) 4:40反转"),
        (180, 270, 270, 295, 0, 0.7, "3:00-4:30(70%) 4:30反转"),
        # 更早反转的策略
        (180, 260, 260, 290, 0, 0.7, "3:00-4:20(70%) 4:20反转"),
        (180, 250, 250, 280, 0, 0.7, "3:00-4:10(70%) 4:10反转"),
        (180, 240, 240, 270, 0, 0.7, "3:00-4:00(70%) 4:00反转"),
    ]

    watch_windows = [5, 8, 10, 15, 20]

    print(f"\n{'策略':<30} │ {'监测窗':>5} │ {'测笔':>4} {'胜率':>6} │ {'赢无冲':>5} {'赢有冲':>5} {'输无冲':>5} {'输有冲':>5} │ {'冲率':>4} {'冲准':>4} │ {'净EV':>7} {'日净EV':>6} │ {'无冲EV':>7} {'提升':>5}")
    print("─" * 140)

    hedge_results = []

    for ss, se, rws, rwe, cs, msp, base_desc in base_strategies:
        for ww in watch_windows:
            win_nh, win_h, lose_nh, lose_h = 0, 0, 0, 0
            daily_pnl = defaultdict(float)
            daily_n = defaultdict(int)

            for bar in test:
                if bar["final_dir"] == 0:
                    continue
                rev = detect_reversal_enhanced(bar, ss, se, rws, rwe, cs, msp)
                if rev is None:
                    continue

                original_win = (rev["new_dir"] == bar["final_dir"])
                counter = check_counter_reversal(bar, rev["entry_sec"], rev["new_dir"], ww)
                hedged = (counter is not None)

                if original_win and not hedged:
                    win_nh += 1
                    daily_pnl[bar["date"]] += 0.5
                elif original_win and hedged:
                    win_h += 1
                    daily_pnl[bar["date"]] += -0.5  # 赢但被冲, 净-0.5
                elif not original_win and not hedged:
                    lose_nh += 1
                    daily_pnl[bar["date"]] += -1.0
                else:
                    lose_h += 1
                    daily_pnl[bar["date"]] += -0.5  # 输但有冲, 净-0.5
                daily_n[bar["date"]] += 1

            total = win_nh + win_h + lose_nh + lose_h
            if total < 10:
                continue

            wr = (win_nh + win_h) / total
            total_pnl = sum(daily_pnl.values())
            net_ev = total_pnl / total
            per_day = total / len(test_dates)
            daily_ev = net_ev * per_day

            no_hedge_ev = (wr * 0.5) - ((1 - wr) * 1.0)
            no_hedge_daily = no_hedge_ev * per_day

            hedged_total = win_h + lose_h
            hedge_rate = hedged_total / total
            hedge_precision = lose_h / hedged_total if hedged_total > 0 else 0

            improvement = daily_ev - no_hedge_daily
            imp_str = f"+{improvement:.2f}" if improvement >= 0 else f"{improvement:.2f}"

            print(f"  {base_desc:<28} │ {ww:>4}s │ {total:>4} {wr:>5.1%} │ {win_nh:>5} {win_h:>5} {lose_nh:>5} {lose_h:>5} │ {hedge_rate:>3.0%} {hedge_precision:>3.0%} │ {net_ev:>6.1%} {daily_ev:>5.2f} │ {no_hedge_ev:>6.1%} {imp_str:>5}")

            hedge_results.append({
                "base_desc": base_desc, "watch_window": ww,
                "total": total, "wr": wr, "net_ev": net_ev,
                "daily_ev": daily_ev, "no_hedge_ev": no_hedge_ev,
                "no_hedge_daily": no_hedge_daily,
                "hedge_rate": hedge_rate, "hedge_precision": hedge_precision,
                "improvement": improvement,
                "daily_pnl": dict(daily_pnl), "daily_n": dict(daily_n),
            })

    # ========================================================================
    # 第四部分: 最优组合 — 训练集选参, 测试集验证
    # ========================================================================
    print(f"\n\n{'='*110}")
    print("第四部分: 训练集最优 → 测试集验证")
    print(f"{'='*110}")

    # 全面扫描训练集
    print("\n  训练集扫描...")
    scan_params = []
    for ss in [60, 120, 180]:
        for se in [240, 250, 260, 270, 280]:
            if se <= ss:
                continue
            for rws in [se, se + 10]:
                if rws > 296:
                    continue
                rwe = min(rws + 25, 296)
                for cs in [0, 3, 5]:
                    for msp in [0.7, 0.8, 0.9]:
                        scan_params.append((ss, se, rws, rwe, cs, msp))

    print(f"  扫描 {len(scan_params)} 个参数组合...")

    train_scan = []
    for ss, se, rws, rwe, cs, msp in scan_params:
        w, l = 0, 0
        for bar in train:
            if bar["final_dir"] == 0:
                continue
            rev = detect_reversal_enhanced(bar, ss, se, rws, rwe, cs, msp)
            if rev is None:
                continue
            if rev["new_dir"] == bar["final_dir"]:
                w += 1
            else:
                l += 1
        t = w + l
        if t < 15:
            continue
        wr = w / t
        ev = (wr * 0.5) - ((1 - wr) * 1.0)
        if ev > 0:
            train_scan.append({
                "params": (ss, se, rws, rwe, cs, msp),
                "wr": wr, "n": t, "ev": ev,
            })

    train_scan.sort(key=lambda x: -x["ev"])
    print(f"  训练集EV>0: {len(train_scan)}个")

    if train_scan:
        top_n = min(30, len(train_scan))
        print(f"\n  训练集 Top {top_n} (EV>0):")
        print(f"  {'参数':<55} │ {'笔数':>4} {'胜率':>6} {'EV':>7}")
        print("  " + "─" * 75)
        for r in train_scan[:top_n]:
            ss, se, rws, rwe, cs, msp = r["params"]
            p_desc = f"稳{ss//60}:{ss%60:02d}-{se//60}:{se%60:02d}({msp:.0%}) 反{rws//60}:{rws%60:02d} 确{cs}s"
            print(f"  {p_desc:<55} │ {r['n']:>4} {r['wr']:>5.1%} {r['ev']:>6.1%}")

        # 测试集验证
        print(f"\n  测试集验证:")
        print(f"  {'参数':<55} │ {'训练':>5} │ {'测笔':>4} {'测胜率':>6} {'测EV':>7} │ {'日均':>4} │ {'日EV':>6}")
        print("  " + "─" * 100)

        best_test_results = []
        for r in train_scan[:top_n]:
            ss, se, rws, rwe, cs, msp = r["params"]
            w, l = 0, 0
            for bar in test:
                if bar["final_dir"] == 0:
                    continue
                rev = detect_reversal_enhanced(bar, ss, se, rws, rwe, cs, msp)
                if rev is None:
                    continue
                if rev["new_dir"] == bar["final_dir"]:
                    w += 1
                else:
                    l += 1
            t = w + l
            if t == 0:
                continue
            wr = w / t
            ev = (wr * 0.5) - ((1 - wr) * 1.0)
            per_day = t / len(test_dates)
            daily_ev = ev * per_day
            gap = abs(r["wr"] - wr)

            p_desc = f"稳{ss//60}:{ss%60:02d}-{se//60}:{se%60:02d}({msp:.0%}) 反{rws//60}:{rws%60:02d} 确{cs}s"
            mark = " ★★" if ev > 0 and gap < 0.05 else (" ★" if ev > 0 else "")
            print(f"  {p_desc:<55} │ {r['wr']:>4.1%} │ {t:>4} {wr:>5.1%} {ev:>6.1%} │ {per_day:>4.1f} │ {daily_ev:>5.2f}{mark}")

            best_test_results.append({
                "params": (ss, se, rws, rwe, cs, msp),
                "train_wr": r["wr"], "test_wr": wr, "test_ev": ev,
                "test_n": t, "per_day": per_day, "daily_ev": daily_ev,
            })

        # ========================================================================
        # 第五部分: 最佳策略 + 对冲 最终验证
        # ========================================================================
        good_test = [r for r in best_test_results if r["test_ev"] > 0]
        if good_test:
            good_test.sort(key=lambda x: -x["daily_ev"])

            print(f"\n\n{'='*110}")
            print("第五部分: 测试集EV>0的策略 + 对冲 最终结果")
            print(f"{'='*110}")

            for r in good_test[:8]:
                ss, se, rws, rwe, cs, msp = r["params"]
                p_desc = f"稳{ss//60}:{ss%60:02d}-{se//60}:{se%60:02d}({msp:.0%}) 反{rws//60}:{rws%60:02d} 确{cs}s"
                print(f"\n  >>> {p_desc} <<<")
                print(f"  无对冲: {r['test_n']}笔, 胜率{r['test_wr']:.1%}, EV {r['test_ev']:.1%}/笔, 日均{r['per_day']:.1f}笔, 日EV {r['daily_ev']:.2f}")

                # 测试不同对冲窗口
                best_hedge_daily = r["daily_ev"]
                best_hedge_config = None

                for ww in [5, 8, 10, 15, 20]:
                    win_nh, win_h, lose_nh, lose_h = 0, 0, 0, 0
                    daily_pnl = defaultdict(float)

                    for bar in test:
                        if bar["final_dir"] == 0:
                            continue
                        rev = detect_reversal_enhanced(bar, ss, se, rws, rwe, cs, msp)
                        if rev is None:
                            continue
                        original_win = (rev["new_dir"] == bar["final_dir"])
                        counter = check_counter_reversal(bar, rev["entry_sec"], rev["new_dir"], ww)
                        hedged = (counter is not None)

                        if original_win and not hedged:
                            win_nh += 1
                            daily_pnl[bar["date"]] += 0.5
                        elif original_win and hedged:
                            win_h += 1
                            daily_pnl[bar["date"]] += -0.5
                        elif not original_win and not hedged:
                            lose_nh += 1
                            daily_pnl[bar["date"]] += -1.0
                        else:
                            lose_h += 1
                            daily_pnl[bar["date"]] += -0.5

                    total = win_nh + win_h + lose_nh + lose_h
                    if total == 0:
                        continue
                    pnl_total = sum(daily_pnl.values())
                    net_ev = pnl_total / total
                    per_day = total / len(test_dates)
                    daily_net = net_ev * per_day

                    hedged_total = win_h + lose_h
                    prec = lose_h / hedged_total if hedged_total > 0 else 0
                    imp = daily_net - r["daily_ev"]
                    imp_str = f"+{imp:.2f}" if imp >= 0 else f"{imp:.2f}"

                    print(f"    对冲{ww:>2}s: 赢无冲{win_nh} 赢有冲{win_h} 输无冲{lose_nh} 输有冲{lose_h} │ 冲准{prec:.0%} │ 净EV {net_ev:.1%}/笔 日净EV {daily_net:.2f} ({imp_str})")

                    if daily_net > best_hedge_daily:
                        best_hedge_daily = daily_net
                        best_hedge_config = ww

                if best_hedge_config:
                    print(f"    → 最佳对冲: {best_hedge_config}s窗口, 日EV {best_hedge_daily:.2f}")
                else:
                    print(f"    → 对冲未能改善, 保持无对冲策略")

                # 每日明细 (无对冲版本)
                daily_pnl_base = defaultdict(float)
                daily_n_base = defaultdict(int)
                for bar in test:
                    if bar["final_dir"] == 0:
                        continue
                    rev = detect_reversal_enhanced(bar, ss, se, rws, rwe, cs, msp)
                    if rev is None:
                        continue
                    win = (rev["new_dir"] == bar["final_dir"])
                    pnl = 0.5 if win else -1.0
                    daily_pnl_base[bar["date"]] += pnl
                    daily_n_base[bar["date"]] += 1

                print(f"\n    每日明细 (无对冲):")
                profit_days = 0
                for d in sorted(daily_pnl_base.keys()):
                    pnl = daily_pnl_base[d]
                    n = daily_n_base[d]
                    w = sum(1 for _ in [1])  # placeholder
                    pfx = "+" if pnl >= 0 else ""
                    if pnl >= 0:
                        profit_days += 1
                    bar_vis = "█" * int(max(0, pnl * 2)) + "░" * int(max(0, -pnl * 2))
                    print(f"      {d}: {n:>2}笔, {pfx}{pnl:>6.2f}  {bar_vis}")
                total_days = len(daily_pnl_base)
                if total_days > 0:
                    print(f"    盈利天数: {profit_days}/{total_days} = {profit_days/total_days:.0%}")

        else:
            print("\n  测试集无EV>0的策略")

    else:
        print("\n  训练集无EV>0的策略")

    print(f"\n\n{'='*110}")
    print("完成!")
    print(f"{'='*110}")


if __name__ == "__main__":
    main()
