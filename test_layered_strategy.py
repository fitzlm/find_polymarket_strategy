"""
分层策略回测
============
1. 分层策略: 先看高置信策略A, 没触发再看快速策略B
2. 探索更多可叠加的策略层
3. 每根K线最多下注1次, 计算每日盈利比例

赔率: 每笔盈利50%, 亏损100% (每次投资$1)
"""

from test_late_reversal import fetch_1s, build_bars, detect_late_reversal
from collections import defaultdict
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")


def run_layered(bars, strategies, profit_pct=0.50, loss_pct=1.00):
    """
    分层策略: 按优先级依次检查, 第一个触发的策略决定下注方向
    strategies: [(name, detect_func), ...] 按优先级排序
    detect_func(bar) -> bet_dir (+1/-1) or None
    返回每日明细 + 每个策略的触发统计
    """
    daily = defaultdict(lambda: {"bets": 0, "wins": 0, "pnl": 0.0, "by_strategy": defaultdict(lambda: {"bets": 0, "wins": 0})})
    strategy_stats = {name: {"triggered": 0, "wins": 0} for name, _ in strategies}

    for bar in bars:
        if bar["final_dir"] == 0:
            continue

        bet_dir = None
        triggered_by = None

        for name, detect_func in strategies:
            result = detect_func(bar)
            if result is not None:
                bet_dir = result
                triggered_by = name
                break

        if bet_dir is None:
            continue

        win = (bet_dir == bar["final_dir"])
        pnl = profit_pct if win else -loss_pct
        d = bar["date"]

        daily[d]["bets"] += 1
        daily[d]["wins"] += 1 if win else 0
        daily[d]["pnl"] += pnl
        daily[d]["by_strategy"][triggered_by]["bets"] += 1
        daily[d]["by_strategy"][triggered_by]["wins"] += 1 if win else 0

        strategy_stats[triggered_by]["triggered"] += 1
        strategy_stats[triggered_by]["wins"] += 1 if win else 0

    return dict(daily), strategy_stats


def print_results(label, daily, strategy_stats, target_dates):
    """打印分层结果"""
    test_d = {d: daily[d] for d in sorted(daily.keys()) if d in target_dates}
    if not test_d:
        print(f"  {label}: 无交易")
        return

    total_b = sum(v["bets"] for v in test_d.values())
    total_w = sum(v["wins"] for v in test_d.values())
    total_pnl = sum(v["pnl"] for v in test_d.values())
    days = len(test_d)
    wr = total_w / total_b if total_b > 0 else 0
    avg_db = total_b / days
    avg_dp = total_pnl / days
    avg_ratio = avg_dp / avg_db if avg_db > 0 else 0
    prof_days = sum(1 for v in test_d.values() if v["pnl"] > 0)

    print(f"\n  >>> {label} <<<")
    print(f"  总笔: {total_b} | 胜率: {wr:.0%} | 总PnL: {total_pnl:+.2f}")
    print(f"  日均笔: {avg_db:.1f} | 日均PnL: {avg_dp:+.2f}$ | 日盈利比例: {avg_ratio:+.1%}")
    print(f"  盈利天: {prof_days}/{days} ({prof_days/days:.0%})")

    # 每层策略贡献
    print(f"\n  各策略层贡献:")
    for name, stats in strategy_stats.items():
        t_in_test = 0
        w_in_test = 0
        for d in test_d:
            bs = test_d[d]["by_strategy"].get(name, {"bets": 0, "wins": 0})
            t_in_test += bs["bets"]
            w_in_test += bs["wins"]
        if t_in_test > 0:
            s_wr = w_in_test / t_in_test
            print(f"    {name}: {t_in_test}笔, 胜率{s_wr:.0%}")

    # 每日明细
    print(f"\n  {'日期':<12} {'笔':>3} {'胜':>3} {'负':>3} {'胜率':>5} {'日PnL':>8} {'累计':>8} {'盈利比例':>8}")
    print(f"  {'─'*62}")
    cumul = 0.0
    for d in sorted(test_d.keys()):
        dd = test_d[d]
        t = dd["bets"]
        w = dd["wins"]
        l = t - w
        wr_d = w / t if t > 0 else 0
        cumul += dd["pnl"]
        ratio = dd["pnl"] / t if t > 0 else 0
        bar = "█" * max(0, int(dd["pnl"])) if dd["pnl"] > 0 else "▒" * max(0, int(-dd["pnl"]))
        print(f"  {str(d):<12} {t:>3} {w:>3} {l:>3} {wr_d:>4.0%} {dd['pnl']:>+8.2f} {cumul:>+8.2f} {ratio:>+7.1%}  {bar}")

    return {
        "label": label, "total_bets": total_b, "wr": wr,
        "total_pnl": total_pnl, "avg_daily_bets": avg_db,
        "avg_daily_pnl": avg_dp, "avg_ratio": avg_ratio,
        "profitable_days": prof_days, "days": days,
    }


def main():
    print("=" * 90)
    print("分层策略回测 — 每根K线最多下注1次")
    print("赔率: 盈利50% / 亏损100% (每次投$1)")
    print("=" * 90)

    print("\n加载数据...")
    df_1s = fetch_1s()
    print(f"1s数据: {len(df_1s)}条")

    print("构建5min K线...")
    bars = build_bars(df_1s)
    print(f"有效K线: {len(bars)}根")

    dates = sorted(set(b["date"] for b in bars))
    mid = len(dates) // 2
    train_dates = set(dates[:mid])
    test_dates = set(dates[mid:])
    train = [b for b in bars if b["date"] in train_dates]
    test = [b for b in bars if b["date"] in test_dates]

    print(f"训练集: {sorted(train_dates)[0]} ~ {sorted(train_dates)[-1]} ({len(train_dates)}天)")
    print(f"测试集: {sorted(test_dates)[0]} ~ {sorted(test_dates)[-1]} ({len(test_dates)}天)")

    # ==================== 定义策略层 ====================

    def make_reversal_detector(ss, se, rws, rwe, confirm, msp):
        def detect(bar):
            rev = detect_late_reversal(bar, ss, se, rws, rwe, confirm, msp)
            if rev is not None:
                return rev["new_dir"]
            return None
        return detect

    def make_follow_detector(ss, se, msp):
        """稳定方向无反转 → 跟随原方向"""
        def detect(bar):
            snaps = bar["snaps"]
            dir_counts = {1: 0, -1: 0, 0: 0}
            for sec in range(ss, se + 1):
                s = snaps.get(sec)
                if s:
                    dir_counts[s["dir"]] += 1
            total = dir_counts[1] + dir_counts[-1] + dir_counts[0]
            if total < (se - ss) * 0.5:
                return None
            if dir_counts[1] > dir_counts[-1]:
                est_dir = 1
                ratio = dir_counts[1] / (total - dir_counts[0]) if (total - dir_counts[0]) > 0 else 0
            elif dir_counts[-1] > dir_counts[1]:
                est_dir = -1
                ratio = dir_counts[-1] / (total - dir_counts[0]) if (total - dir_counts[0]) > 0 else 0
            else:
                return None
            if ratio < msp:
                return None

            # 检查最后20秒有无反转
            for sec in range(280, 297):
                s = snaps.get(sec)
                s_prev = snaps.get(sec - 1)
                if s and s_prev and s_prev["dir"] == est_dir and s["dir"] == -est_dir:
                    return None  # 有反转, 不用跟随策略

            return est_dir
        return detect

    # ==================== 方案对比 ====================

    configs = []

    # 方案0: 单独反转 (无确认) — 基线
    configs.append(("方案0: 反转无确认(4:40后)单独", [
        ("反转4:40无确认", make_reversal_detector(180, 270, 280, 296, 0, 0.7)),
    ]))

    # 方案1: 单独反转 (确认8s) — 高胜率基线
    configs.append(("方案1: 反转确认8s(4:30后)单独", [
        ("反转4:30确认8s", make_reversal_detector(180, 270, 270, 295, 8, 0.7)),
    ]))

    # 方案2: 分层 — 确认8s优先 → 无确认兜底
    configs.append(("方案2: 确认8s优先 → 无确认兜底", [
        ("反转4:30确认8s", make_reversal_detector(180, 270, 270, 295, 8, 0.7)),
        ("反转4:40无确认", make_reversal_detector(180, 270, 280, 296, 0, 0.7)),
    ]))

    # 方案3: 分层 — 确认5s优先 → 无确认兜底
    configs.append(("方案3: 确认5s优先 → 无确认兜底", [
        ("反转4:30确认5s", make_reversal_detector(180, 270, 270, 295, 5, 0.7)),
        ("反转4:40无确认", make_reversal_detector(180, 270, 280, 296, 0, 0.7)),
    ]))

    # 方案4: 三层 — 确认8s → 确认5s → 无确认
    configs.append(("方案4: 确认8s → 确认5s → 无确认", [
        ("反转4:30确认8s", make_reversal_detector(180, 270, 270, 295, 8, 0.7)),
        ("反转4:30确认5s", make_reversal_detector(180, 270, 270, 295, 5, 0.7)),
        ("反转4:40无确认", make_reversal_detector(180, 270, 280, 296, 0, 0.7)),
    ]))

    # 方案5: 三层 — 确认8s → 确认3s → 无确认
    configs.append(("方案5: 确认8s → 确认3s → 无确认", [
        ("反转4:30确认8s", make_reversal_detector(180, 270, 270, 295, 8, 0.7)),
        ("反转4:30确认3s", make_reversal_detector(180, 270, 270, 295, 3, 0.7)),
        ("反转4:40无确认", make_reversal_detector(180, 270, 280, 296, 0, 0.7)),
    ]))

    # 方案6: 反转 + 跟随策略 (无反转时跟随稳定方向)
    configs.append(("方案6: 反转8s + 跟随稳定方向(90%)", [
        ("反转4:30确认8s", make_reversal_detector(180, 270, 270, 295, 8, 0.7)),
        ("跟随稳定方向", make_follow_detector(180, 270, 0.9)),
    ]))

    # 方案7: 三层全覆盖
    configs.append(("方案7: 反转8s → 无确认 → 跟随(90%)", [
        ("反转4:30确认8s", make_reversal_detector(180, 270, 270, 295, 8, 0.7)),
        ("反转4:40无确认", make_reversal_detector(180, 270, 280, 296, 0, 0.7)),
        ("跟随稳定方向", make_follow_detector(180, 270, 0.9)),
    ]))

    # 方案8: 四层全覆盖
    configs.append(("方案8: 8s → 5s → 无确认 → 跟随(90%)", [
        ("反转4:30确认8s", make_reversal_detector(180, 270, 270, 295, 8, 0.7)),
        ("反转4:30确认5s", make_reversal_detector(180, 270, 270, 295, 5, 0.7)),
        ("反转4:40无确认", make_reversal_detector(180, 270, 280, 296, 0, 0.7)),
        ("跟随稳定方向", make_follow_detector(180, 270, 0.9)),
    ]))

    # ==================== 信号重叠分析 ====================
    print(f"\n\n{'='*90}")
    print("信号重叠分析 (测试集)")
    print(f"{'='*90}")

    det_A = make_reversal_detector(180, 270, 270, 295, 8, 0.7)  # 确认8s
    det_B_5s = make_reversal_detector(180, 270, 270, 295, 5, 0.7)  # 确认5s
    det_C = make_reversal_detector(180, 270, 280, 296, 0, 0.7)  # 无确认4:40
    det_D = make_follow_detector(180, 270, 0.9)  # 跟随

    a_set, b5_set, c_set, d_set = set(), set(), set(), set()
    for i, bar in enumerate(test):
        if bar["final_dir"] == 0:
            continue
        if det_A(bar) is not None: a_set.add(i)
        if det_B_5s(bar) is not None: b5_set.add(i)
        if det_C(bar) is not None: c_set.add(i)
        if det_D(bar) is not None: d_set.add(i)

    total_bars = sum(1 for b in test if b["final_dir"] != 0)
    print(f"\n  有效K线总数: {total_bars}")
    print(f"  反转确认8s(A): {len(a_set)}笔 ({len(a_set)/total_bars:.1%})")
    print(f"  反转确认5s(B): {len(b5_set)}笔 ({len(b5_set)/total_bars:.1%})")
    print(f"  反转无确认(C):  {len(c_set)}笔 ({len(c_set)/total_bars:.1%})")
    print(f"  跟随稳定方向(D): {len(d_set)}笔 ({len(d_set)/total_bars:.1%})")
    print(f"\n  A∩C (8s也在无确认中): {len(a_set & c_set)} / {len(a_set)} ({len(a_set & c_set)/max(len(a_set),1):.0%})")
    print(f"  B∩C (5s也在无确认中): {len(b5_set & c_set)} / {len(b5_set)} ({len(b5_set & c_set)/max(len(b5_set),1):.0%})")
    print(f"  A∩B (8s也在5s中):     {len(a_set & b5_set)} / {len(a_set)} ({len(a_set & b5_set)/max(len(a_set),1):.0%})")
    print(f"  C∩D (无确认与跟随重叠): {len(c_set & d_set)}")
    print(f"  A∪C (反转合集):       {len(a_set | c_set)}笔")
    print(f"  A∪B∪C (所有反转合集): {len(a_set | b5_set | c_set)}笔")
    print(f"  A∪C∪D (反转+跟随):   {len(a_set | c_set | d_set)}笔 ({len(a_set | c_set | d_set)/total_bars:.1%})")

    # 仅C有而A没有的 (无确认兜底新增)
    c_only = c_set - a_set
    c_only_wins = sum(1 for i in c_only if det_C(test[i]) == test[i]["final_dir"])
    print(f"\n  C独有(A没触发): {len(c_only)}笔, 胜率{c_only_wins/max(len(c_only),1):.0%}")

    b5_only = b5_set - a_set
    b5_only_wins = sum(1 for i in b5_only if det_B_5s(test[i]) == test[i]["final_dir"])
    print(f"  B独有(A没触发): {len(b5_only)}笔, 胜率{b5_only_wins/max(len(b5_only),1):.0%}")

    # D中排除所有反转的
    d_excl = d_set - a_set - b5_set - c_set
    d_excl_wins = sum(1 for i in d_excl if det_D(test[i]) == test[i]["final_dir"])
    print(f"  D独有(无反转时): {len(d_excl)}笔, 胜率{d_excl_wins/max(len(d_excl),1):.0%}")

    # ==================== 运行所有方案 ====================
    print(f"\n\n{'='*90}")
    print("测试集: 各方案对比")
    print(f"{'='*90}")

    all_test = []
    for label, strategies in configs:
        daily, stats = run_layered(test, strategies)
        r = print_results(label, daily, stats, test_dates)
        all_test.append(r)

    # ==================== 汇总对比表 ====================
    print(f"\n\n{'='*90}")
    print("汇总对比")
    print(f"{'='*90}")
    print(f"\n  {'方案':<40} │ {'笔':>4} {'胜率':>5} │ {'日均笔':>5} {'日均PnL':>8} {'日盈利比':>7} │ {'盈日':>4}")
    print(f"  {'─'*88}")
    for r in all_test:
        if r is None:
            continue
        mark = " ★" if r["avg_daily_pnl"] > 5 else ""
        print(f"  {r['label']:<40} │ {r['total_bets']:>4} {r['wr']:>4.0%} │ "
              f"{r['avg_daily_bets']:>5.1f} {r['avg_daily_pnl']:>+8.2f} {r['avg_ratio']:>+6.1%} │ "
              f"{r['profitable_days']}/{r['days']}{mark}")

    # ==================== 训练集验证 ====================
    print(f"\n\n{'='*90}")
    print("训练集验证")
    print(f"{'='*90}")
    print(f"\n  {'方案':<40} │ {'笔':>4} {'胜率':>5} │ {'日均笔':>5} {'日均PnL':>8} {'日盈利比':>7} │ {'盈日':>4}")
    print(f"  {'─'*88}")
    for label, strategies in configs:
        daily, stats = run_layered(train, strategies)
        td = {d: daily[d] for d in sorted(daily.keys()) if d in train_dates}
        if not td:
            continue
        tb = sum(v["bets"] for v in td.values())
        tw = sum(v["wins"] for v in td.values())
        tp = sum(v["pnl"] for v in td.values())
        dy = len(td)
        wr = tw / tb if tb > 0 else 0
        adb = tb / dy
        adp = tp / dy
        ar = adp / adb if adb > 0 else 0
        pd_ = sum(1 for v in td.values() if v["pnl"] > 0)
        print(f"  {label:<40} │ {tb:>4} {wr:>4.0%} │ "
              f"{adb:>5.1f} {adp:>+8.2f} {ar:>+6.1%} │ {pd_}/{dy}")


if __name__ == "__main__":
    main()
