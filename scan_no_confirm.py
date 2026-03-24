"""
无确认时间策略全面扫描
======================
复用 test_late_reversal.py 的数据加载和反转检测逻辑,
扫描所有 confirm_secs=0 的参数组合。
"""

from test_late_reversal import fetch_1s, build_bars, detect_late_reversal
from collections import defaultdict

def main():
    print("加载1s数据...")
    df_1s = fetch_1s()
    print(f"数据: {len(df_1s)}条, {df_1s['time'].min()} ~ {df_1s['time'].max()}")

    print("\n构建5min K线 (含完整秒级快照)...")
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

    # 参数空间
    stable_starts = [60, 90, 120, 150, 180]       # 稳定期起点: 1:00/1:30/2:00/2:30/3:00
    stable_ends = [240, 255, 270, 280]             # 稳定期终点: 4:00/4:15/4:30/4:40
    reversal_windows = [                            # (反转窗口起, 反转窗口止)
        (240, 295), (255, 295), (270, 295), (280, 296),
        (240, 290), (255, 290), (270, 290),
    ]
    min_stable_pcts = [0.7, 0.8, 0.9]
    confirm_secs = 0  # 无确认

    print(f"\n{'='*100}")
    print("无确认策略全面扫描 (confirm_secs=0)")
    print(f"{'='*100}")
    print(f"\n{'描述':<55} │ {'训笔':>4} {'训胜率':>6} │ {'测笔':>4} {'测胜率':>6} │ {'日均':>4} {'训测差':>5}")
    print("─" * 95)

    results = []

    for ss in stable_starts:
        for se in stable_ends:
            if se <= ss:
                continue
            for rws, rwe in reversal_windows:
                if rws < se:
                    continue  # 反转窗口应在稳定期之后
                if rws != se and rws != se + 10:
                    continue  # 只测试紧接稳定期结束的反转窗口
                for msp in min_stable_pcts:
                    tr_w, tr_l = 0, 0
                    te_w, te_l = 0, 0
                    te_daily = defaultdict(lambda: {"w": 0, "l": 0})

                    for bar in train:
                        if bar["final_dir"] == 0:
                            continue
                        rev = detect_late_reversal(bar, ss, se, rws, rwe, confirm_secs, msp)
                        if rev is None:
                            continue
                        if rev["new_dir"] == bar["final_dir"]:
                            tr_w += 1
                        else:
                            tr_l += 1

                    for bar in test:
                        if bar["final_dir"] == 0:
                            continue
                        rev = detect_late_reversal(bar, ss, se, rws, rwe, confirm_secs, msp)
                        if rev is None:
                            continue
                        if rev["new_dir"] == bar["final_dir"]:
                            te_w += 1
                            te_daily[bar["date"]]["w"] += 1
                        else:
                            te_l += 1
                            te_daily[bar["date"]]["l"] += 1

                    tr_t = tr_w + tr_l
                    te_t = te_w + te_l
                    if tr_t < 10 or te_t < 10:
                        continue

                    tr_wr = tr_w / tr_t
                    te_wr = te_w / te_t
                    te_per_day = te_t / len(test_dates)
                    gap = abs(tr_wr - te_wr)

                    ss_m = f"{ss//60}:{ss%60:02d}"
                    se_m = f"{se//60}:{se%60:02d}"
                    rws_m = f"{rws//60}:{rws%60:02d}"

                    desc = f"{ss_m}-{se_m}稳定({msp:.0%}), {rws_m}后反转, 无确认"
                    mark = " ★★" if te_wr >= 0.80 and te_per_day >= 20 else (" ★" if te_wr >= 0.80 else "")

                    results.append({
                        "desc": desc, "tr_t": tr_t, "tr_wr": tr_wr,
                        "te_t": te_t, "te_wr": te_wr, "te_per_day": te_per_day,
                        "gap": gap, "te_daily": dict(te_daily),
                        "params": (ss, se, rws, rwe, confirm_secs, msp),
                    })

                    print(f"  {desc:<53} │ {tr_t:>4} {tr_wr:>5.1%} │ {te_t:>4} {te_wr:>5.1%} │ {te_per_day:>4.1f} {gap:>4.1%}{mark}")

    # 筛选测试集胜率>=75%的, 按胜率排序
    good = [r for r in results if r["te_wr"] >= 0.75]
    good.sort(key=lambda x: (-x["te_wr"], -x["te_per_day"]))

    print(f"\n\n{'='*100}")
    print(f"测试集胜率 ≥ 75% 的策略 (按胜率降序)")
    print(f"{'='*100}")
    print(f"\n{'排名':>3} {'描述':<55} │ {'训笔':>4} {'训胜率':>6} │ {'测笔':>4} {'测胜率':>6} │ {'日均':>4}")
    print("─" * 100)

    for i, r in enumerate(good, 1):
        mark = " ★★" if r["te_wr"] >= 0.80 and r["te_per_day"] >= 20 else (" ★" if r["te_wr"] >= 0.80 else "")
        print(f"  {i:>2} {r['desc']:<53} │ {r['tr_t']:>4} {r['tr_wr']:>5.1%} │ {r['te_t']:>4} {r['te_wr']:>5.1%} │ {r['te_per_day']:>4.1f}{mark}")

    # 胜率>=80%的详细每日明细
    top = [r for r in good if r["te_wr"] >= 0.80]
    if top:
        print(f"\n\n{'='*100}")
        print("测试集胜率 ≥ 80% 的策略 — 每日明细")
        print(f"{'='*100}")

        for r in top[:10]:
            print(f"\n>>> {r['desc']} <<<")
            print(f"    训练: {r['tr_t']}笔, 胜率{r['tr_wr']:.1%}  |  测试: {r['te_t']}笔, 胜率{r['te_wr']:.1%}  |  日均{r['te_per_day']:.1f}笔")
            for d in sorted(r["te_daily"].keys()):
                dd = r["te_daily"][d]
                t = dd["w"] + dd["l"]
                wr = dd["w"] / t if t > 0 else 0
                bar_vis = "█" * dd["w"] + "░" * dd["l"]
                print(f"      {d}: {t}笔, 胜率{wr:>5.0%}  {bar_vis}")


if __name__ == "__main__":
    main()
