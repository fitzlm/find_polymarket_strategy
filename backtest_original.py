"""
测试用户原始策略 + 训练/测试集拆分
===================================

用户策略：
- 每根5min K线下注（买涨或买跌）
- 赔付：赢 +100%（投1赚1），输 -100%（投1全亏）
- 赢了继续下注，连输2次停手
- 停手后等下一根K线再重新开始

两部分：
Part 1: 用户原始策略（随机50%、固定方向、实际市场涨跌比例）
Part 2: 之前最强策略的 train/test 分离验证
"""

import psycopg2
import pandas as pd
import numpy as np


def fetch_data():
    conn = psycopg2.connect(
        dbname="trading_bot", user="fitztalbot",
        password="fitz-1992", host="localhost",
    )
    df = pd.read_sql("""
        SELECT time, open, high, low, close, volume, num_trades
        FROM klines WHERE symbol='BTCUSDT' AND interval='5m'
        ORDER BY time ASC
    """, conn, parse_dates=["time"])
    conn.close()
    df["direction"] = np.sign(df["close"] - df["open"])
    return df


def run_strategy(outcomes, max_consec_loss=2, cooldown=1, bet_size=1.0, initial=100.0):
    """
    运行用户原始策略

    outcomes: 数组，1=赢，0=输
    每注赢+bet_size，输-bet_size（盈亏比例100%）
    连输max_consec_loss次停手，冷却cooldown根后重新入场
    """
    capital = initial
    consec_loss = 0
    cool = 0
    wins = losses = 0
    rounds = 0  # 一轮 = 从入场到停手
    round_pnl = 0
    round_results = []  # 每轮的盈亏
    peak = initial
    max_dd = 0
    capital_curve = [initial]

    for outcome in outcomes:
        if cool > 0:
            cool -= 1
            capital_curve.append(capital)
            continue

        if outcome == 1:
            capital += bet_size
            wins += 1
            consec_loss = 0
            round_pnl += bet_size
        else:
            capital -= bet_size
            losses += 1
            consec_loss += 1
            round_pnl -= bet_size

        if capital > peak:
            peak = capital
        dd = peak - capital
        if dd > max_dd:
            max_dd = dd

        capital_curve.append(capital)

        if consec_loss >= max_consec_loss:
            cool = cooldown
            consec_loss = 0
            round_results.append(round_pnl)
            round_pnl = 0
            rounds += 1

        if capital <= 0:
            break

    # 最后一轮未结束的
    if round_pnl != 0:
        round_results.append(round_pnl)
        rounds += 1

    total = wins + losses
    return {
        "total_bets": total,
        "wins": wins,
        "losses": losses,
        "win_rate": wins / total if total > 0 else 0,
        "pnl": capital - initial,
        "final_capital": capital,
        "max_dd": max_dd,
        "rounds": rounds,
        "round_results": round_results,
        "capital_curve": capital_curve,
    }


# =====================================================
# Part 1: 用户原始策略测试
# =====================================================

def test_original_strategy(df):
    print("=" * 80)
    print("Part 1: 用户原始策略测试")
    print("规则: 赢+1/输-1, 连输2次停手, 冷却1根")
    print("=" * 80)

    # 过滤掉平盘
    df_valid = df[df["direction"] != 0].reset_index(drop=True)
    n = len(df_valid)
    actual_up_rate = (df_valid["direction"] == 1).mean()
    print(f"\n有效K线数: {n} (排除平盘)")
    print(f"实际涨的比例: {actual_up_rate:.1%}, 跌的比例: {1-actual_up_rate:.1%}")

    # --- 场景1: 纯随机50% (蒙特卡洛模拟) ---
    print(f"\n{'─'*60}")
    print("场景1: 纯随机50%胜率 (蒙特卡洛1000次模拟)")
    print(f"{'─'*60}")

    mc_pnls = []
    mc_dds = []
    mc_busts = 0
    for seed in range(1000):
        rng = np.random.RandomState(seed)
        outcomes = rng.choice([1, 0], size=n, p=[0.5, 0.5])
        r = run_strategy(outcomes)
        mc_pnls.append(r["pnl"])
        mc_dds.append(r["max_dd"])
        if r["final_capital"] <= 0:
            mc_busts += 1

    mc_pnls = np.array(mc_pnls)
    print(f"  平均盈亏:    {mc_pnls.mean():+.1f}")
    print(f"  中位数盈亏:  {np.median(mc_pnls):+.1f}")
    print(f"  标准差:      {mc_pnls.std():.1f}")
    print(f"  最好:        {mc_pnls.max():+.1f}")
    print(f"  最差:        {mc_pnls.min():+.1f}")
    print(f"  盈利概率:    {(mc_pnls > 0).mean():.1%}")
    print(f"  破产次数:    {mc_busts}/1000")
    print(f"  平均最大回撤: {np.mean(mc_dds):.1f}")

    # --- 场景2: 始终买涨 ---
    print(f"\n{'─'*60}")
    print("场景2: 始终买涨 (用实际市场数据)")
    print(f"{'─'*60}")
    outcomes_long = (df_valid["direction"] == 1).astype(int).values
    r = run_strategy(outcomes_long)
    print(f"  下注数: {r['total_bets']}, 胜率: {r['win_rate']:.1%}")
    print(f"  盈亏: {r['pnl']:+.1f}, 最大回撤: {r['max_dd']:.1f}")
    print(f"  轮数: {r['rounds']}")

    # --- 场景3: 始终买跌 ---
    print(f"\n{'─'*60}")
    print("场景3: 始终买跌 (用实际市场数据)")
    print(f"{'─'*60}")
    outcomes_short = (df_valid["direction"] == -1).astype(int).values
    r = run_strategy(outcomes_short)
    print(f"  下注数: {r['total_bets']}, 胜率: {r['win_rate']:.1%}")
    print(f"  盈亏: {r['pnl']:+.1f}, 最大回撤: {r['max_dd']:.1f}")

    # --- 场景4: 随机买涨买跌（用实际数据判定输赢）---
    print(f"\n{'─'*60}")
    print("场景4: 随机买涨买跌 (实际数据判定, 蒙特卡洛1000次)")
    print(f"{'─'*60}")
    actuals = df_valid["direction"].values
    mc_pnls2 = []
    for seed in range(1000):
        rng = np.random.RandomState(seed)
        predictions = rng.choice([1, -1], size=n)
        outcomes = (predictions == actuals).astype(int)
        r = run_strategy(outcomes)
        mc_pnls2.append(r["pnl"])

    mc_pnls2 = np.array(mc_pnls2)
    print(f"  平均盈亏:    {mc_pnls2.mean():+.1f}")
    print(f"  中位数盈亏:  {np.median(mc_pnls2):+.1f}")
    print(f"  盈利概率:    {(mc_pnls2 > 0).mean():.1%}")
    print(f"  最好:        {mc_pnls2.max():+.1f}")
    print(f"  最差:        {mc_pnls2.min():+.1f}")

    # --- 场景5: 不同连败停手参数对比 ---
    print(f"\n{'─'*60}")
    print("场景5: 不同停手参数对比 (随机50%, 各模拟1000次取平均)")
    print(f"{'─'*60}")
    print(f"{'连败停手':>8} {'冷却':>6} {'平均盈亏':>10} {'盈利概率':>10} {'平均回撤':>10}")
    print("-" * 55)
    for ml in [1, 2, 3, 5, 999]:
        for cd in [0, 1, 3, 5]:
            pnls = []
            dds = []
            for seed in range(1000):
                rng = np.random.RandomState(seed)
                outcomes = rng.choice([1, 0], size=n, p=[0.5, 0.5])
                r = run_strategy(outcomes, max_consec_loss=ml, cooldown=cd)
                pnls.append(r["pnl"])
                dds.append(r["max_dd"])
            label = f"{ml}" if ml < 999 else "不停手"
            print(f"{label:>8} {cd:>6} {np.mean(pnls):>+10.1f} "
                  f"{(np.array(pnls) > 0).mean():>9.1%} {np.mean(dds):>10.1f}")

    # --- 场景6: 轮次分析 ---
    print(f"\n{'─'*60}")
    print("场景6: 单轮盈亏分布分析 (连输2次停手)")
    print(f"{'─'*60}")
    print("一轮 = 入场 → 连输2次 → 停手")
    print("可能的结果模式:")
    print("  输输         → 盈亏 = -2")
    print("  赢输输       → 盈亏 = -1")
    print("  赢赢输输     → 盈亏 =  0")
    print("  赢赢赢输输   → 盈亏 = +1")
    print("  赢×N 输输    → 盈亏 = N-2")
    print()
    print("在50%胜率下，每轮的概率分布:")
    print(f"{'模式':<20} {'概率':>10} {'盈亏':>6} {'期望贡献':>10}")
    print("-" * 50)

    total_ev = 0
    for n_wins in range(20):
        # 概率 = (0.5)^n_wins * (0.5)^2 = 0.5^(n_wins+2)
        prob = 0.5 ** (n_wins + 2)
        pnl = n_wins - 2
        ev_contrib = prob * pnl
        total_ev += ev_contrib
        if prob > 0.0001:
            pattern = f"{'赢' * n_wins}输输"
            print(f"  {pattern:<18} {prob:>9.4f} {pnl:>+6} {ev_contrib:>+10.4f}")

    print(f"\n  每轮期望值 = {total_ev:+.4f}")
    print(f"  (理论上50%胜率 + 1:1赔付, 任何停手规则的期望值都是0)")


# =====================================================
# Part 2: 训练/测试集拆分验证
# =====================================================

def calc_ema(s, span):
    return s.ewm(span=span, adjust=False).mean()

def calc_rsi(s, period=14):
    delta = s.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))

def prepare(df):
    df = df.copy()
    df["direction"] = np.sign(df["close"] - df["open"])
    df["change_pct"] = (df["close"] - df["open"]) / df["open"]
    for n in [3, 5, 7]:
        df[f"up_count_{n}"] = df["direction"].rolling(n).apply(lambda x: (x > 0).sum())
    df["ema_5"] = calc_ema(df["close"], 5)
    df["ema_20"] = calc_ema(df["close"], 20)
    df["rsi_14"] = calc_rsi(df["close"], 14)
    df["vol_ma_10"] = df["volume"].rolling(10).mean()
    df["vol_ratio"] = df["volume"] / df["vol_ma_10"].replace(0, np.nan)
    # 连涨/连跌
    streak = np.zeros(len(df))
    for i in range(1, len(df)):
        if df.iloc[i]["direction"] == df.iloc[i - 1]["direction"] and df.iloc[i]["direction"] != 0:
            streak[i] = streak[i - 1] + df.iloc[i]["direction"]
        else:
            streak[i] = df.iloc[i]["direction"]
    df["streak"] = streak
    return df


def backtest_signal(df, signals, max_loss=1, cooldown=1):
    """用信号方向 vs 实际方向判定输赢"""
    capital = 100.0
    consec_loss = 0
    cool = 0
    wins = losses = 0
    peak = 100.0
    max_dd = 0

    for i in range(1, len(df)):
        sig = signals[i - 1]
        if cool > 0:
            cool -= 1
            continue
        if sig == 0:
            continue
        actual = df.iloc[i]["direction"]
        if actual == 0:
            continue

        if sig == actual:
            capital += 1
            wins += 1
            consec_loss = 0
        else:
            capital -= 1
            losses += 1
            consec_loss += 1

        if capital > peak:
            peak = capital
        dd = peak - capital
        if dd > max_dd:
            max_dd = dd

        if consec_loss >= max_loss:
            cool = cooldown
            consec_loss = 0
        if capital <= 0:
            break

    total = wins + losses
    return {
        "bets": total, "wins": wins, "losses": losses,
        "win_rate": wins / total if total > 0 else 0,
        "pnl": capital - 100.0, "max_dd": max_dd,
    }


def test_train_test_split(df):
    print(f"\n\n{'=' * 80}")
    print("Part 2: 训练/测试集拆分验证")
    print("=" * 80)

    df = prepare(df)
    warmup = 20
    df = df.iloc[warmup:].reset_index(drop=True)

    # 按时间拆分: 前60%训练, 后40%测试
    split = int(len(df) * 0.6)
    df_train = df.iloc[:split].reset_index(drop=True)
    df_test = df.iloc[split:].reset_index(drop=True)

    print(f"训练集: {len(df_train)} 条 ({df.iloc[0]['time']} ~ {df.iloc[split-1]['time']})")
    print(f"测试集: {len(df_test)} 条 ({df.iloc[split]['time']} ~ {df.iloc[-1]['time']})")

    # 策略信号生成函数
    def gen_signals(d):
        sigs = {}
        # 动量_5
        sigs["动量_5"] = np.where(d["up_count_5"] > 2.5, 1, -1)
        # 成交量动量_5
        base = np.where(d["up_count_5"] > 2.5, 1, -1)
        sigs["成交量动量_5"] = np.where(d["vol_ratio"] > 1.0, base, 0)
        # 复合V1
        sig = np.zeros(len(d))
        for i in range(len(d)):
            row = d.iloc[i]
            if pd.isna(row["up_count_5"]) or pd.isna(row["rsi_14"]) or pd.isna(row["vol_ratio"]):
                continue
            mom = 1 if row["up_count_5"] > 2.5 else -1
            rsi_ok = (mom == 1 and row["rsi_14"] > 45) or (mom == -1 and row["rsi_14"] < 55)
            vol_ok = row["vol_ratio"] > 0.8
            if rsi_ok and vol_ok:
                sig[i] = mom
        sigs["复合V1_动量+RSI+量"] = sig
        # 复合V3
        sig3 = np.zeros(len(d))
        for i in range(len(d)):
            row = d.iloc[i]
            if pd.isna(row["streak"]) or pd.isna(row["vol_ratio"]):
                continue
            if abs(row["streak"]) >= 2 and row["vol_ratio"] > 1.0:
                sig3[i] = 1 if row["streak"] > 0 else -1
        sigs["复合V3_连续K线+量"] = sig3
        return sigs

    train_sigs = gen_signals(df_train)
    test_sigs = gen_signals(df_test)

    print(f"\n{'策略':<22} {'训练胜率':>8} {'训练盈亏':>9} │ {'测试胜率':>8} {'测试盈亏':>9} {'测试回撤':>8} │ {'差异':>6}")
    print("─" * 90)

    for name in train_sigs:
        r_train = backtest_signal(df_train, train_sigs[name])
        r_test = backtest_signal(df_test, test_sigs[name])
        diff = r_test["win_rate"] - r_train["win_rate"]
        marker = "⚠" if abs(diff) > 0.05 else "✓"
        print(f"{name:<22} {r_train['win_rate']:>7.1%} {r_train['pnl']:>+9.1f} │ "
              f"{r_test['win_rate']:>7.1%} {r_test['pnl']:>+9.1f} {r_test['max_dd']:>8.1f} │ "
              f"{diff:>+5.1%} {marker}")

    # 滚动前推验证 (Walk-forward)
    print(f"\n{'─'*60}")
    print("Walk-forward 验证 (每次用前N周训练, 后1周测试)")
    print(f"{'─'*60}")

    df["time"] = pd.to_datetime(df["time"], utc=True)
    df["week"] = df["time"].dt.isocalendar().week.astype(int)
    weeks = sorted(df["week"].unique())

    for name in ["复合V3_连续K线+量", "动量_5"]:
        print(f"\n--- {name} ---")
        print(f"{'测试周':>6} {'训练胜率':>8} │ {'测试胜率':>8} {'测试盈亏':>9}")
        print("-" * 45)

        for i in range(2, len(weeks)):
            train_mask = df["week"].isin(weeks[:i])
            test_mask = df["week"] == weeks[i]

            df_tr = df[train_mask].reset_index(drop=True)
            df_te = df[test_mask].reset_index(drop=True)

            if len(df_te) < 10:
                continue

            sigs_tr = gen_signals(df_tr)
            sigs_te = gen_signals(df_te)

            r_tr = backtest_signal(df_tr, sigs_tr[name])
            r_te = backtest_signal(df_te, sigs_te[name])

            bar = "+" * max(0, int(r_te["pnl"] / 10)) if r_te["pnl"] > 0 else "-" * max(0, int(-r_te["pnl"] / 10))
            print(f"W{weeks[i]:>4} {r_tr['win_rate']:>7.1%} │ "
                  f"{r_te['win_rate']:>7.1%} {r_te['pnl']:>+9.1f}  {bar}")


# =====================================================

def main():
    df = fetch_data()
    print(f"数据: {len(df)} 条 5min K线")
    print(f"时间: {df['time'].min()} ~ {df['time'].max()}")

    test_original_strategy(df)
    test_train_test_split(df)


if __name__ == "__main__":
    main()
