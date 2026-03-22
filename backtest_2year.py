"""
2年回测 + 每日盈利统计
======================
5min数据仅35天，改用15min数据(738天/71063条)验证策略在长周期的表现。
同时测试5min数据作为对照。
"""

import psycopg2
import pandas as pd
import numpy as np
from collections import defaultdict


def fetch_klines(interval="15m"):
    conn = psycopg2.connect(
        dbname="trading_bot", user="fitztalbot",
        password="fitz-1992", host="localhost",
    )
    df = pd.read_sql(f"""
        SELECT time, open, high, low, close, volume, num_trades
        FROM klines WHERE symbol='BTCUSDT' AND interval='{interval}'
        ORDER BY time ASC
    """, conn, parse_dates=["time"])
    conn.close()
    return df


def prepare(df):
    df = df.copy()
    df["direction"] = np.sign(df["close"] - df["open"])
    df["change_pct"] = (df["close"] - df["open"]) / df["open"]

    for n in [3, 5, 7]:
        df[f"up_count_{n}"] = df["direction"].rolling(n).apply(lambda x: (x > 0).sum())

    df["ema_5"] = df["close"].ewm(span=5, adjust=False).mean()
    df["ema_20"] = df["close"].ewm(span=20, adjust=False).mean()

    delta = df["close"].diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.ewm(com=13, min_periods=14).mean()
    avg_loss = loss.ewm(com=13, min_periods=14).mean()
    df["rsi_14"] = 100 - (100 / (1 + avg_gain / avg_loss))

    df["vol_ma_10"] = df["volume"].rolling(10).mean()
    df["vol_ratio"] = df["volume"] / df["vol_ma_10"].replace(0, np.nan)

    streak = np.zeros(len(df))
    for i in range(1, len(df)):
        if df.iloc[i]["direction"] == df.iloc[i - 1]["direction"] and df.iloc[i]["direction"] != 0:
            streak[i] = streak[i - 1] + df.iloc[i]["direction"]
        else:
            streak[i] = df.iloc[i]["direction"]
    df["streak"] = streak

    df["date"] = df["time"].dt.date
    return df


def gen_signals(df):
    sigs = {}

    # 动量_5
    sigs["动量_5"] = np.where(df["up_count_5"] > 2.5, 1, -1)

    # 成交量动量_5
    base = np.where(df["up_count_5"] > 2.5, 1, -1)
    sigs["成交量动量_5"] = np.where(df["vol_ratio"] > 1.0, base, 0)

    # 复合V1: 动量+RSI+量
    sig1 = np.zeros(len(df))
    for i in range(len(df)):
        row = df.iloc[i]
        if pd.isna(row["up_count_5"]) or pd.isna(row["rsi_14"]) or pd.isna(row["vol_ratio"]):
            continue
        mom = 1 if row["up_count_5"] > 2.5 else -1
        rsi_ok = (mom == 1 and row["rsi_14"] > 45) or (mom == -1 and row["rsi_14"] < 55)
        vol_ok = row["vol_ratio"] > 0.8
        if rsi_ok and vol_ok:
            sig1[i] = mom
    sigs["复合V1_动量+RSI+量"] = sig1

    # 复合V3: 连续K线+量
    sig3 = np.zeros(len(df))
    for i in range(len(df)):
        row = df.iloc[i]
        if pd.isna(row["streak"]) or pd.isna(row["vol_ratio"]):
            continue
        if abs(row["streak"]) >= 2 and row["vol_ratio"] > 1.0:
            sig3[i] = 1 if row["streak"] > 0 else -1
    sigs["复合V3_连续K线+量"] = sig3

    return sigs


def backtest(df, signals, max_loss=1, cooldown=1, bet_size=1.0):
    """返回每日明细 + 汇总"""
    consec_loss = 0
    cool = 0
    wins = losses = 0
    peak_pnl = 0
    cumul_pnl = 0
    max_dd = 0

    daily = defaultdict(lambda: {"wins": 0, "losses": 0, "bets": 0, "pnl": 0.0})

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

        date = df.iloc[i]["date"]
        daily[date]["bets"] += 1

        if sig == actual:
            cumul_pnl += bet_size
            wins += 1
            consec_loss = 0
            daily[date]["wins"] += 1
            daily[date]["pnl"] += bet_size
        else:
            cumul_pnl -= bet_size
            losses += 1
            consec_loss += 1
            daily[date]["losses"] += 1
            daily[date]["pnl"] -= bet_size

        if cumul_pnl > peak_pnl:
            peak_pnl = cumul_pnl
        dd = peak_pnl - cumul_pnl
        if dd > max_dd:
            max_dd = dd

        if consec_loss >= max_loss:
            cool = cooldown
            consec_loss = 0

    total = wins + losses
    return {
        "bets": total, "wins": wins, "losses": losses,
        "win_rate": wins / total if total > 0 else 0,
        "pnl": cumul_pnl, "max_dd": max_dd,
        "daily": dict(daily),
    }


def print_daily_stats(result, name, interval_label):
    """每日盈利统计"""
    daily = result["daily"]
    if not daily:
        return

    dates = sorted(daily.keys())
    total_days = len(dates)
    daily_pnls = [daily[d]["pnl"] for d in dates]
    daily_bets = [daily[d]["bets"] for d in dates]
    daily_wins = [daily[d]["wins"] for d in dates]

    profit_days = sum(1 for p in daily_pnls if p > 0)
    loss_days = sum(1 for p in daily_pnls if p < 0)
    even_days = sum(1 for p in daily_pnls if p == 0)

    avg_pnl = np.mean(daily_pnls)
    avg_bets = np.mean(daily_bets)
    avg_wins = np.mean(daily_wins)
    avg_profit_on_win_day = np.mean([p for p in daily_pnls if p > 0]) if profit_days > 0 else 0
    avg_loss_on_loss_day = np.mean([p for p in daily_pnls if p < 0]) if loss_days > 0 else 0

    print(f"\n{'─'*60}")
    print(f"每日统计: {name} ({interval_label})")
    print(f"{'─'*60}")
    print(f"  总交易天数:        {total_days}")
    print(f"  盈利天数:          {profit_days} ({profit_days/total_days:.1%})")
    print(f"  亏损天数:          {loss_days} ({loss_days/total_days:.1%})")
    print(f"  平盘天数:          {even_days}")
    print(f"  每天平均下注:      {avg_bets:.1f} 笔")
    print(f"  每天平均盈利笔数:  {avg_wins:.1f} 笔")
    print(f"  每天平均盈亏:      {avg_pnl:+.2f} 美元 (每注1美元)")
    print(f"  盈利日平均赚:      {avg_profit_on_win_day:+.2f} 美元")
    print(f"  亏损日平均亏:      {avg_loss_on_loss_day:+.2f} 美元")
    print(f"  盈亏比(盈利日/亏损日): {abs(avg_profit_on_win_day/avg_loss_on_loss_day):.2f}" if loss_days > 0 else "")

    return {
        "total_days": total_days,
        "avg_bets": avg_bets,
        "avg_pnl": avg_pnl,
        "profit_days_pct": profit_days / total_days,
    }


def run_for_interval(interval, label):
    print(f"\n{'#'*80}")
    print(f"# {label}")
    print(f"{'#'*80}")

    df = fetch_klines(interval)
    print(f"数据量: {len(df)} 条")
    print(f"时间: {df['time'].min()} ~ {df['time'].max()}")

    df = prepare(df)
    warmup = 20
    df = df.iloc[warmup:].reset_index(drop=True)

    # 训练/测试拆分 (前60%/后40%)
    split = int(len(df) * 0.6)
    df_train = df.iloc[:split].reset_index(drop=True)
    df_test = df.iloc[split:].reset_index(drop=True)

    train_days = (df_train["date"].max() - df_train["date"].min()).days
    test_days = (df_test["date"].max() - df_test["date"].min()).days

    print(f"训练集: {len(df_train)} 条, {df_train['date'].min()} ~ {df_train['date'].max()} ({train_days}天)")
    print(f"测试集: {len(df_test)} 条, {df_test['date'].min()} ~ {df_test['date'].max()} ({test_days}天)")

    sigs_train = gen_signals(df_train)
    sigs_test = gen_signals(df_test)
    sigs_all = gen_signals(df)

    # 策略对比
    print(f"\n{'策略':<22} │ {'训练胜率':>8} {'训练盈亏':>9} │ {'测试胜率':>8} {'测试盈亏':>9} {'测试回撤':>8}")
    print("─" * 85)

    test_results = {}
    for name in sigs_train:
        r_tr = backtest(df_train, sigs_train[name])
        r_te = backtest(df_test, sigs_test[name])
        test_results[name] = r_te
        diff = r_te["win_rate"] - r_tr["win_rate"]
        print(f"{name:<22} │ {r_tr['win_rate']:>7.1%} {r_tr['pnl']:>+9.1f} │ "
              f"{r_te['win_rate']:>7.1%} {r_te['pnl']:>+9.1f} {r_te['max_dd']:>8.1f}  "
              f"(差{diff:+.1%})")

    # 每日盈利统计（用全量数据）
    all_results = {}
    for name in sigs_all:
        r = backtest(df, sigs_all[name])
        all_results[name] = r

    for name in sigs_all:
        print_daily_stats(all_results[name], name, label)

    # Walk-forward 按季度
    print(f"\n{'─'*60}")
    print(f"Walk-forward 按月验证")
    print(f"{'─'*60}")

    df["month"] = df["time"].dt.to_period("M")
    months = sorted(df["month"].unique())

    for name in ["复合V3_连续K线+量", "动量_5"]:
        print(f"\n--- {name} ---")
        print(f"{'月份':<10} {'训练条数':>8} {'测试条数':>8} │ {'训练胜率':>8} {'测试胜率':>8} {'测试盈亏':>9} {'日均盈亏':>8}")
        print("-" * 80)

        for i in range(2, len(months)):
            train_mask = df["month"].isin(months[:i])
            test_mask = df["month"] == months[i]

            df_tr = df[train_mask].reset_index(drop=True)
            df_te = df[test_mask].reset_index(drop=True)

            if len(df_te) < 20:
                continue

            sigs_tr = gen_signals(df_tr)
            sigs_te = gen_signals(df_te)

            r_tr = backtest(df_tr, sigs_tr[name])
            r_te = backtest(df_te, sigs_te[name])

            test_trading_days = len(r_te["daily"])
            daily_avg = r_te["pnl"] / test_trading_days if test_trading_days > 0 else 0

            bar = "█" * max(0, int(r_te["pnl"] / 20)) if r_te["pnl"] > 0 else "▒" * max(0, int(-r_te["pnl"] / 20))
            print(f"{str(months[i]):<10} {len(df_tr):>8} {len(df_te):>8} │ "
                  f"{r_tr['win_rate']:>7.1%} {r_te['win_rate']:>7.1%} {r_te['pnl']:>+9.1f} "
                  f"{daily_avg:>+8.2f}  {bar}")

    return all_results


def main():
    # 15min 测试 (2年数据)
    results_15m = run_for_interval("15m", "15min K线 (738天, ~2年)")

    # 5min 对照
    results_5m = run_for_interval("5m", "5min K线 (35天, 对照组)")

    # 汇总对比
    print(f"\n\n{'#'*80}")
    print(f"# 最终汇总: 每注1美元的日均收益")
    print(f"{'#'*80}")
    print(f"\n{'策略':<22} {'周期':>6} │ {'日均下注':>8} {'日均盈利':>8} {'日均盈利率':>10} {'胜率':>7}")
    print("─" * 75)

    for label, results in [("15m", results_15m), ("5m", results_5m)]:
        for name, r in results.items():
            daily = r["daily"]
            if not daily:
                continue
            dates = sorted(daily.keys())
            total_days = len(dates)
            avg_bets = sum(daily[d]["bets"] for d in dates) / total_days
            avg_pnl = sum(daily[d]["pnl"] for d in dates) / total_days
            # 日均盈利率 = 日均盈利 / 日均投入
            # 每注1美元，日均投入 = 日均下注数
            roi = avg_pnl / avg_bets if avg_bets > 0 else 0
            print(f"{name:<22} {label:>6} │ {avg_bets:>8.1f} {avg_pnl:>+8.2f} "
                  f"{roi:>9.1%} {r['win_rate']:>7.1%}")


if __name__ == "__main__":
    main()
