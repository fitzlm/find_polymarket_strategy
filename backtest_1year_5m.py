"""
复合V3（连续K线+量）策略 — BTC & ETH 1年5min数据回测
"""

import psycopg2
import pandas as pd
import numpy as np
from collections import defaultdict


def fetch(symbol):
    conn = psycopg2.connect(
        dbname="trading_bot", user="fitztalbot",
        password="fitz-1992", host="localhost",
    )
    df = pd.read_sql(f"""
        SELECT time, open, high, low, close, volume
        FROM klines WHERE symbol='{symbol}' AND interval='5m'
        ORDER BY time ASC
    """, conn, parse_dates=["time"])
    conn.close()
    return df


def prepare(df):
    df = df.copy()
    df["direction"] = np.sign(df["close"] - df["open"])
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
    df["month"] = df["time"].dt.to_period("M")
    return df


def sig_v3(df):
    sig = np.zeros(len(df))
    for i in range(len(df)):
        s, v = df.iloc[i]["streak"], df.iloc[i]["vol_ratio"]
        if pd.isna(s) or pd.isna(v):
            continue
        if abs(s) >= 2 and v > 1.0:
            sig[i] = 1 if s > 0 else -1
    return sig


def backtest(df, signals, max_loss=1, cooldown=1):
    consec_loss = 0
    cool = 0
    wins = losses = 0
    cumul = 0.0
    peak = 0.0
    max_dd = 0.0
    daily = defaultdict(lambda: {"w": 0, "l": 0, "bets": 0, "pnl": 0.0})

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

        d = df.iloc[i]["date"]
        daily[d]["bets"] += 1

        if sig == actual:
            cumul += 1; wins += 1; consec_loss = 0
            daily[d]["w"] += 1; daily[d]["pnl"] += 1
        else:
            cumul -= 1; losses += 1; consec_loss += 1
            daily[d]["l"] += 1; daily[d]["pnl"] -= 1

        if cumul > peak:
            peak = cumul
        dd = peak - cumul
        if dd > max_dd:
            max_dd = dd

        if consec_loss >= max_loss:
            cool = cooldown
            consec_loss = 0

    total = wins + losses
    return {
        "bets": total, "wins": wins, "losses": losses,
        "wr": wins / total if total > 0 else 0,
        "pnl": cumul, "max_dd": max_dd,
        "daily": dict(daily),
    }


def report(symbol, df):
    print(f"\n{'#'*80}")
    print(f"# {symbol}  5min  复合V3（连续K线+量）")
    print(f"# 数据: {len(df)} 条, {df['time'].min().date()} ~ {df['time'].max().date()}")
    print(f"{'#'*80}")

    df = prepare(df)
    warmup = 20
    df = df.iloc[warmup:].reset_index(drop=True)

    sig = sig_v3(df)

    # ── 全量 ──
    r = backtest(df, sig)
    daily = r["daily"]
    dates = sorted(daily.keys())
    total_days = len(dates)
    dpnl = [daily[d]["pnl"] for d in dates]
    dbets = [daily[d]["bets"] for d in dates]

    print(f"\n── 全量回测 ──")
    print(f"  总下注: {r['bets']},  胜: {r['wins']},  负: {r['losses']}")
    print(f"  胜率: {r['wr']:.1%}")
    print(f"  总盈亏: {r['pnl']:+.0f} 美元 (每注1美元)")
    print(f"  最大回撤: {r['max_dd']:.0f}")

    print(f"\n── 每日统计 ──")
    print(f"  交易天数: {total_days}")
    profit_d = sum(1 for p in dpnl if p > 0)
    loss_d = sum(1 for p in dpnl if p < 0)
    print(f"  盈利天: {profit_d} ({profit_d/total_days:.1%}),  亏损天: {loss_d} ({loss_d/total_days:.1%})")
    print(f"  日均下注: {np.mean(dbets):.1f} 笔")
    print(f"  日均盈利: {np.mean(dpnl):+.2f} 美元")
    if profit_d:
        print(f"  盈利日均赚: {np.mean([p for p in dpnl if p > 0]):+.2f}")
    if loss_d:
        print(f"  亏损日均亏: {np.mean([p for p in dpnl if p < 0]):+.2f}")

    # ── 训练/测试拆分 (前60%/后40%) ──
    split = int(len(df) * 0.6)
    df_tr = df.iloc[:split].reset_index(drop=True)
    df_te = df.iloc[split:].reset_index(drop=True)
    sig_tr = sig_v3(df_tr)
    sig_te = sig_v3(df_te)
    r_tr = backtest(df_tr, sig_tr)
    r_te = backtest(df_te, sig_te)

    tr_days = (df_tr["date"].max() - df_tr["date"].min()).days
    te_days = (df_te["date"].max() - df_te["date"].min()).days

    print(f"\n── 训练/测试拆分 ──")
    print(f"  训练: {df_tr['date'].min()} ~ {df_tr['date'].max()} ({tr_days}天)")
    print(f"    胜率={r_tr['wr']:.1%}, 盈亏={r_tr['pnl']:+.0f}, 回撤={r_tr['max_dd']:.0f}")
    print(f"  测试: {df_te['date'].min()} ~ {df_te['date'].max()} ({te_days}天)")
    print(f"    胜率={r_te['wr']:.1%}, 盈亏={r_te['pnl']:+.0f}, 回撤={r_te['max_dd']:.0f}")

    # ── 按月 Walk-forward ──
    months = sorted(df["month"].unique())
    print(f"\n── 按月表现 ──")
    print(f"  {'月份':<10} {'下注':>6} {'胜率':>7} {'盈亏':>8} {'日均盈亏':>8}  图")
    print(f"  {'-'*60}")

    monthly_pnls = []
    for m in months:
        mask = (df["month"] == m).values
        df_m = df[mask].reset_index(drop=True)
        sig_m = sig_v3(df_m)
        if len(df_m) < 20:
            continue
        r_m = backtest(df_m, sig_m)
        td = len(r_m["daily"])
        davg = r_m["pnl"] / td if td > 0 else 0
        monthly_pnls.append(r_m["pnl"])
        bar = "█" * max(0, int(r_m["pnl"] / 30)) if r_m["pnl"] > 0 else "▒" * max(0, int(-r_m["pnl"] / 30))
        print(f"  {str(m):<10} {r_m['bets']:>6} {r_m['wr']:>6.1%} {r_m['pnl']:>+8.0f} {davg:>+8.2f}  {bar}")

    profit_months = sum(1 for p in monthly_pnls if p > 0)
    loss_months = sum(1 for p in monthly_pnls if p < 0)
    print(f"\n  盈利月: {profit_months}/{len(monthly_pnls)},  亏损月: {loss_months}/{len(monthly_pnls)}")


def main():
    for sym in ["BTCUSDT", "ETHUSDT"]:
        df = fetch(sym)
        print(f"[{sym}] 加载 {len(df)} 条")
        report(sym, df)


if __name__ == "__main__":
    main()
