"""
深度分析：时段拆分 + 复合信号 + 资金管理优化
"""

import psycopg2
import pandas as pd
import numpy as np
from collections import defaultdict


# ===================== 数据获取 =====================

def fetch_5m_klines() -> pd.DataFrame:
    conn = psycopg2.connect(
        dbname="trading_bot", user="fitztalbot",
        password="fitz-1992", host="localhost",
    )
    query = """
        SELECT time, open, high, low, close, volume, num_trades
        FROM klines
        WHERE symbol = 'BTCUSDT' AND interval = '5m'
        ORDER BY time ASC
    """
    df = pd.read_sql(query, conn, parse_dates=["time"])
    conn.close()
    # 转为 UTC+8
    df["time"] = df["time"].dt.tz_convert("Asia/Shanghai")
    df["hour"] = df["time"].dt.hour
    df["weekday"] = df["time"].dt.weekday  # 0=周一
    return df


# ===================== 指标 =====================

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
    df["body_size"] = abs(df["close"] - df["open"])
    df["candle_range"] = df["high"] - df["low"]
    df["body_ratio"] = df["body_size"] / df["candle_range"].replace(0, np.nan)

    for n in [3, 5, 7, 10]:
        df[f"up_count_{n}"] = df["direction"].rolling(n).apply(lambda x: (x > 0).sum())
        df[f"momentum_{n}"] = df["close"].pct_change(n)

    df["ema_5"] = calc_ema(df["close"], 5)
    df["ema_10"] = calc_ema(df["close"], 10)
    df["ema_20"] = calc_ema(df["close"], 20)
    df["rsi_14"] = calc_rsi(df["close"], 14)

    df["vol_ma_10"] = df["volume"].rolling(10).mean()
    df["vol_ma_20"] = df["volume"].rolling(20).mean()
    df["vol_ratio"] = df["volume"] / df["vol_ma_10"].replace(0, np.nan)

    # 波动率 (过去10根K线的收益率标准差)
    df["volatility_10"] = df["change_pct"].rolling(10).std()

    # 连涨/连跌计数
    streak = np.zeros(len(df))
    for i in range(1, len(df)):
        if df.iloc[i]["direction"] == df.iloc[i-1]["direction"] and df.iloc[i]["direction"] != 0:
            streak[i] = streak[i-1] + df.iloc[i]["direction"]
        else:
            streak[i] = df.iloc[i]["direction"]
    df["streak"] = streak

    # 前一根K线特征
    df["prev_direction"] = df["direction"].shift(1)
    df["prev_body_ratio"] = df["body_ratio"].shift(1)
    df["prev_vol_ratio"] = df["vol_ratio"].shift(1)

    return df


# ===================== 回测引擎 =====================

def backtest(df, signals, max_loss=1, cooldown=1, bet_size=1.0, initial=100.0):
    capital = initial
    consec_loss = 0
    cool_remain = 0
    wins = losses = 0
    peak = initial
    max_dd = 0
    pnl_curve = []

    for i in range(1, len(df)):
        sig = signals[i - 1]
        if cool_remain > 0:
            cool_remain -= 1
            pnl_curve.append(capital - initial)
            continue
        if sig == 0:
            pnl_curve.append(capital - initial)
            continue

        actual = 1 if df.iloc[i]["close"] > df.iloc[i]["open"] else -1
        if df.iloc[i]["close"] == df.iloc[i]["open"]:
            pnl_curve.append(capital - initial)
            continue

        if sig == actual:
            capital += bet_size
            wins += 1
            consec_loss = 0
        else:
            capital -= bet_size
            losses += 1
            consec_loss += 1

        if capital > peak:
            peak = capital
        dd = peak - capital
        if dd > max_dd:
            max_dd = dd

        pnl_curve.append(capital - initial)

        if consec_loss >= max_loss:
            cool_remain = cooldown
            consec_loss = 0

        if capital <= 0:
            break

    total = wins + losses
    wr = wins / total if total > 0 else 0
    ev = 2 * wr - 1
    return {
        "bets": total, "wins": wins, "losses": losses,
        "win_rate": wr, "ev": ev,
        "pnl": capital - initial, "max_dd": max_dd,
        "pnl_curve": pnl_curve,
    }


# ===================== 信号策略 =====================

def sig_vol_momentum_5(df):
    base = np.where(df["up_count_5"] > 2.5, 1, -1)
    return np.where(df["vol_ratio"] > 1.0, base, 0)

def sig_momentum_5(df):
    return np.where(df["up_count_5"] > 2.5, 1, -1)


# ===================== 复合信号 =====================

def sig_composite_v1(df):
    """动量 + 成交量 + RSI确认"""
    sig = np.zeros(len(df))
    for i in range(len(df)):
        row = df.iloc[i]
        if pd.isna(row["up_count_5"]) or pd.isna(row["rsi_14"]) or pd.isna(row["vol_ratio"]):
            continue
        mom = 1 if row["up_count_5"] > 2.5 else -1
        # RSI确认方向
        rsi_ok = (mom == 1 and row["rsi_14"] > 45) or (mom == -1 and row["rsi_14"] < 55)
        # 成交量过滤
        vol_ok = row["vol_ratio"] > 0.8
        if rsi_ok and vol_ok:
            sig[i] = mom
    return sig


def sig_composite_v2(df):
    """动量 + EMA趋势一致 + 成交量"""
    sig = np.zeros(len(df))
    for i in range(len(df)):
        row = df.iloc[i]
        if pd.isna(row["up_count_5"]) or pd.isna(row["ema_5"]) or pd.isna(row["vol_ratio"]):
            continue
        mom = 1 if row["up_count_5"] > 2.5 else -1
        ema_dir = 1 if row["ema_5"] > row["ema_20"] else -1
        # 动量和EMA方向一致
        if mom == ema_dir and row["vol_ratio"] > 0.8:
            sig[i] = mom
    return sig


def sig_composite_v3(df):
    """强趋势过滤：动量 + 连涨/连跌至少2根 + 成交量"""
    sig = np.zeros(len(df))
    for i in range(len(df)):
        row = df.iloc[i]
        if pd.isna(row["streak"]) or pd.isna(row["vol_ratio"]):
            continue
        # 至少连续2根同方向
        if abs(row["streak"]) >= 2 and row["vol_ratio"] > 1.0:
            sig[i] = 1 if row["streak"] > 0 else -1
    return sig


def sig_composite_v4(df):
    """大实体K线跟随：前一根K线实体占比大 + 成交量高 → 跟随方向"""
    sig = np.zeros(len(df))
    for i in range(len(df)):
        row = df.iloc[i]
        if pd.isna(row["prev_body_ratio"]) or pd.isna(row["prev_vol_ratio"]) or pd.isna(row["prev_direction"]):
            continue
        # 前一根大实体 + 高成交量
        if row["prev_body_ratio"] > 0.6 and row["prev_vol_ratio"] > 1.2 and row["prev_direction"] != 0:
            sig[i] = row["prev_direction"]
    return sig


def sig_composite_v5(df):
    """低波动突破：波动率低时 + 出现方向性突破 → 跟随"""
    sig = np.zeros(len(df))
    vol_median = df["volatility_10"].median()
    for i in range(len(df)):
        row = df.iloc[i]
        if pd.isna(row["volatility_10"]) or pd.isna(row["prev_direction"]) or pd.isna(row["prev_body_ratio"]):
            continue
        # 之前波动率低，但前一根出现大实体
        if row["volatility_10"] < vol_median and row["prev_body_ratio"] > 0.7 and row["prev_direction"] != 0:
            sig[i] = row["prev_direction"]
    return sig


# ===================== 分析 =====================

def session_label(hour):
    """划分交易时段 (UTC+8)"""
    if 8 <= hour < 16:
        return "亚盘(08-16)"
    elif 16 <= hour < 24:
        return "欧盘(16-24)"
    else:
        return "美盘(00-08)"


def analyze_by_session(df, signals, name):
    """按时段拆分回测"""
    print(f"\n{'='*80}")
    print(f"时段分析: {name}")
    print(f"{'='*80}")
    print(f"{'时段':<15} {'下注':>6} {'胜率':>8} {'期望值':>8} {'盈亏':>8} {'回撤':>8}")
    print("-" * 60)

    sessions = ["亚盘(08-16)", "欧盘(16-24)", "美盘(00-08)"]
    for sess in sessions:
        mask = df["hour"].apply(session_label) == sess
        idx = mask.values
        df_sess = df[idx].reset_index(drop=True)
        sig_sess = signals[idx]
        if len(df_sess) < 10:
            continue
        r = backtest(df_sess, sig_sess)
        print(f"{sess:<15} {r['bets']:>6} {r['win_rate']:>7.1%} "
              f"{r['ev']:>8.4f} {r['pnl']:>8.1f} {r['max_dd']:>8.1f}")


def analyze_by_weekday(df, signals, name):
    """按星期拆分"""
    print(f"\n{'='*80}")
    print(f"星期分析: {name}")
    print(f"{'='*80}")
    days = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]
    print(f"{'星期':<8} {'下注':>6} {'胜率':>8} {'期望值':>8} {'盈亏':>8}")
    print("-" * 50)
    for wd in range(7):
        idx = (df["weekday"] == wd).values
        df_wd = df[idx].reset_index(drop=True)
        sig_wd = signals[idx]
        if len(df_wd) < 10:
            continue
        r = backtest(df_wd, sig_wd)
        print(f"{days[wd]:<8} {r['bets']:>6} {r['win_rate']:>7.1%} "
              f"{r['ev']:>8.4f} {r['pnl']:>8.1f}")


def analyze_by_volatility(df, signals, name):
    """按波动率分组"""
    print(f"\n{'='*80}")
    print(f"波动率分组: {name}")
    print(f"{'='*80}")
    q = df["volatility_10"].quantile([0.25, 0.5, 0.75]).values
    labels = [
        ("低波动(Q1)", df["volatility_10"] <= q[0]),
        ("中低(Q2)", (df["volatility_10"] > q[0]) & (df["volatility_10"] <= q[1])),
        ("中高(Q3)", (df["volatility_10"] > q[1]) & (df["volatility_10"] <= q[2])),
        ("高波动(Q4)", df["volatility_10"] > q[2]),
    ]
    print(f"{'分组':<12} {'下注':>6} {'胜率':>8} {'期望值':>8} {'盈亏':>8}")
    print("-" * 50)
    for lbl, mask in labels:
        idx = mask.values
        df_g = df[idx].reset_index(drop=True)
        sig_g = signals[idx]
        if len(df_g) < 10:
            continue
        r = backtest(df_g, sig_g)
        print(f"{lbl:<12} {r['bets']:>6} {r['win_rate']:>7.1%} "
              f"{r['ev']:>8.4f} {r['pnl']:>8.1f}")


def analyze_hourly_winrate(df, signals, name):
    """逐小时胜率热力图"""
    print(f"\n{'='*80}")
    print(f"逐小时胜率: {name}")
    print(f"{'='*80}")
    print(f"{'小时':>4} {'下注':>6} {'胜率':>8} {'期望值':>8} {'盈亏':>8}")
    print("-" * 45)

    best_hours = []
    for h in range(24):
        idx = (df["hour"] == h).values
        df_h = df[idx].reset_index(drop=True)
        sig_h = signals[idx]
        if len(df_h) < 10:
            continue
        r = backtest(df_h, sig_h)
        marker = " ★" if r["win_rate"] > 0.58 else (" ✗" if r["win_rate"] < 0.48 else "")
        print(f"{h:>4} {r['bets']:>6} {r['win_rate']:>7.1%} "
              f"{r['ev']:>8.4f} {r['pnl']:>8.1f}{marker}")
        if r["win_rate"] > 0.58 and r["bets"] > 50:
            best_hours.append(h)

    return best_hours


def sig_time_filtered(df, base_signals, good_hours):
    """只在高胜率时段下注"""
    sig = base_signals.copy()
    for i in range(len(df)):
        if df.iloc[i]["hour"] not in good_hours:
            sig[i] = 0
    return sig


# ===================== 主程序 =====================

def main():
    df = fetch_5m_klines()
    df = prepare(df)
    warmup = 20
    df_v = df.iloc[warmup:].reset_index(drop=True)
    sl = slice(warmup, None)

    print(f"总K线数: {len(df)}, 有效: {len(df_v)}")
    print(f"时间: {df_v['time'].min()} ~ {df_v['time'].max()}")

    # ===== Part 1: 所有策略对比 =====
    strategies = {
        "动量_5": sig_momentum_5(df)[sl],
        "成交量动量_5": sig_vol_momentum_5(df)[sl],
        "复合V1_动量+RSI+量": sig_composite_v1(df)[sl],
        "复合V2_动量+EMA+量": sig_composite_v2(df)[sl],
        "复合V3_连续K线+量": sig_composite_v3(df)[sl],
        "复合V4_大实体跟随": sig_composite_v4(df)[sl],
        "复合V5_低波突破": sig_composite_v5(df)[sl],
    }

    print(f"\n{'='*90}")
    print(f"{'策略':<22} {'下注':>6} {'胜率':>8} {'期望值':>8} {'盈亏':>8} {'回撤':>6} {'盈亏/注':>8}")
    print("=" * 90)

    results = {}
    for name, sig in strategies.items():
        r = backtest(df_v, sig)
        results[name] = r
        pnl_per = r["pnl"] / r["bets"] if r["bets"] > 0 else 0
        print(f"{name:<22} {r['bets']:>6} {r['win_rate']:>7.1%} "
              f"{r['ev']:>8.4f} {r['pnl']:>8.1f} {r['max_dd']:>6.0f} {pnl_per:>8.4f}")

    # ===== Part 2: 时段分析 (top 3策略) =====
    top3 = sorted(results.items(), key=lambda x: x[1]["pnl"], reverse=True)[:3]

    for name, _ in top3:
        sig = strategies[name]
        analyze_by_session(df_v, sig, name)
        analyze_by_weekday(df_v, sig, name)
        analyze_by_volatility(df_v, sig, name)

    # ===== Part 3: 逐小时分析 + 时段过滤优化 =====
    best_name = top3[0][0]
    best_sig = strategies[best_name]
    print(f"\n\n{'#'*80}")
    print(f"# 最佳策略 [{best_name}] 逐小时分析")
    print(f"{'#'*80}")
    good_hours = analyze_hourly_winrate(df_v, best_sig, best_name)

    if good_hours:
        print(f"\n高胜率时段(>58%): {good_hours}")
        filtered_sig = sig_time_filtered(df_v, best_sig, good_hours)
        r = backtest(df_v, filtered_sig)
        print(f"\n只在高胜率时段下注:")
        print(f"  下注={r['bets']}, 胜率={r['win_rate']:.1%}, "
              f"盈亏={r['pnl']:.1f}, 回撤={r['max_dd']:.0f}")

    # ===== Part 4: 对所有top策略测试不同停手参数 =====
    print(f"\n\n{'#'*80}")
    print(f"# 停手参数优化 (Top 3策略)")
    print(f"{'#'*80}")

    for name, _ in top3:
        sig = strategies[name]
        print(f"\n--- {name} ---")
        print(f"{'连败':>6} {'冷却':>6} {'下注':>7} {'胜率':>8} {'盈亏':>9} {'回撤':>7} {'盈亏/注':>9}")
        print("-" * 65)
        best_combo = None
        best_pnl = -9999
        for ml in [1, 2, 3]:
            for cd in [0, 1, 2, 3, 5]:
                r = backtest(df_v, sig, max_loss=ml, cooldown=cd)
                pnl_per = r["pnl"] / r["bets"] if r["bets"] > 0 else 0
                marker = ""
                if r["pnl"] > best_pnl:
                    best_pnl = r["pnl"]
                    best_combo = (ml, cd, r)
                    marker = " ◄"
                print(f"{ml:>6} {cd:>6} {r['bets']:>7} {r['win_rate']:>7.1%} "
                      f"{r['pnl']:>9.1f} {r['max_dd']:>7.0f} {pnl_per:>9.4f}{marker}")
        ml, cd, r = best_combo
        print(f"  → 最优: 连败{ml}停, 冷却{cd}, 胜率{r['win_rate']:.1%}, 盈亏{r['pnl']:.0f}")

    # ===== Part 5: 滚动窗口稳定性检验 =====
    print(f"\n\n{'#'*80}")
    print(f"# 滚动窗口稳定性检验 (每周表现)")
    print(f"{'#'*80}")

    for name, _ in top3[:2]:
        sig = strategies[name]
        print(f"\n--- {name} ---")
        df_v["week"] = df_v["time"].dt.isocalendar().week.astype(int)
        weeks = sorted(df_v["week"].unique())
        print(f"{'周':>4} {'下注':>6} {'胜率':>8} {'盈亏':>8}")
        print("-" * 35)
        for w in weeks:
            idx = (df_v["week"] == w).values
            df_w = df_v[idx].reset_index(drop=True)
            sig_w = sig[idx]
            if len(df_w) < 10:
                continue
            r = backtest(df_w, sig_w)
            bar = "+" * max(0, int(r["pnl"] / 10)) + "-" * max(0, int(-r["pnl"] / 10))
            print(f"W{w:>3} {r['bets']:>6} {r['win_rate']:>7.1%} {r['pnl']:>8.1f}  {bar}")


if __name__ == "__main__":
    main()
