"""
全面策略探索 — 严格 train/test 分离
=====================================
训练: 2025-03-21 ~ 2025-11-21 (8个月)
测试: 2025-11-21 ~ 2026-03-21 (4个月)

探索维度:
1. 多时间尺度参考 (1h/4h/1d 方向 → 5m下注)
2. 主动买入比例 (taker buy ratio)
3. 跨品种信号 (BTC引导ETH / ETH引导BTC)
4. 时段过滤 (哪些小时有规律)
5. 波动率体制 (高/低波动分别用不同策略)
6. 组合信号 (多因子投票)
"""

import psycopg2
import pandas as pd
import numpy as np
from collections import defaultdict
import warnings
warnings.filterwarnings("ignore")

TRAIN_END = "2025-11-21"


# ===================== 数据 =====================

def get_conn():
    return psycopg2.connect(
        dbname="trading_bot", user="fitztalbot",
        password="fitz-1992", host="localhost",
    )

def fetch_5m(symbol):
    conn = get_conn()
    df = pd.read_sql(f"""
        SELECT time, open, high, low, close, volume,
               taker_buy_base_volume, taker_buy_quote_volume, num_trades
        FROM klines WHERE symbol='{symbol}' AND interval='5m'
        ORDER BY time ASC
    """, conn, parse_dates=["time"])
    conn.close()
    return df

def fetch_higher(symbol, interval):
    conn = get_conn()
    df = pd.read_sql(f"""
        SELECT time, open, high, low, close, volume,
               taker_buy_base_volume
        FROM klines WHERE symbol='{symbol}' AND interval='{interval}'
        AND time >= '2025-01-01'
        ORDER BY time ASC
    """, conn, parse_dates=["time"])
    conn.close()
    return df


# ===================== 指标 =====================

def ema(s, span):
    return s.ewm(span=span, adjust=False).mean()

def rsi(s, p=14):
    d = s.diff()
    g = d.where(d > 0, 0.0)
    l = (-d).where(d < 0, 0.0)
    ag = g.ewm(com=p-1, min_periods=p).mean()
    al = l.ewm(com=p-1, min_periods=p).mean()
    return 100 - (100 / (1 + ag / al))

def prepare_5m(df):
    df = df.copy()
    df["direction"] = np.sign(df["close"] - df["open"])
    df["change_pct"] = (df["close"] - df["open"]) / df["open"]
    df["vol_ma_10"] = df["volume"].rolling(10).mean()
    df["vol_ratio"] = df["volume"] / df["vol_ma_10"].replace(0, np.nan)

    # 主动买入比例
    df["taker_buy_ratio"] = df["taker_buy_base_volume"] / df["volume"].replace(0, np.nan)
    df["tbr_ma_10"] = df["taker_buy_ratio"].rolling(10).mean()
    df["tbr_delta"] = df["taker_buy_ratio"] - df["tbr_ma_10"]

    # 连续涨跌
    streak = np.zeros(len(df))
    for i in range(1, len(df)):
        if df.iloc[i]["direction"] == df.iloc[i-1]["direction"] and df.iloc[i]["direction"] != 0:
            streak[i] = streak[i-1] + df.iloc[i]["direction"]
        else:
            streak[i] = df.iloc[i]["direction"]
    df["streak"] = streak

    # 动量
    for n in [3, 5, 7, 12]:
        df[f"up_count_{n}"] = df["direction"].rolling(n).apply(lambda x: (x > 0).sum())

    df["ema_5"] = ema(df["close"], 5)
    df["ema_20"] = ema(df["close"], 20)
    df["ema_50"] = ema(df["close"], 50)
    df["rsi_14"] = rsi(df["close"], 14)

    # 波动率
    df["volatility"] = df["change_pct"].rolling(20).std()
    df["vol_q"] = df["volatility"].rolling(500, min_periods=100).rank(pct=True)

    df["hour"] = df["time"].dt.hour
    df["date"] = df["time"].dt.date
    return df


def merge_higher_tf(df_5m, df_higher, suffix):
    """将高级别时间尺度的方向/趋势信息合并到5m数据"""
    dh = df_higher.copy()
    dh[f"htf_dir_{suffix}"] = np.sign(dh["close"] - dh["open"])
    dh[f"htf_ema5_{suffix}"] = ema(dh["close"], 5)
    dh[f"htf_ema20_{suffix}"] = ema(dh["close"], 20)
    dh[f"htf_trend_{suffix}"] = np.sign(dh[f"htf_ema5_{suffix}"] - dh[f"htf_ema20_{suffix}"])
    dh[f"htf_rsi_{suffix}"] = rsi(dh["close"], 14)

    # 主动买入比例
    dh[f"htf_tbr_{suffix}"] = dh["taker_buy_base_volume"] / dh["volume"].replace(0, np.nan)

    cols = ["time", f"htf_dir_{suffix}", f"htf_trend_{suffix}",
            f"htf_rsi_{suffix}", f"htf_tbr_{suffix}"]
    dh = dh[cols]

    return pd.merge_asof(
        df_5m.sort_values("time"), dh.sort_values("time"),
        on="time", direction="backward"
    )


# ===================== 信号策略（大量探索） =====================

def make_signals(df):
    """生成所有信号，返回 dict[name] -> array"""
    n = len(df)
    sigs = {}

    # --- A. 纯5m基线 ---
    # A1: 复合V3 (之前的)
    s = np.zeros(n)
    for i in range(n):
        sk, vr = df.iloc[i]["streak"], df.iloc[i]["vol_ratio"]
        if pd.notna(sk) and pd.notna(vr) and abs(sk) >= 2 and vr > 1.0:
            s[i] = 1 if sk > 0 else -1
    sigs["A1_复合V3_原版"] = s

    # A2: 动量_5
    sigs["A2_动量5"] = np.where(df["up_count_5"] > 2.5, 1, -1)

    # A3: 反转_5 (逆势)
    sigs["A3_反转5"] = np.where(df["up_count_5"] > 2.5, -1, 1)

    # --- B. 主动买入比例 (Taker Buy Ratio) ---
    # B1: TBR > 0.5 买涨
    sigs["B1_TBR>0.5"] = np.where(df["taker_buy_ratio"] > 0.5, 1, -1)

    # B2: TBR偏差: 当前TBR > 均值 → 买涨
    sigs["B2_TBR偏差"] = np.where(df["tbr_delta"] > 0, 1, -1)

    # B3: TBR强势 (>0.55) + 量放大
    s = np.zeros(n)
    for i in range(n):
        tbr = df.iloc[i]["taker_buy_ratio"]
        vr = df.iloc[i]["vol_ratio"]
        if pd.notna(tbr) and pd.notna(vr):
            if tbr > 0.55 and vr > 1.0:
                s[i] = 1
            elif tbr < 0.45 and vr > 1.0:
                s[i] = -1
    sigs["B3_TBR强势+量"] = s

    # B4: TBR极端值反转 (>0.6 → 可能过热 → 买跌)
    s = np.zeros(n)
    for i in range(n):
        tbr = df.iloc[i]["taker_buy_ratio"]
        if pd.notna(tbr):
            if tbr > 0.6:
                s[i] = -1
            elif tbr < 0.4:
                s[i] = 1
    sigs["B4_TBR极端反转"] = s

    # --- C. 多时间尺度 ---
    for suffix in ["1h", "4h", "1d"]:
        col_trend = f"htf_trend_{suffix}"
        col_dir = f"htf_dir_{suffix}"
        col_rsi = f"htf_rsi_{suffix}"
        col_tbr = f"htf_tbr_{suffix}"

        if col_trend not in df.columns:
            continue

        # C1: 顺大势 — 高级别趋势方向直接做5m
        sigs[f"C1_顺势_{suffix}"] = np.where(
            df[col_trend].fillna(0) > 0, 1,
            np.where(df[col_trend].fillna(0) < 0, -1, 0)
        )

        # C2: 高级别趋势 + 5m动量一致
        s = np.zeros(n)
        for i in range(n):
            ht = df.iloc[i].get(col_trend, 0)
            uc = df.iloc[i]["up_count_5"]
            if pd.notna(ht) and pd.notna(uc):
                mom = 1 if uc > 2.5 else -1
                if ht == mom:  # 大小周期方向一致
                    s[i] = mom
        sigs[f"C2_大小一致_{suffix}"] = s

        # C3: 高级别趋势 + TBR确认
        s = np.zeros(n)
        for i in range(n):
            ht = df.iloc[i].get(col_trend, 0)
            tbr = df.iloc[i]["taker_buy_ratio"]
            if pd.notna(ht) and pd.notna(tbr):
                if ht > 0 and tbr > 0.52:
                    s[i] = 1
                elif ht < 0 and tbr < 0.48:
                    s[i] = -1
        sigs[f"C3_趋势+TBR_{suffix}"] = s

        # C4: 高级别RSI + 5m方向
        s = np.zeros(n)
        for i in range(n):
            hr = df.iloc[i].get(col_rsi, 50)
            uc = df.iloc[i]["up_count_5"]
            if pd.notna(hr) and pd.notna(uc):
                mom = 1 if uc > 2.5 else -1
                # RSI确认方向
                if mom == 1 and hr > 50:
                    s[i] = 1
                elif mom == -1 and hr < 50:
                    s[i] = -1
        sigs[f"C4_HTF_RSI确认_{suffix}"] = s

        # C5: 逆高级别趋势（反转思路）
        sigs[f"C5_逆势_{suffix}"] = np.where(
            df[col_trend].fillna(0) > 0, -1,
            np.where(df[col_trend].fillna(0) < 0, 1, 0)
        )

    # --- D. 波动率体制 ---
    # D1: 低波动时跟随动量, 高波动时不做
    s = np.zeros(n)
    for i in range(n):
        vq = df.iloc[i]["vol_q"]
        uc = df.iloc[i]["up_count_5"]
        if pd.notna(vq) and pd.notna(uc):
            if vq < 0.3:  # 低波动
                s[i] = 1 if uc > 2.5 else -1
    sigs["D1_低波动+动量"] = s

    # D2: 高波动时反转
    s = np.zeros(n)
    for i in range(n):
        vq = df.iloc[i]["vol_q"]
        uc = df.iloc[i]["up_count_5"]
        if pd.notna(vq) and pd.notna(uc):
            if vq > 0.7:  # 高波动
                s[i] = -1 if uc > 2.5 else 1
    sigs["D2_高波动+反转"] = s

    # --- E. EMA结构 ---
    # E1: EMA5 > EMA20 > EMA50 强多头
    s = np.zeros(n)
    for i in range(n):
        e5 = df.iloc[i]["ema_5"]
        e20 = df.iloc[i]["ema_20"]
        e50 = df.iloc[i]["ema_50"]
        if pd.notna(e5) and pd.notna(e20) and pd.notna(e50):
            if e5 > e20 > e50:
                s[i] = 1
            elif e5 < e20 < e50:
                s[i] = -1
    sigs["E1_EMA排列"] = s

    # --- F. 复合多因子投票 ---
    # F1: TBR + 高级别趋势 + 动量 (3票中至少2票一致)
    if "htf_trend_1h" in df.columns:
        s = np.zeros(n)
        for i in range(n):
            votes = 0
            tbr = df.iloc[i]["taker_buy_ratio"]
            ht = df.iloc[i].get("htf_trend_1h", 0)
            uc = df.iloc[i]["up_count_5"]
            if pd.isna(tbr) or pd.isna(ht) or pd.isna(uc):
                continue
            mom = 1 if uc > 2.5 else -1
            tbr_dir = 1 if tbr > 0.5 else -1
            ht_dir = 1 if ht > 0 else (-1 if ht < 0 else 0)
            votes = mom + tbr_dir + ht_dir
            if votes >= 2:
                s[i] = 1
            elif votes <= -2:
                s[i] = -1
        sigs["F1_3因子投票_1h"] = s

    if "htf_trend_4h" in df.columns:
        s = np.zeros(n)
        for i in range(n):
            votes = 0
            tbr = df.iloc[i]["taker_buy_ratio"]
            ht = df.iloc[i].get("htf_trend_4h", 0)
            uc = df.iloc[i]["up_count_5"]
            if pd.isna(tbr) or pd.isna(ht) or pd.isna(uc):
                continue
            mom = 1 if uc > 2.5 else -1
            tbr_dir = 1 if tbr > 0.5 else -1
            ht_dir = 1 if ht > 0 else (-1 if ht < 0 else 0)
            votes = mom + tbr_dir + ht_dir
            if votes >= 2:
                s[i] = 1
            elif votes <= -2:
                s[i] = -1
        sigs["F2_3因子投票_4h"] = s

    # F3: 5因子投票 (动量 + TBR + 1h趋势 + 4h趋势 + EMA排列)
    if "htf_trend_1h" in df.columns and "htf_trend_4h" in df.columns:
        s = np.zeros(n)
        for i in range(n):
            row = df.iloc[i]
            if pd.isna(row["up_count_5"]) or pd.isna(row["taker_buy_ratio"]):
                continue
            mom = 1 if row["up_count_5"] > 2.5 else -1
            tbr_dir = 1 if row["taker_buy_ratio"] > 0.5 else -1
            h1 = 1 if row.get("htf_trend_1h", 0) > 0 else (-1 if row.get("htf_trend_1h", 0) < 0 else 0)
            h4 = 1 if row.get("htf_trend_4h", 0) > 0 else (-1 if row.get("htf_trend_4h", 0) < 0 else 0)
            e5, e20, e50 = row["ema_5"], row["ema_20"], row["ema_50"]
            ema_dir = 0
            if pd.notna(e5) and pd.notna(e20) and pd.notna(e50):
                if e5 > e20 > e50: ema_dir = 1
                elif e5 < e20 < e50: ema_dir = -1
            votes = mom + tbr_dir + h1 + h4 + ema_dir
            if votes >= 3:
                s[i] = 1
            elif votes <= -3:
                s[i] = -1
        sigs["F3_5因子投票"] = s

    # --- G. 时段相关 ---
    # G1: 只在特定小时交易 (先粗筛: 亚盘早盘/美盘夜盘)
    for hours, label in [
        ([0,1,2,3,4,5,6,7], "G1_美盘夜(0-7)"),
        ([8,9,10,11,12,13,14,15], "G2_亚盘(8-15)"),
        ([16,17,18,19,20,21,22,23], "G3_欧盘(16-23)"),
    ]:
        s = np.zeros(n)
        for i in range(n):
            if df.iloc[i]["hour"] in hours:
                tbr = df.iloc[i]["taker_buy_ratio"]
                if pd.notna(tbr):
                    s[i] = 1 if tbr > 0.5 else -1
        sigs[label + "_TBR"] = s

    return sigs


# ===================== 回测 =====================

def backtest(df, signals, max_loss=1, cooldown=1):
    consec_loss = 0; cool = 0; wins = 0; losses = 0
    cumul = 0.0; peak = 0.0; max_dd = 0.0
    daily = defaultdict(lambda: {"w": 0, "l": 0, "bets": 0, "pnl": 0.0})

    for i in range(1, len(df)):
        sig = signals[i - 1]
        if cool > 0: cool -= 1; continue
        if sig == 0: continue
        actual = df.iloc[i]["direction"]
        if actual == 0: continue

        d = df.iloc[i]["date"]
        daily[d]["bets"] += 1
        if sig == actual:
            cumul += 1; wins += 1; consec_loss = 0
            daily[d]["w"] += 1; daily[d]["pnl"] += 1
        else:
            cumul -= 1; losses += 1; consec_loss += 1
            daily[d]["l"] += 1; daily[d]["pnl"] -= 1

        if cumul > peak: peak = cumul
        dd = peak - cumul
        if dd > max_dd: max_dd = dd
        if consec_loss >= max_loss:
            cool = cooldown; consec_loss = 0

    total = wins + losses
    dates = sorted(daily.keys())
    dpnl = [daily[dd]["pnl"] for dd in dates]
    dbets = [daily[dd]["bets"] for dd in dates]
    return {
        "bets": total, "wins": wins, "losses": losses,
        "wr": wins/total if total > 0 else 0,
        "pnl": cumul, "max_dd": max_dd,
        "days": len(dates),
        "avg_daily_bets": np.mean(dbets) if dbets else 0,
        "avg_daily_pnl": np.mean(dpnl) if dpnl else 0,
        "profit_day_pct": sum(1 for p in dpnl if p > 0) / len(dpnl) if dpnl else 0,
    }


# ===================== 主程序 =====================

def run_symbol(symbol):
    print(f"\n{'#'*80}")
    print(f"# {symbol}")
    print(f"{'#'*80}")

    # 加载数据
    df_5m = fetch_5m(symbol)
    df_1h = fetch_higher(symbol, "1h")
    df_4h = fetch_higher(symbol, "4h")
    df_1d = fetch_higher(symbol, "1d")

    print(f"5m: {len(df_5m)}, 1h: {len(df_1h)}, 4h: {len(df_4h)}, 1d: {len(df_1d)}")

    df = prepare_5m(df_5m)
    df = merge_higher_tf(df, df_1h, "1h")
    df = merge_higher_tf(df, df_4h, "4h")
    df = merge_higher_tf(df, df_1d, "1d")

    # 去掉预热期
    df = df.iloc[50:].reset_index(drop=True)

    # 严格 train/test 分割
    train_mask = df["time"] < TRAIN_END
    test_mask = df["time"] >= TRAIN_END
    df_train = df[train_mask].reset_index(drop=True)
    df_test = df[test_mask].reset_index(drop=True)

    print(f"训练: {df_train['date'].min()} ~ {df_train['date'].max()} ({len(df_train)} 条)")
    print(f"测试: {df_test['date'].min()} ~ {df_test['date'].max()} ({len(df_test)} 条)")

    # 生成信号
    sigs_train = make_signals(df_train)
    sigs_test = make_signals(df_test)

    # 回测
    results = []
    for name in sigs_train:
        r_tr = backtest(df_train, sigs_train[name])
        r_te = backtest(df_test, sigs_test[name])
        results.append({
            "name": name,
            "tr_bets": r_tr["bets"], "tr_wr": r_tr["wr"], "tr_pnl": r_tr["pnl"],
            "te_bets": r_te["bets"], "te_wr": r_te["wr"], "te_pnl": r_te["pnl"],
            "te_dd": r_te["max_dd"],
            "te_avg_daily": r_te["avg_daily_pnl"],
            "te_daily_bets": r_te["avg_daily_bets"],
            "te_profit_days": r_te["profit_day_pct"],
        })

    # 按测试集盈亏排序
    results.sort(key=lambda x: x["te_pnl"], reverse=True)

    print(f"\n{'策略':<24} │ {'训练胜率':>7} {'训练盈亏':>8} │ "
          f"{'测试胜率':>7} {'测试盈亏':>8} {'回撤':>6} │ "
          f"{'日均注':>6} {'日均$':>7} {'盈利日%':>7}")
    print("─" * 110)

    for r in results:
        # 标记测试集表现
        if r["te_wr"] > 0.52 and r["te_pnl"] > 0:
            mark = " ★"
        elif r["te_wr"] > 0.50 and r["te_pnl"] > 0:
            mark = " ✓"
        elif r["te_pnl"] > 0:
            mark = " +"
        else:
            mark = ""

        print(f"{r['name']:<24} │ {r['tr_wr']:>6.1%} {r['tr_pnl']:>+8.0f} │ "
              f"{r['te_wr']:>6.1%} {r['te_pnl']:>+8.0f} {r['te_dd']:>6.0f} │ "
              f"{r['te_daily_bets']:>6.1f} {r['te_avg_daily']:>+7.2f} "
              f"{r['te_profit_days']:>6.1%}{mark}")

    # 对测试集盈利的策略做月度分解
    profitable = [r for r in results if r["te_pnl"] > 0 and r["te_wr"] > 0.50]
    if profitable:
        print(f"\n\n{'='*80}")
        print(f"测试集盈利策略月度分解 ({symbol})")
        print(f"{'='*80}")

        df_test["month"] = df_test["time"].dt.to_period("M")
        months = sorted(df_test["month"].unique())

        for r in profitable[:5]:
            name = r["name"]
            sig = sigs_test[name]
            print(f"\n--- {name} ---")
            print(f"  {'月份':<10} {'下注':>6} {'胜率':>7} {'盈亏':>7} {'日均':>7}")
            print(f"  {'-'*45}")
            for m in months:
                mask = (df_test["month"] == m).values
                df_m = df_test[mask].reset_index(drop=True)
                sig_m = sig[mask]
                if len(df_m) < 20:
                    continue
                rm = backtest(df_m, sig_m)
                bar = "█" * max(0, int(rm["pnl"]/30)) if rm["pnl"] > 0 else "▒" * max(0, int(-rm["pnl"]/30))
                print(f"  {str(m):<10} {rm['bets']:>6} {rm['wr']:>6.1%} "
                      f"{rm['pnl']:>+7.0f} {rm['avg_daily_pnl']:>+7.2f}  {bar}")


def main():
    for sym in ["BTCUSDT", "ETHUSDT"]:
        run_symbol(sym)


if __name__ == "__main__":
    main()
