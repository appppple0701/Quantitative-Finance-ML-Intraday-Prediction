"""
features.py — 依照《特徵.txt》做出 Set 1 / Set 2 / Set 3 的特徵。

防偷看規則（跟 V5 一樣）：
    * 個股的價量、籌碼、技術指標：先用 T 日收盤算好（end-of-day），再整檔往後位移一天
      → 預測 T 日時只用到 T−1 收盤以前的資訊。
    * global 檔的日期是「台灣日期」，但各欄位的時間點不同（已用資料驗證）：
        - ^IXIC、^GSPC、^VIX：第 T 列 = 台灣 T 日開盤「前」剛收盤的那個美股交易日
          （例：2020-01-03 那列的 IXIC = 美股 1/2 收盤）。台股 T 日跳空跟它明顯相關，
          跟 T−1 列幾乎 0 → 美股可以用「T 列（含當天）」= lag 0。
        - ^TWII、^KS11、TX_OI：第 T 列 = T 日當天收盤 → 只能用「嚴格早於 T」的列。
      US_LAG0 = False 可改回全部都用嚴格早於 T（V5 的做法，美股會晚一天）。
      ⚠ 實盤時老師檔案的 T 列是 −1，美股 lag 0 要靠自己的爬蟲（例如 V5 daily_update）補上。
    * 日曆特徵：T 日開盤前就知道，不位移。

每個特徵的說明都在 META（名稱、set、組別、層級、說明），feature_examine 會用到。
層級 level：stock = 每檔不同；day = 同一天 50 檔都一樣（只能給大盤端或當作交互資訊）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-12
LONG_MIN_PERIODS = 120
US_LAG0 = True             # 美股 / VIX 用 T 列（見上面說明）
US_COLS = ("ixic", "gspc", "vix")     # 52 週高點：至少 120 天就開始算（否則 2020 年幾乎全是缺值）

META: list[dict] = []


def _m(name, set_, group, level, desc):
    META.append(dict(feature=name, set=set_, group=group, level=level, desc=desc))


# --------------------------------------------------------------------------------------
# 特徵定義（只登記名稱與說明；計算在下面）
# --------------------------------------------------------------------------------------
# Set 1：原始特徵
for c, d in [("open", "開盤（還原）"), ("high", "最高（還原）"), ("low", "最低（還原）"), ("close", "收盤（還原）"),
             ("volume", "成交股數"), ("trades", "成交筆數"), ("amount", "成交金額"),
             ("fhold", "外資持股比率"), ("f_net", "外資買賣超股數"), ("trust_net", "投信買賣超股數"),
             ("dself_net", "自營商(自行)買賣超股數"), ("dhedge_net", "自營商(避險)買賣超股數"),
             ("rsi", "RSI"), ("sma", "SMA"), ("macd", "MACD"), ("atr", "ATR"),
             ("bbu", "布林上軌"), ("bbm", "布林中軌"), ("bbl", "布林下軌")]:
    _m(f"s1_{c}", 1, "raw_stock", "stock", d + "（T−1）")
for c in ["ixic", "gspc", "vix"]:
    _m(f"s1_{c}", 1, "raw_global", "day", f"{c} 水準值（T 日開盤前最後一個美股收盤）")
for c in ["twii", "ks11", "tx_oi"]:
    _m(f"s1_{c}", 1, "raw_global", "day", f"{c} 水準值（T−1）")

# Set 2
_s2 = [
    ("s2_body", "A_kbar", "實體比 (C−O)/(H−L)"),
    ("s2_close_pos", "A_kbar", "收盤位置 (C−L)/(H−L)"),
    ("s2_upper_shadow", "A_kbar", "上影線比"),
    ("s2_lower_shadow", "A_kbar", "下影線比"),
    ("s2_intra_ret", "A_kbar", "盤中報酬 C/O−1"),
    ("s2_intra_ret_ma5", "A_kbar", "盤中報酬 5 日平均"),
    ("s2_gap", "A_kbar", "隔夜跳空 O/C_prev−1（T−1 那天的跳空）"),
    ("s2_limit_flag", "A_kbar", "前日漲停 +1 / 跌停 −1（|報酬| ≥ 9.5%，還原價近似）"),
    ("s2_ret_1", "B_mom", "1 日報酬"), ("s2_ret_5", "B_mom", "5 日報酬"), ("s2_ret_20", "B_mom", "20 日報酬"),
    ("s2_exret_1", "B_mom", "1 日超額報酬（減 ^TWII）"), ("s2_exret_5", "B_mom", "5 日超額報酬"),
    ("s2_exret_20", "B_mom", "20 日超額報酬"),
    ("s2_sma_bias", "B_mom", "C/SMA−1"),
    ("s2_pctb", "B_mom", "%B"),
    ("s2_dist_high20", "B_mom", "C/max(H,20)−1"),
    ("s2_mom_20_120", "B_mom", "中期動能 C_{t−20}/C_{t−120}−1"),
    ("s2_atr_rel", "C_vol", "ATR/C"),
    ("s2_parkinson", "C_vol", "ln(H/L)²"),
    ("s2_bb_width", "C_vol", "(上軌−下軌)/中軌"),
    ("s2_std_5", "C_vol", "5 日報酬標準差"), ("s2_std_20", "C_vol", "20 日報酬標準差"),
    ("s2_range_20", "C_vol", "20 日高低區間 /C"),
    ("s2_vol_ratio20", "D_liq", "成交股數 / 20 日均"),
    ("s2_trades_ratio20", "D_liq", "成交筆數 / 20 日均"),
    ("s2_close_vwap", "D_liq", "C/均價，除以自己 10 日中位數去掉還原因子（除權息後幾天會偏）"),
    ("s2_size_per_trade", "D_liq", "每筆成交量 / 20 日均"),
    ("s2_amihud20", "D_liq", "Amihud |報酬|/成交金額 ×1e9，20 日平均"),
    ("s2_f_net_vol", "E_chip", "外資買賣超 / 成交股數"),
    ("s2_trust_net_vol", "E_chip", "投信買賣超 / 成交股數"),
    ("s2_dself_net_vol", "E_chip", "自營商(自行)買賣超 / 成交股數"),
    ("s2_f_streak", "E_chip", "外資連買(+)/連賣(−)天數"),
    ("s2_trust_streak", "E_chip", "投信連買(+)/連賣(−)天數"),
    ("s2_fhold_d1", "E_chip", "外資持股比率 1 日差"),
    ("s2_fhold_d5", "E_chip", "外資持股比率 5 日差"),
    ("s2_inst_agree", "E_chip", "三大法人同買 +1 / 同賣 −1"),
    ("s2_macd_rel", "F_tech", "MACD/C"),
]
for n, g, d in _s2:
    _m(n, 2, g, "stock", d)
_s2_day = [
    ("s2_twii_ret_1", "G_global", "^TWII 1 日報酬"), ("s2_twii_ret_5", "G_global", "^TWII 5 日報酬"),
    ("s2_twii_ret_20", "G_global", "^TWII 20 日報酬"), ("s2_twii_std20", "G_global", "^TWII 20 日報酬標準差"),
    ("s2_ixic_ret_1", "G_global", "^IXIC 前一交易日報酬"), ("s2_gspc_ret_1", "G_global", "^GSPC 前一交易日報酬"),
    ("s2_ks11_ret_1", "G_global", "^KS11 前一日報酬"),
    ("s2_vix_chg1", "G_global", "VIX 1 日變化"), ("s2_vix_rel20", "G_global", "VIX / 20 日均"),
    ("s2_txoi_chg1", "G_global", "TX_OI 1 日變化率（分母取絕對值）"),
    ("s2_txoi_chg5", "G_global", "TX_OI 5 日變化率（分母取絕對值）"),
    ("s2_dow", "H_cal", "星期幾 (0=一)"),
    ("s2_month_last_bd", "H_cal", "月底最後一個工作日"),
    ("s2_quarter_last_bd", "H_cal", "季底最後一個工作日"),
]
for n, g, d in _s2_day:
    _m(n, 2, g, "day", d)

# Set 3
for n, d in [("s3_max20", "MAX 效應：20 日最大單日報酬 (Bali et al. 2011)"),
             ("s3_ivol20", "特質波動：20 日對 ^TWII 回歸的殘差標準差 (Ang et al. 2006)"),
             ("s3_high52w", "C / max(H,250) (George & Hwang 2004)"),
             ("s3_hvol_dummy", "量比 > 2 (Gervais et al. 2001)"),
             ("s3_hvol_top10", "量比為當天截面前 10%"),
             ("s3_tug20", "20 日累積隔夜 − 20 日累積盤中（log）(Lou et al. 2019)")]:
    _m(n, 3, "lit", "stock", d)

META_DF = pd.DataFrame(META)
FEATURES = META_DF["feature"].tolist()


# --------------------------------------------------------------------------------------
# 計算
# --------------------------------------------------------------------------------------
def _streak(x: pd.Series) -> pd.Series:
    s = np.sign(x).fillna(0)
    grp = (s != s.shift()).cumsum()
    return (s.groupby(grp).cumcount() + 1) * s


def _per_stock_eod(d: pd.DataFrame) -> pd.DataFrame:
    """一檔股票、依日期排序。回傳 T 日收盤後的數值（尚未位移）。"""
    o, h, l, c = d["open"], d["high"], d["low"], d["close"]
    v, n, a = d["volume"], d["trades"], d["amount"]
    rng = (h - l).where(h > l)                         # 一字線（H = L）時比值設缺值
    ret1 = c / c.shift(1) - 1
    tw = d["_twii"]                                  # 已往前補值的 ^TWII 同日收盤
    tw_ok = d["_twii_ok"]                            # 當天 global 檔真的有 ^TWII
    f = pd.DataFrame(index=d.index)

    # Set 1
    for col in ["open", "high", "low", "close", "volume", "trades", "amount", "fhold", "f_net", "trust_net",
                "dself_net", "dhedge_net", "rsi", "sma", "macd", "atr", "bbu", "bbm", "bbl"]:
        f[f"s1_{col}"] = d[col]

    # A K 線
    f["s2_body"] = (c - o) / rng
    f["s2_close_pos"] = (c - l) / rng
    f["s2_upper_shadow"] = (h - np.maximum(o, c)) / rng
    f["s2_lower_shadow"] = (np.minimum(o, c) - l) / rng
    intra = c / o - 1
    f["s2_intra_ret"] = intra
    f["s2_intra_ret_ma5"] = intra.rolling(5).mean()
    gap = o / c.shift(1) - 1
    f["s2_gap"] = gap
    f["s2_limit_flag"] = np.where(ret1 >= 0.095, 1.0, np.where(ret1 <= -0.095, -1.0, 0.0))
    f.loc[ret1.isna(), "s2_limit_flag"] = np.nan

    # B 動能
    twr = {k: tw / tw.shift(k) - 1 for k in (1, 5, 20)}
    twr[1] = twr[1].where(tw_ok & tw_ok.shift(1, fill_value=False))   # 1 日報酬：兩天都要有真值
    for k in (1, 5, 20):
        rk = c / c.shift(k) - 1
        f[f"s2_ret_{k}"] = rk
        f[f"s2_exret_{k}"] = rk - twr[k]
    f["s2_sma_bias"] = c / d["sma"] - 1
    f["s2_pctb"] = (c - d["bbl"]) / (d["bbu"] - d["bbl"]).where(d["bbu"] > d["bbl"])
    f["s2_dist_high20"] = c / h.rolling(20).max() - 1
    f["s2_mom_20_120"] = c.shift(20) / c.shift(120) - 1

    # C 波動
    f["s2_atr_rel"] = d["atr"] / c
    f["s2_parkinson"] = np.log(h / l) ** 2
    f["s2_bb_width"] = (d["bbu"] - d["bbl"]) / d["bbm"]
    f["s2_std_5"] = ret1.rolling(5).std()
    f["s2_std_20"] = ret1.rolling(20).std()
    f["s2_range_20"] = (h.rolling(20).max() - l.rolling(20).min()) / c

    # D 量能
    vr = v / v.rolling(20).mean()
    f["s2_vol_ratio20"] = vr
    f["s2_trades_ratio20"] = n / n.rolling(20).mean()
    # 註：均價 = 金額/股數 是「未還原」價，C 是還原價，比值裡夾著還原因子；
    #     除以自己過去 10 日中位數把因子消掉。除權息後約 5 天會偏掉「殖利率」那麼多
    #     （窗格越長偏越久；60 日窗會讓高殖利率股偏一整季，所以用短窗）。
    cv = c / (a / v.where(v > 0))
    f["s2_close_vwap"] = cv / cv.rolling(10, min_periods=5).median() - 1
    spt = v / n.where(n > 0)
    f["s2_size_per_trade"] = spt / spt.rolling(20).mean()
    f["s2_amihud20"] = (ret1.abs() / a.where(a > 0) * 1e9).rolling(20).mean()

    # E 籌碼
    vv = v.where(v > 0)
    f["s2_f_net_vol"] = d["f_net"] / vv
    f["s2_trust_net_vol"] = d["trust_net"] / vv
    f["s2_dself_net_vol"] = d["dself_net"] / vv
    f["s2_f_streak"] = _streak(d["f_net"])
    f["s2_trust_streak"] = _streak(d["trust_net"])
    f["s2_fhold_d1"] = d["fhold"].diff(1)
    f["s2_fhold_d5"] = d["fhold"].diff(5)
    sf, st, sd = np.sign(d["f_net"]), np.sign(d["trust_net"]), np.sign(d["dself_net"])
    f["s2_inst_agree"] = np.where((sf > 0) & (st > 0) & (sd > 0), 1.0,
                                  np.where((sf < 0) & (st < 0) & (sd < 0), -1.0, 0.0))

    # F
    f["s2_macd_rel"] = d["macd"] / c

    # Set 3
    f["s3_max20"] = ret1.rolling(20).max()
    x = twr[1]
    y = ret1.where(x.notna())
    mp = 12                                          # global 檔約 7% 的台股交易日沒有 ^TWII
    cov = (y * x).rolling(20, min_periods=mp).mean() - y.rolling(20, min_periods=mp).mean() * x.rolling(20, min_periods=mp).mean()
    var_x = x.rolling(20, min_periods=mp).var(ddof=0)
    beta = cov / var_x.where(var_x > EPS)
    resid = y - beta * x                             # 用期末 beta 近似整段的殘差
    f["s3_ivol20"] = resid.rolling(20, min_periods=mp).std()
    f["s3_high52w"] = c / h.rolling(250, min_periods=LONG_MIN_PERIODS).max()
    f["s3_hvol_dummy"] = (vr > 2).astype(float).where(vr.notna())
    f["_vr"] = vr                                      # 給截面前 10% 用
    f["s3_tug20"] = np.log1p(gap).rolling(20).sum() - np.log1p(intra).rolling(20).sum()
    return f


def build_global_day(g: pd.DataFrame) -> pd.DataFrame:
    """以 global 的日期為索引，回傳該日收盤後可知的日層級特徵（之後用「嚴格早於 T」接上）。"""
    g = g.sort_values("date").set_index("date")
    lv = g[["ixic", "gspc", "vix", "twii", "ks11", "tx_oi"]].ffill()      # 只往前補
    f = pd.DataFrame(index=g.index)
    for c in ["ixic", "gspc", "vix", "twii", "ks11", "tx_oi"]:
        f[f"s1_{c}"] = lv[c]
    tw = lv["twii"]
    twr = tw.pct_change(fill_method=None)
    f["s2_twii_ret_1"] = twr
    f["s2_twii_ret_5"] = tw.pct_change(5, fill_method=None)
    f["s2_twii_ret_20"] = tw.pct_change(20, fill_method=None)
    f["s2_twii_std20"] = twr.rolling(20).std()
    f["s2_ixic_ret_1"] = lv["ixic"].pct_change(fill_method=None)
    f["s2_gspc_ret_1"] = lv["gspc"].pct_change(fill_method=None)
    f["s2_ks11_ret_1"] = lv["ks11"].pct_change(fill_method=None)
    f["s2_vix_chg1"] = lv["vix"].diff()
    f["s2_vix_rel20"] = lv["vix"] / lv["vix"].rolling(20).mean()
    oi = lv["tx_oi"]
    f["s2_txoi_chg1"] = oi.diff(1) / oi.shift(1).abs()
    f["s2_txoi_chg5"] = oi.diff(5) / oi.shift(5).abs()
    return f.reset_index().rename(columns={"date": "gdate"})


def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    d = df["date"]
    nxt = d + pd.offsets.BDay(1)                     # 純日曆規則，不偷看資料的下一列
    df["s2_dow"] = d.dt.dayofweek.astype(float)
    df["s2_month_last_bd"] = (nxt.dt.month != d.dt.month).astype(float)
    df["s2_quarter_last_bd"] = ((nxt.dt.quarter != d.dt.quarter)).astype(float)
    return df


def build_features(mk: pd.DataFrame, gl: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """mk: load_market 的輸出；gl: load_global 的輸出。
    回傳 date, stock, r, y + 所有特徵（已位移，可直接用來預測 r）。"""
    mk = mk.sort_values(["stock", "date"]).reset_index(drop=True)
    # ^TWII 同日收盤，只用來算個股超額報酬 / IVOL（之後跟著個股一起位移）
    tw = gl[["date", "twii"]].dropna().rename(columns={"twii": "_twii"})
    mk = mk.merge(tw.assign(_twii_ok=True), on="date", how="left")
    mk["_twii_ok"] = mk["_twii_ok"].fillna(False).astype(bool)
    mk["_twii"] = mk.groupby("stock")["_twii"].ffill()

    parts = []
    for _, d in mk.groupby("stock", sort=False):
        eod = _per_stock_eod(d)
        parts.append(eod.shift(1))                   # <<< 關鍵：只用到 T−1 收盤
    feat = pd.concat(parts).sort_index()
    out = pd.concat([mk[["date", "stock", "r"] + (["y"] if "y" in mk else [])], feat], axis=1)

    # 截面：量比為當天前 10%（用已位移的量比）
    out["s3_hvol_top10"] = (out.groupby("date")["_vr"].rank(pct=True) >= 0.9).astype(float).where(out["_vr"].notna())
    out = out.drop(columns="_vr")

    # global：嚴格早於 T 的最後一列
    gday = build_global_day(gl).sort_values("gdate")
    left = out[["date"]].reset_index().sort_values("date")
    us = [c for c in gday.columns if c != "gdate" and any(c.startswith(f"s{k}_{u}") for k in (1, 2) for u in US_COLS)]
    tw_cols = [c for c in gday.columns if c != "gdate" and c not in us]
    for cols, exact in [(us, US_LAG0), (tw_cols, False)]:
        m = pd.merge_asof(left, gday[["gdate"] + cols], left_on="date", right_on="gdate", direction="backward",
                          allow_exact_matches=exact).set_index("index").sort_index()
        out = pd.concat([out, m[cols]], axis=1)
    out = add_calendar(out)

    out = out[["date", "stock", "r"] + (["y"] if "y" in out else []) + FEATURES]
    if verbose:
        print(f"[feat] {len(FEATURES)} 個特徵（Set1 {sum(META_DF.set == 1)}、Set2 {sum(META_DF.set == 2)}、"
              f"Set3 {sum(META_DF.set == 3)}），{len(out):,} 列")
    return out.reset_index(drop=True)


def leakage_selftest(mk: pd.DataFrame, gl: pd.DataFrame, n_dates: int = 3, seed: int = 0) -> list[str]:
    """截斷測試：把 T 日（含）以後的資料換成亂數，T 日的特徵必須完全不變。"""
    rng = np.random.default_rng(seed)
    full = build_features(mk, gl, verbose=False)
    dates = np.sort(mk["date"].unique())
    picks = rng.choice(dates[300:], size=n_dates, replace=False)
    bad = set()
    for T in picks:
        mk2, gl2 = mk.copy(), gl.copy()
        num = [c for c in mk2.columns if c not in ("date", "stock") and mk2[c].dtype.kind == "f"]
        # 注意：r = close/open−1 是 T 日的答案，本來就會變；它不是特徵，不檢查
        fut = mk2["date"] >= T
        mk2.loc[fut, num] = mk2.loc[fut, num] * rng.uniform(0.5, 1.5, size=(fut.sum(), len(num)))
        for cols, fut_mask in [([c for c in gl2.columns if c in US_COLS], (gl2["date"] > T) if US_LAG0 else (gl2["date"] >= T)),
                               ([c for c in gl2.columns if c not in US_COLS and c != "date"], gl2["date"] >= T)]:
            gl2.loc[fut_mask, cols] = gl2.loc[fut_mask, cols] * rng.uniform(0.5, 1.5, size=(fut_mask.sum(), len(cols)))
        part = build_features(mk2, gl2, verbose=False)
        a = full[full["date"] == T].set_index("stock")[FEATURES]
        b = part[part["date"] == T].set_index("stock")[FEATURES].reindex(a.index)
        diff = ~(np.isclose(a.values, b.values, rtol=1e-9, atol=1e-12, equal_nan=True))
        for j in np.where(diff.any(axis=0))[0]:
            bad.add(FEATURES[j])
    return sorted(bad)
