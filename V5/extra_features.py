"""
extra_features.py — 把 raw_long.csv 對齊到「台股 t 日 08:50」並產生新特徵

核心想法：用「資訊可用時間」對齊，而不是用日期對齊
----------------------------------------------------
每一筆原始資料 (source, field, date) 都有一個 avail_ts（台灣時間，什麼時候「確定」知道這個數字）。
台股 t 日的決策時間是 t 08:50，一個特徵只能用 avail_ts <= t 08:50 的原始資料。

  資料                          avail_ts（台灣時間，偏保守）
  ----------------------------  ---------------------------------------------
  日經 / KOSPI 當日 Open         當日 08:05（兩邊都是台灣 08:00 開盤）
  日經 / KOSPI 當日 Close        當日 14:35  → 對 t 日永遠不能用
  美股 d 日 Close（SOX、TSM…）  d+1 日 06:30（美東 16:00 = 台灣 04:00/05:00）
  TWD=X d 日 Close              d+1 日 08:05（Yahoo 外匯日線以 UTC 切日）
  2330.TW d 日 Close            d 日 14:35
  TX 一般盤 D 日收盤 / 量        D 日 13:50
  TX 夜盤（D 15:00 → D+1 05:00） D+1 日 07:00

三種對齊方式
  same_day : 只用「當天 t」的值（日韓開盤跳空）。當天休市 → NaN，不會拿昨天的來補。
  night    : 只用「t 的前一個台股交易日 D」開始的夜盤。
  asof     : 取 avail_ts <= 08:50 最新的一筆，但太舊（超過 max_age）就設 NaN。

防洩漏：build_extra_table 最後會檢查每個用到的值 avail_ts <= 決策時間，不符合直接報錯；
另外 audit_future_perturbation() 會把「決策時間之後才知道的原始資料」全部打亂，
確認 t 日的特徵一個數字都不變（擾動測試）。

用法
----
    python extra_features.py --raw data/extra/raw_long.csv --features features.pkl \
        --out features_extra.pkl --audit --table

    或在 features.py 的 build_dataset() 最後加：
        from extra_features import attach_extra
        df = attach_extra(df, "data/extra/raw_long.csv")
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

DECISION = pd.Timedelta(hours=8, minutes=50)
US_SOURCES = ["^SOX", "^IXIC", "TSM", "^TNX", "DX-Y.NYB"]
EPS = 1e-12


# ----------------------------------------------------------------------------
# 0. 資訊可用時間規則（唯一的真相來源）
# ----------------------------------------------------------------------------
def avail_offset(source: str, field: str) -> pd.Timedelta:
    kind = field.split("@")[0]
    if source in ("^N225", "^KS11"):
        return pd.Timedelta(hours=8, minutes=5) if kind == "Open" else pd.Timedelta(hours=14, minutes=35)
    if source in US_SOURCES:
        return pd.Timedelta(days=1, hours=6, minutes=30)
    if source == "TWD=X":
        return pd.Timedelta(days=1, hours=8, minutes=5)
    if source == "2330.TW":
        return pd.Timedelta(hours=14, minutes=35)
    if source == "TX":
        if kind.startswith("night_"):
            return pd.Timedelta(days=1, hours=7)
        if kind.startswith("day_"):
            return pd.Timedelta(hours=13, minutes=50)
    raise KeyError(f"沒有定義可用時間：{source} / {field}")


def load_raw(path_or_df) -> pd.DataFrame:
    raw = (pd.read_csv(path_or_df, encoding="utf-8-sig", parse_dates=["date"])
           if isinstance(path_or_df, str) else path_or_df.copy())
    raw["date"] = pd.to_datetime(raw["date"]).dt.normalize()
    keys = raw[["source", "field"]].drop_duplicates()
    off = {(s, f): avail_offset(s, f) for s, f in keys.itertuples(index=False)}
    raw["avail_ts"] = raw["date"] + pd.to_timedelta(
        [off[(s, f)] for s, f in zip(raw["source"], raw["field"])])
    return raw


# ----------------------------------------------------------------------------
# 1. 單一來源的特徵（每個特徵：date, avail_ts, value）
# ----------------------------------------------------------------------------
def _series(raw: pd.DataFrame, source: str, field: str) -> pd.DataFrame:
    s = raw[(raw["source"] == source) & (raw["field"] == field)][["date", "value", "avail_ts"]]
    s = s.dropna(subset=["value"]).drop_duplicates("date", keep="last")
    return s.sort_values("date").set_index("date")


def _feat(index, values, avail, mode: str, max_age_days: float | None = None) -> dict:
    df = pd.DataFrame({"date": index, "value": np.asarray(values, float),
                       "avail_ts": pd.to_datetime(avail)}).dropna(subset=["value"])
    df = df[np.isfinite(df["value"])]
    return {"data": df.reset_index(drop=True), "mode": mode, "max_age_days": max_age_days}


def asia_gap(raw: pd.DataFrame, source: str) -> dict:
    """當日開盤跳空 = Open_d / 前一交易日 Close − 1（只用到當日 Open）。"""
    o, c = _series(raw, source, "Open"), _series(raw, source, "Close")
    if o.empty or c.empty:
        return _feat([], [], [], "same_day")
    left = o.reset_index()[["date", "value", "avail_ts"]].rename(columns={"value": "open"})
    right = c.reset_index()[["date", "value", "avail_ts"]].rename(
        columns={"value": "prev_close", "date": "c_date", "avail_ts": "c_avail"})
    m = pd.merge_asof(left.sort_values("date"), right.sort_values("c_date"),
                      left_on="date", right_on="c_date", direction="backward",
                      allow_exact_matches=False)          # 嚴格 < d：只用前一日收盤
    gap = m["open"] / m["prev_close"] - 1
    avail = m[["avail_ts", "c_avail"]].max(axis=1)
    return _feat(m["date"], gap, avail, "same_day")


def us_returns(raw: pd.DataFrame) -> dict[str, dict]:
    out = {}
    closes = {s: _series(raw, s, "Close") for s in US_SOURCES + ["TWD=X"]}
    for src, name, how in [("^SOX", "K_pre__sox", "ret"), ("TSM", "K_pre__tsm", "ret"),
                           ("^TNX", "L_macro__tnx", "diff"), ("DX-Y.NYB", "L_macro__dxy", "ret"),
                           ("TWD=X", "L_macro__twd", "ret")]:
        s = closes[src]
        if s.empty:
            continue
        v, a = s["value"], s["avail_ts"]
        if how == "ret":
            r1, r5 = v.pct_change(fill_method=None), v / v.shift(5) - 1
            suffix = ("ret_1", "ret_5")
        else:
            r1, r5 = v.diff(), v - v.shift(5)
            suffix = ("chg_1", "chg_5")
        out[f"{name}_{suffix[0]}"] = _feat(s.index, r1, a, "asof", 5)
        if src != "TSM":
            out[f"{name}_{suffix[1]}"] = _feat(s.index, r5, a, "asof", 5)

    sox, ixic = closes["^SOX"], closes["^IXIC"]
    if not sox.empty and not ixic.empty:
        j = sox[["value", "avail_ts"]].join(ixic[["value"]], rsuffix="_ixic", how="inner")
        rel = j["value"].pct_change(fill_method=None) - j["value_ixic"].pct_change(fill_method=None)
        out["K_pre__sox_rel_ixic_1"] = _feat(j.index, rel, j["avail_ts"], "asof", 5)

    # ADR 溢價用的「水準」，第 3 階段才組合（底線開頭 = 內部欄位，最後會刪掉）
    for src, name, age in [("TSM", "_lvl_tsm", 5), ("TWD=X", "_lvl_twd", 5), ("2330.TW", "_lvl_2330", 7)]:
        s = _series(raw, src, "Close")
        if not s.empty:
            out[name] = _feat(s.index, s["value"], s["avail_ts"], "asof", age)
    return out


def tx_night(raw: pd.DataFrame) -> dict[str, dict]:
    """夜盤報酬 = 夜盤收盤 / 同一合約 D 日一般盤收盤 − 1（同合約 → 不受換月價差影響）。"""
    tx = raw[raw["source"] == "TX"]
    if tx.empty:
        return {}
    parts = tx["field"].str.split("@", expand=True)
    w = (tx.assign(kind=parts[0], expiry=parts[1])
           .pivot_table(index=["date", "expiry"], columns="kind", values="value", aggfunc="last")
           .reset_index())
    for col in ["day_close", "day_volume", "night_close", "night_high", "night_low"]:
        if col not in w:
            w[col] = np.nan
    w = w.dropna(subset=["day_close", "night_close"])
    # 每個 D 選「當日一般盤成交量最大、且有夜盤」的月合約（結算日自動換到次月）
    w = w.sort_values(["date", "day_volume"], ascending=[True, False]).drop_duplicates("date")
    av = w["date"] + avail_offset("TX", "night_close")
    ret = w["night_close"] / w["day_close"] - 1
    rng = (w["night_high"] - w["night_low"]) / w["day_close"]
    return {
        "K_pre__tx_night_ret": _feat(w["date"], ret, av, "night"),
        "K_pre__tx_night_absret": _feat(w["date"], ret.abs(), av, "night"),
        "K_pre__tx_night_range": _feat(w["date"], rng, av, "night"),
    }


def build_source_features(raw: pd.DataFrame) -> dict[str, dict]:
    feats = {
        "K_pre__n225_gap": asia_gap(raw, "^N225"),
        "K_pre__ks11_gap": asia_gap(raw, "^KS11"),
    }
    feats.update(tx_night(raw))
    feats.update(us_returns(raw))
    return feats


# ----------------------------------------------------------------------------
# 2. 對齊到台股交易日 t（決策時間 t 08:50）
# ----------------------------------------------------------------------------
def _align(f: dict, td: pd.DatetimeIndex, cutoff: pd.Series) -> tuple[pd.Series, pd.Series]:
    d, mode = f["data"], f["mode"]
    if d.empty:
        return pd.Series(np.nan, index=td), pd.Series(pd.NaT, index=td)
    if mode == "same_day":
        s = d.drop_duplicates("date", keep="last").set_index("date")
        return s["value"].reindex(td), s["avail_ts"].reindex(td)
    if mode == "night":
        pos = td.searchsorted(d["date"].values, side="right")      # D 之後第一個台股交易日
        ok = pos < len(td)
        s = pd.DataFrame({"t": td[pos[ok]], "value": d["value"].values[ok],
                          "avail_ts": d["avail_ts"].values[ok], "D": d["date"].values[ok]})
        prev = pd.Series(td[:-1], index=td[1:])                    # t 的前一個交易日
        s = s[s["D"].values == prev.reindex(s["t"]).values]        # 只接受 D = prev(t)
        s = s.drop_duplicates("t", keep="last").set_index("t")
        return s["value"].reindex(td), s["avail_ts"].reindex(td)
    if mode == "asof":
        left = pd.DataFrame({"t": td, "cutoff": cutoff.values})
        right = d[["avail_ts", "value"]].sort_values("avail_ts")
        m = pd.merge_asof(left, right, left_on="cutoff", right_on="avail_ts",
                          direction="backward").set_index("t")
        stale = (m["cutoff"] - m["avail_ts"]) > pd.Timedelta(days=f["max_age_days"])
        return m["value"].mask(stale), m["avail_ts"].mask(stale)
    raise ValueError(mode)


def calendar_features(td: pd.DatetimeIndex) -> pd.DataFrame:
    """事先就知道的日曆事件（結算日、月底）。只用星期幾與已公布的休市日，不看未來行情。"""
    out = pd.DataFrame(index=td)

    def third_wed(p: pd.Period) -> pd.Timestamp:
        first = p.start_time
        return first + pd.Timedelta(days=(2 - first.weekday()) % 7 + 14)

    settle = set()
    for p in td.to_period("M").unique():
        tw = third_wed(p)
        i = td.searchsorted(tw)                         # 第三個週三，休市則順延到下一個交易日
        if i < len(td) and (td[i] - tw).days <= 7:
            settle.add(td[i])
    out["M_cal__is_settle_day"] = [float(t in settle) for t in td]

    def next_third_wed(t: pd.Timestamp) -> pd.Timestamp:
        p = t.to_period("M")
        tw = third_wed(p)
        return tw if tw >= t else third_wed(p + 1)

    out["M_cal__bdays_to_settle"] = [
        float(np.busday_count(t.date(), next_third_wed(t).date())) for t in td]
    nxt, prv = td + pd.offsets.BDay(1), td - pd.offsets.BDay(1)
    out["M_cal__is_month_last_bd"] = (nxt.month != td.month).astype(float)
    out["M_cal__is_month_first_bd"] = (prv.month != td.month).astype(float)
    out["M_cal__is_quarter_last_bd"] = ((nxt.month != td.month) & (td.month % 3 == 0)).astype(float)
    return out


def build_extra_table(raw, trading_dates) -> pd.DataFrame:
    """回傳 index = 台股交易日 t 的特徵表（每個值都保證 avail_ts <= t 08:50）。"""
    raw = load_raw(raw) if "avail_ts" not in getattr(raw, "columns", []) else raw
    td = pd.DatetimeIndex(sorted(pd.to_datetime(pd.Series(trading_dates)).dt.normalize().unique()))
    cutoff = pd.Series(td + DECISION, index=td)

    out = pd.DataFrame(index=td)
    for name, f in build_source_features(raw).items():
        val, av = _align(f, td, cutoff)
        bad = av.notna() & (av > cutoff)
        if bad.any():
            raise AssertionError(f"[洩漏] {name} 在 {bad.sum()} 天用到決策時間之後的資料，例如 "
                                 f"{bad[bad].index[0].date()}")
        out[name] = val.values

    # 第 3 階段：跨來源組合（只用已對齊、<= t 的值；rolling 只往回看）
    if {"_lvl_tsm", "_lvl_twd", "_lvl_2330"} <= set(out.columns):
        prem = out["_lvl_tsm"] * out["_lvl_twd"] / 5.0 / out["_lvl_2330"] - 1
        out["K_pre__adr_prem"] = prem
        out["K_pre__adr_prem_chg_1"] = prem.diff()
        mu, sd = prem.rolling(20, min_periods=15).mean(), prem.rolling(20, min_periods=15).std()
        out["K_pre__adr_prem_z20"] = (prem - mu) / sd.where(sd > EPS)
    gaps = [c for c in ["K_pre__n225_gap", "K_pre__ks11_gap"] if c in out]
    if gaps:
        out["K_pre__asia_gap_mean"] = out[gaps].mean(axis=1)

    out = out.drop(columns=[c for c in out.columns if c.startswith("_lvl_")])
    out = out.join(calendar_features(td))
    out = out.replace([np.inf, -np.inf], np.nan)
    order = [c for c in FEATURE_ORDER if c in out.columns]
    return out[order + [c for c in out.columns if c not in order]].astype("float32")


def attach_extra(df: pd.DataFrame, raw) -> pd.DataFrame:
    """接到 features.py 的長表（stock, date, ...）上，以 date 合併。"""
    ext = build_extra_table(raw, df["date"].unique())
    ext.index.name = "date"
    dup = [c for c in ext.columns if c in df.columns]
    df = df.drop(columns=dup).merge(ext.reset_index(), on="date", how="left")
    return df.sort_values(["stock", "date"]).reset_index(drop=True)


# ----------------------------------------------------------------------------
# 3. 防洩漏擾動測試
# ----------------------------------------------------------------------------
def audit_future_perturbation(raw, trading_dates, n_dates: int = 30, seed: int = 0,
                              verbose: bool = True) -> bool:
    """對隨機挑的 t：把 avail_ts > t 08:50 的原始資料全部亂改，t 日的特徵必須完全不變；
    再把 <= 決策時間的資料亂改，t 日的特徵必須「有」變（確認測試不是空轉）。"""
    raw = load_raw(raw) if "avail_ts" not in raw.columns else raw
    td = pd.DatetimeIndex(sorted(pd.to_datetime(pd.Series(trading_dates)).unique()))
    base = build_extra_table(raw, td)
    rng = np.random.default_rng(seed)
    cand = td[70:] if len(td) > 100 else td
    picks = rng.choice(cand, size=min(n_dates, len(cand)), replace=False)
    ok, sensitive = True, 0
    for t in pd.DatetimeIndex(picks):
        cut = t + DECISION
        for future in (True, False):
            r2 = raw.copy()
            mask = (r2["avail_ts"] > cut) if future else (r2["avail_ts"] <= cut)
            u = rng.uniform(0.7, 1.3, mask.sum())
            r2.loc[mask, "value"] = r2.loc[mask, "value"].values * u + (u - 1)
            new = build_extra_table(r2, td)
            a, b = base.loc[t].values.astype(float), new.loc[t].values.astype(float)
            same = np.isclose(a, b, rtol=1e-6, atol=1e-9, equal_nan=True)
            if future and not same.all():
                ok = False
                if verbose:
                    print(f"  ✗ {t.date()} 被未來資料影響：{list(base.columns[~same])}")
            if not future and not same.all():
                sensitive += 1
    if verbose:
        print(f"[擾動測試] {len(picks)} 個日期，未來資料影響：{'無 ✓' if ok else '有 ✗'}；"
              f"過去資料有影響的日期數：{sensitive}/{len(picks)}（應接近全部）")
    return ok and sensitive > 0


# ----------------------------------------------------------------------------
# 4. 樣本時間衰減權重（給半衰期實驗用）
# ----------------------------------------------------------------------------
def time_decay_weights(dates, train_end, half_life_days: float | None) -> np.ndarray:
    """w = 0.5 ** (距離訓練末端的天數 / 半衰期)。half_life_days=None → 等權重。
    CV 時 train_end 要用「該段訓練資料的最後一天」，不是整份資料的最後一天。"""
    dates = pd.to_datetime(pd.Series(dates))
    if half_life_days is None:
        return np.ones(len(dates))
    age = (pd.Timestamp(train_end) - dates).dt.days.clip(lower=0).values
    return np.power(0.5, age / half_life_days)


# ----------------------------------------------------------------------------
# 5. 特徵表
# ----------------------------------------------------------------------------
FEATURE_SPEC = [
    # (名稱, 來源, 計算方式, 可用時間, 對齊, 建議用於)
    ("K_pre__tx_night_ret", "期交所 TX", "夜盤收盤 ÷ 同合約前一交易日一般盤收盤 − 1", "t 05:00（規則 07:00）", "night", "大盤"),
    ("K_pre__tx_night_absret", "期交所 TX", "tx_night_ret 的絕對值（跳空幅度）", "同上", "night", "大盤"),
    ("K_pre__tx_night_range", "期交所 TX", "(夜盤最高 − 夜盤最低) ÷ 一般盤收盤", "同上", "night", "大盤"),
    ("K_pre__n225_gap", "Yahoo ^N225", "當日開盤 ÷ 前一日收盤 − 1（只用 Open）", "t 08:00（規則 08:05）", "same_day", "大盤"),
    ("K_pre__ks11_gap", "Yahoo ^KS11", "當日開盤 ÷ 前一日收盤 − 1（只用 Open）", "t 08:00（規則 08:05）", "same_day", "大盤"),
    ("K_pre__asia_gap_mean", "上兩者", "日韓跳空平均（有一邊休市就用另一邊）", "t 08:05", "same_day", "大盤"),
    ("K_pre__sox_ret_1", "Yahoo ^SOX", "費半前一美股交易日報酬", "t 04:00~05:00（規則 06:30）", "asof ≤5天", "大盤＋選股"),
    ("K_pre__sox_ret_5", "Yahoo ^SOX", "費半 5 日報酬", "同上", "asof ≤5天", "大盤"),
    ("K_pre__sox_rel_ixic_1", "^SOX、^IXIC", "費半報酬 − 那斯達克報酬（半導體相對強弱）", "同上", "asof ≤5天", "選股（產業輪動）"),
    ("K_pre__tsm_ret_1", "Yahoo TSM", "台積電 ADR 前一美股交易日報酬", "同上", "asof ≤5天", "大盤＋選股"),
    ("K_pre__adr_prem", "TSM、TWD=X、2330.TW", "TSM × 匯率 ÷ 5 ÷ 2330 收盤 − 1", "t 08:05", "asof", "大盤＋選股"),
    ("K_pre__adr_prem_chg_1", "同上", "ADR 溢價較前一交易日的變化", "t 08:05", "asof", "大盤＋選股"),
    ("K_pre__adr_prem_z20", "同上", "ADR 溢價的 20 日 z 分數", "t 08:05", "asof", "大盤"),
    ("L_macro__twd_ret_1", "Yahoo TWD=X", "美元兌台幣 1 日變化（正 = 台幣貶）", "t 08:00（規則 08:05）", "asof ≤5天", "大盤"),
    ("L_macro__twd_ret_5", "Yahoo TWD=X", "5 日變化", "同上", "asof ≤5天", "大盤"),
    ("L_macro__tnx_chg_1", "Yahoo ^TNX", "美債 10 年殖利率 1 日變動（百分點）", "t 06:30", "asof ≤5天", "大盤"),
    ("L_macro__tnx_chg_5", "Yahoo ^TNX", "5 日變動", "同上", "asof ≤5天", "大盤"),
    ("L_macro__dxy_ret_1", "Yahoo DX-Y.NYB", "美元指數 1 日報酬", "同上", "asof ≤5天", "大盤"),
    ("L_macro__dxy_ret_5", "Yahoo DX-Y.NYB", "5 日報酬", "同上", "asof ≤5天", "大盤"),
    ("M_cal__is_settle_day", "日曆", "台指期月結算日（第三個週三，休市順延）", "事先已知", "當日", "大盤"),
    ("M_cal__bdays_to_settle", "日曆", "距下一個結算日的營業日數", "事先已知", "當日", "大盤"),
    ("M_cal__is_month_last_bd", "日曆", "是否為當月最後一個營業日（作帳）", "事先已知", "當日", "大盤"),
    ("M_cal__is_month_first_bd", "日曆", "是否為當月第一個營業日", "事先已知", "當日", "大盤"),
    ("M_cal__is_quarter_last_bd", "日曆", "是否為季底最後一個營業日（季底作帳）", "事先已知", "當日", "大盤"),
]
FEATURE_ORDER = [s[0] for s in FEATURE_SPEC]


def write_feature_table(path_md: str, coverage: pd.DataFrame | None = None) -> None:
    head = "| # | 特徵 | 群組 | 來源 | 計算方式 | 資訊可用時間（台灣） | 對齊方式 | 建議用於 |"
    if coverage is not None:
        head += " 覆蓋率 |"
    lines = [head, "|" + "---|" * (head.count("|") - 1)]
    for i, (n, src, how, when, mode, use) in enumerate(FEATURE_SPEC, 1):
        row = f"| {i} | `{n}` | {n.split('__')[0]} | {src} | {how} | {when} | {mode} | {use} |"
        if coverage is not None:
            row += f" {coverage.get(n, float('nan')):.1%} |"
        lines.append(row)
    with open(path_md, "w", encoding="utf-8") as f:
        f.write("# 新增特徵表（K_pre / L_macro / M_cal）\n\n")
        f.write("全部都是「日層級」特徵（同一天 50 檔股票的值相同），決策時間 = 台股 t 日 08:50。\n\n")
        f.write("\n".join(lines) + "\n")


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/extra/raw_long.csv")
    ap.add_argument("--features", default=None, help="features.py 輸出的 pkl；不給就只產生日表")
    ap.add_argument("--out", default="features_extra.pkl")
    ap.add_argument("--audit", action="store_true", help="跑擾動測試")
    ap.add_argument("--table", action="store_true", help="輸出 extra_features_table.md")
    args = ap.parse_args()

    raw = load_raw(args.raw)
    if args.features:
        df = pd.read_pickle(args.features)
        dates = df["date"].unique()
    else:
        df, dates = None, raw.loc[raw["source"] == "2330.TW", "date"].unique()

    ext = build_extra_table(raw, dates)
    cov = ext.notna().mean()
    print(f"[完成] {len(ext)} 個交易日，新增 {ext.shape[1]} 個特徵")
    for c in ext.columns:
        print(f"   {c:<28} 覆蓋率 {cov[c]:.1%}")

    if args.audit:
        audit_future_perturbation(raw, dates)
    if args.table:
        write_feature_table("extra_features_table.md", cov)
        print("[輸出] extra_features_table.md")
    if df is not None:
        df = attach_extra(df, raw)
        df.to_pickle(args.out)
        groups = {}
        for c in df.columns:
            if "__" in c:
                groups.setdefault(c.split("__")[0], []).append(c)
        with open(os.path.splitext(args.out)[0] + "_groups.json", "w", encoding="utf-8") as f:
            json.dump(groups, f, ensure_ascii=False, indent=2)
        print(f"[輸出] {args.out}")
    else:
        ext.to_csv("extra_daily.csv", encoding="utf-8-sig")
        print("[輸出] extra_daily.csv")


if __name__ == "__main__":
    main()
