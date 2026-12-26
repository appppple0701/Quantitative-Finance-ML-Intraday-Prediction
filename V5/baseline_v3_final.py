# baseline_v3_final：V3 單獨版本（只保留最後採用的設定，拿掉所有實驗用的對照組）
#
# 架構
#   個股日內報酬 = 大盤部分 m_all（100 檔當天平均）+ 相對部分 e
#   大盤模型：Logistic Regression，一天一列，預測 m_all > 0，10 個特徵
#   選股模型：LightGBM，預測 e > 0（贏過當天平均），以 |e| 加權，21 個特徵，5 個 seed 平均
#   合併：score = 0.25·(2p_m−1)·scale_m + (2p_s−1)·scale_e，score > 0 → 預測 1
#
# 所有特徵只用 t−1（含）以前的資訊：個股特徵整組 shift(1)；全球資料只取日期嚴格早於 t 的最新一列
#
# 用法：python baseline_v3_final.py
#   → 印出 6 段 walk-forward CV，並輸出 Phase 1 用的 submission_v3_final.csv
# predict_daily_v3.py（Phase 2 每日預測）會 import 這個檔案，兩者用的是同一套模型

import glob
import os

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

# ───────────────────────── 設定 ─────────────────────────
SUBMISSION_PATH = "sample_submission.csv"
OUTPUT_PATH = "submission_v3_final.csv"

DATA_DIR = "data"
MARKET_DIRS = [os.path.join(DATA_DIR, "fin_pred_data", "market"),
               os.path.join(DATA_DIR, "live_data", "market")]
GLOBAL_PATHS = [os.path.join(DATA_DIR, "fin_pred_data", "global", "global_data.csv"),
                os.path.join(DATA_DIR, "live_data", "global", "global_data.csv")]

TRAIN_END = "2026-05-31"          # Phase 1：最終模型只用到這天（含）的 label
FOLDS = [
    ("2023-06-01", "2023-11-30"),
    ("2023-12-01", "2024-05-31"),
    ("2024-06-01", "2024-11-30"),
    ("2024-12-01", "2025-05-31"),
    ("2025-06-01", "2025-11-30"),
    ("2025-12-01", "2026-05-31"),
]
TRAIN_YEARS = None                # None = 用 2020 起全部

SEEDS = [42, 7, 2024, 887414, 67]
W = 0.25                          # 合併時大盤部分的權重
REPORT_TEST = True                # 最後印一次 6–9 月結果（只用來理解，不拿來調參）

LGB_PARAMS = dict(
    objective="binary",
    learning_rate=0.02,
    n_estimators=300,
    num_leaves=15,
    min_child_samples=200,
    feature_fraction=0.7,
    bagging_fraction=0.7,
    bagging_freq=1,
    reg_lambda=1.0,
    verbose=-1,
)

COL = {
    "etl:adj_close": "close",
    "etl:adj_open": "open",
    "etl:adj_high": "high",
    "etl:adj_low": "low",
    "price:成交筆數": "trades",
    "price:成交金額": "amount",
    "price:成交股數": "volume",
    "foreign_investors_shareholding:全體外資及陸資持股比率": "foreign_hold",
    "institutional_investors_trading_summary:外陸資買賣超股數(不含外資自營商)": "foreign_net",
    "institutional_investors_trading_summary:投信買賣超股數": "trust_net",
    "institutional_investors_trading_summary:自營商買賣超股數(自行買賣)": "dealer_self",
    "institutional_investors_trading_summary:自營商買賣超股數(避險)": "dealer_hedge",
    "BBANDS_upper": "bb_upper",
    "BBANDS_mid": "bb_mid",
    "BBANDS_lower": "bb_lower",
}

# ───────────────────────── 特徵清單 ─────────────────────────
GLOBAL_ALL = ["gspc_ret", "ixic_ret", "twii_ret", "ks11_ret",
              "vix", "vix_ratio", "vix_chg", "tx_oi_z", "tx_oi_chg",
              "gspc_ma20_bias", "gspc_std_20"]

MKT_FEATS = ["gspc_ret", "twii_ret", "ks11_ret",
             "vix_ratio", "vix_chg", "tx_oi_chg",
             "mkt_lag1", "mkt_lag5",
             "gspc_ma20_bias", "gspc_std_20"]

RANK_COLS = ["ret_5", "ret_20", "intraday_ret", "gap", "vol_ratio_20", "atr_ratio",
             "close_sma", "bb_pos", "rsi", "foreign_net", "trust_net", "dealer_net"]
RANK_FEATS = [c + "_rk" for c in RANK_COLS]
SEL_FEATS = (["intraday_ret", "gap", "hl_range", "ret_5", "ret_20", "up_rate_10",
              "intraday_ret_lag2", "e_lag1", "e_lag5"]
             + RANK_FEATS)


# ───────────────────────── 提交範本 ─────────────────────────
def load_submission():
    sub = pd.read_csv(SUBMISSION_PATH, encoding="utf-8-sig")
    id_col = sub.columns[0]
    date_cols = list(sub.columns[1:])
    return sub, id_col, date_cols, pd.to_datetime(date_cols)


def match_ids(raw_ids, available) -> dict:
    mapping = {}
    for x in raw_ids:
        s = str(x).strip()
        for cand in (s, s.zfill(4)):
            if cand in available:
                mapping[x] = cand
                break
        else:
            raise ValueError(f"找不到股票 {x} 對應的資料檔")
    return mapping


def available_ids():
    return {os.path.splitext(os.path.basename(p))[0]
            for d in MARKET_DIRS for p in glob.glob(os.path.join(d, "*.csv"))}


# ───────────────────────── 讀資料 ─────────────────────────
def load_market() -> pd.DataFrame:
    frames = []
    for d in MARKET_DIRS:
        for path in sorted(glob.glob(os.path.join(d, "*.csv"))):
            sid = os.path.splitext(os.path.basename(path))[0]
            df = pd.read_csv(path, encoding="utf-8-sig").rename(columns=COL)
            df["stock_id"] = sid
            frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    for c in df.columns:
        if c not in ("date", "stock_id"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.drop_duplicates(["stock_id", "date"], keep="last")
    return df.sort_values(["stock_id", "date"]).reset_index(drop=True)


def add_placeholder_rows(m, stock_ids, dates):
    want = pd.MultiIndex.from_product([stock_ids, dates], names=["stock_id", "date"])
    have = pd.MultiIndex.from_frame(m[["stock_id", "date"]])
    missing = want.difference(have)
    if len(missing):
        m = pd.concat([m, missing.to_frame(index=False)], ignore_index=True)
    return m.sort_values(["stock_id", "date"]).reset_index(drop=True)


def load_global() -> pd.DataFrame:
    frames = [pd.read_csv(p, encoding="utf-8-sig") for p in GLOBAL_PATHS if os.path.exists(p)]
    g = pd.concat(frames, ignore_index=True)
    g["date"] = pd.to_datetime(g["date"])
    return g.drop_duplicates("date", keep="last").sort_values("date")


# ───────────────────────── 特徵 ─────────────────────────
def build_stock_features(df):
    """先用 t 天收盤後的資訊算，最後整組 shift(1)。"""
    sid = df["stock_id"]
    g = df.groupby("stock_id")
    f = pd.DataFrame(index=df.index)

    f["intraday_ret"] = df["close"] / df["open"] - 1
    f["gap"] = df["open"] / g["close"].shift(1) - 1
    f["hl_range"] = (df["high"] - df["low"]) / df["close"]
    f["ret_5"] = df["close"] / g["close"].shift(5) - 1
    f["ret_20"] = df["close"] / g["close"].shift(20) - 1
    up = (df["close"] > df["open"]).astype(float).where(df["close"].notna())
    f["up_rate_10"] = up.groupby(sid).transform(lambda s: s.rolling(10, min_periods=5).mean())

    vol_ma20 = g["volume"].transform(lambda s: s.rolling(20, min_periods=5).mean())
    f["vol_ratio_20"] = df["volume"] / vol_ma20

    f["rsi"] = df["RSI"]
    f["close_sma"] = df["close"] / df["SMA"] - 1
    f["atr_ratio"] = df["ATR"] / df["close"]
    f["bb_pos"] = (df["close"] - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"])

    f["foreign_net"] = df["foreign_net"] / df["volume"]
    f["trust_net"] = df["trust_net"] / df["volume"]
    f["dealer_net"] = (df["dealer_self"] + df["dealer_hedge"]) / df["volume"]

    f = f.groupby(sid).shift(1)  # ★ 只保留 t-1 以前的資訊
    f["intraday_ret_lag2"] = f.groupby(sid)["intraday_ret"].shift(1)
    return f


def build_global_features(trade_dates):
    """每個台股交易日 t 取「日期嚴格早於 t」的最近一筆全球資料（美股以美國日期對齊）。"""
    g = load_global()
    out = pd.DataFrame({"date": np.sort(trade_dates.unique())})

    def attach(out, s):
        return pd.merge_asof(out, s.sort_values("date"), on="date", allow_exact_matches=False)

    for col, name in {"^GSPC": "gspc", "^IXIC": "ixic", "^TWII": "twii", "^KS11": "ks11"}.items():
        s = g[["date", col]].dropna().copy()
        s[f"{name}_ret"] = pd.to_numeric(s[col], errors="coerce").pct_change()
        out = attach(out, s[["date", f"{name}_ret"]])

    s = g[["date", "^GSPC"]].dropna().copy()
    x = pd.to_numeric(s["^GSPC"], errors="coerce")
    s["gspc_ma20_bias"] = x / x.rolling(20, min_periods=16).mean() - 1
    s["gspc_std_20"] = x.pct_change().rolling(20, min_periods=16).std()
    out = attach(out, s[["date", "gspc_ma20_bias", "gspc_std_20"]])

    s = g[["date", "^VIX"]].dropna().copy()
    x = pd.to_numeric(s["^VIX"], errors="coerce")
    s["vix"] = x
    s["vix_ratio"] = x / x.rolling(20, min_periods=10).mean()
    s["vix_chg"] = x.diff()
    out = attach(out, s[["date", "vix", "vix_ratio", "vix_chg"]])

    s = g[["date", "TX_OI"]].dropna().copy()
    x = pd.to_numeric(s["TX_OI"], errors="coerce")
    roll = x.rolling(250, min_periods=20)
    s["tx_oi_z"] = (x - roll.mean()) / roll.std()
    s["tx_oi_chg"] = x.diff() / x.diff().rolling(60, min_periods=20).std()
    out = attach(out, s[["date", "tx_oi_z", "tx_oi_chg"]])
    return out


def build_daily(data):
    """每天一列：大盤（全部股票平均）日內報酬 + 全球特徵。"""
    d = data.groupby("date").agg(m_all=("ret", "mean")).reset_index()
    gf = data.groupby("date")[GLOBAL_ALL].first().reset_index()
    d = d.merge(gf, on="date").sort_values("date").reset_index(drop=True)
    d["mkt_lag1"] = d["m_all"].shift(1)
    d["mkt_lag5"] = d["m_all"].rolling(5, min_periods=3).mean().shift(1)
    d["scale_m"] = d["m_all"].abs().rolling(60, min_periods=20).mean().shift(1)
    return d


def build_dataset(target_ids, pred_dates, verbose=True):
    """pred_dates：要預測、但可能還沒有資料的日期（會補上空白列，讓特徵算得出來）。"""
    m = load_market()
    last_market_date = m.loc[m["close"].notna(), "date"].max()
    if verbose:
        print("=== 資料檢查 ===")
        print(f"股票數：{m['stock_id'].nunique()}，日期：{m['date'].min().date()} ~ {last_market_date.date()}")
        print(f"y 與 (close > open) 一致比例：{((m['close'] > m['open']).astype(int) == m['y']).mean():.4f}")

    m = add_placeholder_rows(m, target_ids, pred_dates)
    data = pd.concat([m[["date", "stock_id", "open", "close", "y"]], build_stock_features(m)], axis=1)
    data = data.merge(build_global_features(m["date"]), on="date", how="left")
    data = data.sort_values(["stock_id", "date"]).reset_index(drop=True)
    data = data.replace([np.inf, -np.inf], np.nan)

    data["ret"] = data["close"] / data["open"] - 1
    data["m_all"] = data.groupby("date")["ret"].transform("mean")
    data["e"] = data["ret"] - data["m_all"]

    g = data.groupby("stock_id")["e"]
    data["e_lag1"] = g.shift(1)
    data["e_lag5"] = g.transform(lambda s: s.rolling(5, min_periods=3).mean().shift(1))
    data["scale_e"] = g.transform(lambda s: s.abs().rolling(60, min_periods=20).mean().shift(1))
    ranks = data.groupby("date")[RANK_COLS].rank(pct=True)
    ranks.columns = RANK_FEATS
    data = pd.concat([data, ranks], axis=1).replace([np.inf, -np.inf], np.nan)

    return data, build_daily(data), last_market_date


# ───────────────────────── 模型 ─────────────────────────
def fit_select(train, test):
    """選股模型：label = e>0、權重 |e|，多 seed 平均。回傳 (p_s, 最後一個 seed 的模型)。"""
    tr = train.dropna(subset=["e"])
    tr = tr[tr["e"] != 0]
    y = (tr["e"] > 0).astype(int)
    w = tr["e"].abs()
    w = w / w.mean()
    probs, model = [], None
    for s in SEEDS:
        model = lgb.LGBMClassifier(**LGB_PARAMS, random_state=s)
        model.fit(tr[SEL_FEATS], y, sample_weight=w)
        probs.append(model.predict_proba(test[SEL_FEATS])[:, 1])
    return np.mean(probs, axis=0), model


def _clip(z):
    return np.clip(z, -4, 4)


def fit_market(daily_tr):
    tr = daily_tr.dropna(subset=["m_all"])
    tr = tr[tr["m_all"] != 0]
    y = (tr["m_all"] > 0).astype(int)
    w = tr["m_all"].abs()
    w = w / w.mean()
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        FunctionTransformer(_clip),          # 壓住 2020 疫情這類極端值
        LogisticRegression(C=0.1, max_iter=1000),
    )
    model.fit(tr[MKT_FEATS], y, logisticregression__sample_weight=w.values)
    return model


def predict_scores(tr, te, daily):
    """用 tr 訓練，對 te 產生 V3 的預測。回傳 (每列的 p_m / p_s / score / pred, 兩個模型)。"""
    d_tr = daily[daily["date"].isin(tr["date"].unique())]
    d_idx = daily.set_index("date")
    d_te = d_idx.loc[te["date"].unique()]

    mkt = fit_market(d_tr)
    p_day = pd.Series(mkt.predict_proba(d_te[MKT_FEATS])[:, 1], index=d_te.index)
    p_m = te["date"].map(p_day).values
    p_s, sel = fit_select(tr, te)

    scale_m = te["date"].map(d_idx["scale_m"]).fillna(d_tr["scale_m"].median()).values
    scale_e = te["scale_e"].fillna(tr["scale_e"].median()).values
    score = W * (2 * p_m - 1) * scale_m + (2 * p_s - 1) * scale_e

    out = pd.DataFrame({"p_m": p_m, "p_s": p_s, "score": score,
                        "pred": (score > 0).astype(int)}, index=te.index)
    return out, dict(market_model=mkt, select_model=sel)


def predict_all(tr, te, daily):
    """CV 用：V3 加上幾個簡單基準。"""
    res, info = predict_scores(tr, te, daily)
    idx = te.index
    out = {
        "all1": pd.Series(1, index=idx),
        "all0": pd.Series(0, index=idx),
        "market_only": pd.Series((res["p_m"] > 0.5).astype(int), index=idx),
        "select_only": pd.Series((res["p_s"] > 0.5).astype(int), index=idx),
        "v3": res["pred"],
    }
    return out, info


# ───────────────────────── 評分 ─────────────────────────
def evaluate(va, pred):
    s = 2 * pred - 1
    m50 = va.groupby("date")["ret"].transform("mean")   # 這 50 檔當天的平均
    e50 = va["ret"] - m50
    g = va["stock_id"]
    daily = pred.groupby(va["date"]).mean()
    return dict(
        ar=(s * va["ret"]).groupby(g).mean().mean(),
        ar_mkt=(s * m50).groupby(g).mean().mean(),
        ar_sel=(s * e50).groupby(g).mean().mean(),
        pct1=pred.mean(),
        unanimous=((daily == 0) | (daily == 1)).mean(),
    )


def get_train(data, cutoff, inclusive):
    cutoff = pd.Timestamp(cutoff)
    mask = data["date"] <= cutoff if inclusive else data["date"] < cutoff
    if TRAIN_YEARS:
        mask &= data["date"] >= cutoff - pd.DateOffset(years=TRAIN_YEARS)
    return data[mask]


def get_valid(data, vs, ve, target_ids):
    m = (data["date"] >= vs) & (data["date"] <= ve) & data["stock_id"].isin(target_ids)
    return data[m].dropna(subset=["ret"])


def show_results(res):
    order = list(dict.fromkeys(res["strategy"]))
    ar = res.pivot(index="strategy", columns="fold", values="ar").loc[order]
    summ = pd.DataFrame({"mean": ar.mean(axis=1), "std": ar.std(axis=1),
                         "n_pos": (ar > 0).sum(axis=1).astype(int),
                         "beat_all0": ar.gt(ar.loc["all0"], axis=1).sum(axis=1).astype(int)})
    extra = res.groupby("strategy")[["ar_mkt", "ar_sel", "pct1", "unanimous"]].mean().loc[order]
    print(pd.concat([ar, summ, extra], axis=1).to_string(float_format=lambda x: f"{x:.5f}"))


def run_cv(data, daily, target_ids):
    print("\n=== Walk-forward 驗證（6 段 × 半年）===")
    rows = []
    for vs, ve in FOLDS:
        tr = get_train(data, vs, inclusive=False)
        va = get_valid(data, vs, ve, target_ids)
        preds, _ = predict_all(tr, va, daily)
        for name, p in preds.items():
            rows.append({"strategy": name, "fold": f"{vs[:7]}~{ve[:7]}", **evaluate(va, p)})
        print(f"  fold {vs[:7]}~{ve[:7]} 完成")
    print("\n各 fold 的 AR 與彙總（beat_all0 = 贏過全部猜 0 的 fold 數）：")
    res = pd.DataFrame(rows)
    show_results(res)
    res.to_csv("cv_v3_final.csv", index=False, encoding="utf-8-sig")


def print_models(info):
    lr = info["market_model"][-1]
    print("\n=== 大盤模型係數（標準化後，正 = 傾向猜漲）===")
    print(pd.Series(lr.coef_[0], index=MKT_FEATS).sort_values(key=abs, ascending=False)
          .round(4).to_string())
    imp = pd.Series(info["select_model"].booster_.feature_importance("gain"), index=SEL_FEATS)
    print("\n=== 選股模型特徵重要度（gain，前 15）===")
    print((imp / imp.sum()).sort_values(ascending=False).head(15).round(4).to_string())


# ───────────────────────── Phase 1 最終預測 ─────────────────────────
def final_predict(data, daily, sub, id_col, date_cols, sub_dates, id_map, last_market_date):
    tr = get_train(data, TRAIN_END, inclusive=True)
    te = data[data["date"].isin(sub_dates) & data["stock_id"].isin(id_map.values())].copy()
    preds, info = predict_all(tr, te, daily)
    pred = preds["v3"]
    print_models(info)

    future = sorted(d for d in sub_dates if d > last_market_date)
    if len(future) > 1:
        print(f"\n⚠ 資料只到 {last_market_date.date()}，{future[1].date()} 之後缺前一日資料，預測不可靠")

    daily_mean = pred.groupby(te["date"]).mean()
    print(f"\n[v3] 預測為 1 的比例 {pred.mean():.3f}（每天介於 {daily_mean.min():.2f} ~ {daily_mean.max():.2f}）")

    te["pred"] = pred
    pivot = te.pivot(index="stock_id", columns="date", values="pred")
    out = sub.copy()
    sids = out[id_col].map(id_map)
    for col, d in zip(date_cols, sub_dates):
        out[col] = sids.map(pivot[d]) if d in pivot.columns else np.nan
    n_missing = int(out[date_cols].isna().sum().sum())
    if n_missing:
        print(f"⚠ 有 {n_missing} 格沒有預測，暫時填 1")
        out[date_cols] = out[date_cols].fillna(1)
    out[date_cols] = out[date_cols].astype(int)
    out.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    print(f"已輸出 {OUTPUT_PATH}：{out.shape[0]} 檔 × {len(date_cols)} 天")

    if REPORT_TEST:
        lab = te.dropna(subset=["ret"])
        if len(lab):
            print("\n=== 6–9 月結果（僅供理解，請勿據此調參）===")
            rows = [{"strategy": n, **evaluate(lab, preds[n].loc[lab.index])}
                    for n in ["all0", "all1", "v3"]]
            print(pd.DataFrame(rows).set_index("strategy")
                  .to_string(float_format=lambda x: f"{x:.5f}"))


if __name__ == "__main__":
    sub, id_col, date_cols, sub_dates = load_submission()
    id_map = match_ids(sub[id_col], available_ids())
    target_ids = list(id_map.values())
    print(f"從範本讀到 {len(target_ids)} 檔股票、{len(sub_dates)} 個預測日")

    data, daily, last_market_date = build_dataset(target_ids, sub_dates)
    print(f"大盤模型特徵 {len(MKT_FEATS)} 個；選股模型特徵 {len(SEL_FEATS)} 個；w={W}")

    run_cv(data, daily, target_ids)
    final_predict(data, daily, sub, id_col, date_cols, sub_dates, id_map, last_market_date)
