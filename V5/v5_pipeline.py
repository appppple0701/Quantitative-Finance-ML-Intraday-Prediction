# -*- coding: utf-8 -*-
"""
Financial Prediction - V5 pipeline
==================================

Three ways to estimate mu = E[r | x], where r = close/open - 1 (same day):

  M1  direct regression   : LightGBM (Huber) on z = r / sigma            -> p = 1[mu_hat > 0]
  M2  decomposition       : q = P(r>0|x) (calibrated classifier)
                            mu+ = E[r | r>0, x], mu- = E[r | r<0, x]      -> mu = q*mu+ + (1-q)*mu-
  M3  |r|-weighted class. : LightGBM binary, label 1[r>0], weight |r|   (directly optimises the AR metric)

  ENS average of M1, M2, RIDGE (all are expected returns in the same units)

  Market + selection split (V2~V4 idea, in V5 form):
  MKT market model   : day-level features only (one row per day, ~1.4k rows) -> RidgeCV on
                       m_t = mean r of the target stocks. Every stock gets the same sign.
  SEL selection model: LightGBM on (r - daily mean r) / sigma, pure cross-sectional ranking.
  MS  combined       : mu = lambda * m_hat_t + s_hat_i  (both in return units)
                       MS = lambda 1, MS50 / MS25 = lambda 0.5 / 0.25, SEL = lambda 0
  MKTC / MSC*        : same with a compact market model (a handful of pre-open features)
  SELMED             : SEL split at the daily median -> exactly half long, half short (timing = 0)
  SELR / MSR25 / MSR50 (--methods ...,RANK): selection by two LambdaRank models (one ranks the
                       strongest stocks, one the weakest), score = z_up - z_down, calibrated to
                       return units on the inner validation slice, then + lambda * MKT

  N_ features (OFF by default, --exposure to turn on; CV showed they hurt selection):
  stock-specific pre-open exposure: for each pre-open signal x (night session, Asia
  gap, SOX, TSM ADR, ADR premium change, S&P), beta_i = rolling 120-day sensitivity of stock i's
  intraday r to x, estimated on days <= t-1; features beta_i, beta_i * x_t and its daily-demeaned form.

  python v5_pipeline.py mktcurve --data_dir data --extra_features features_extra.pkl --extra_groups K_pre,L_macro,M_cal
      learning curve of the market model: training window (1/2/3 years/all) and time-decay half-life
  python v5_pipeline.py ablate --seeds 0 --data_dir data --extra_features features_extra.pkl --extra_groups K_pre,L_macro,M_cal
      selection-model group ablation: drop one feature group at a time, report the change in select_bp

plus baselines: all-1, all-0, ridge regression on z.

Leakage rules (enforced in code, verified by `selftest`):
  * Prediction for Taiwan date t is made before 09:00 on t, so EVERYTHING from the
    market files (prices, volume, chips, RSI/SMA/MACD/ATR/BBANDS, y) may only be used up to t-1.
    -> all per-stock features are computed on day-t data and then shifted by one row.
  * Global data: for Taiwan date t we take the latest global row with date STRICTLY < t
    (merge_asof, allow_exact_matches=False). US date t-1 closes ~05:00 Taipei on t, so it is usable.
  * Cross-sectional features are built only from already-shifted features.
  * Calendar features use only the trading calendar (known in advance).
  * Target dates that do not exist in the data (live mode) get placeholder rows with NaN values,
    so the model physically cannot see same-day data.
  * Optional external features (your A~M groups) get a per-group lag. K_pre / L_macro / M_cal were
    aligned to "t 08:50" by extra_features.py (avail_ts rule + perturbation audit) and I_cal is pure
    calendar -> lag 0. A~J (features.py) have unknown timing -> lag 1 (safe either way; a timing probe
    tells you whether they were already shifted).
    A suspicious-IC scan flags (and by default drops) features that look like same-day leaks.

Extra data (twcrawl.py / twbuild.py):
  --pool_dir data/pool/market   more stocks in the professor's CSV format: used for TRAINING only
                                (evaluation and submissions stay on the 50 target stocks)
  --extra_features a.pkl,b.pkl  several feature files at once
  --train_start 2017-06-01      use pre-2020 history (pool files / extended targets) for training

Usage
-----
  python v5_pipeline.py selftest --data_dir data
  python v5_pipeline.py cv       --data_dir data [--extra_features features_extra.pkl --extra_groups K_pre,L_macro,M_cal]
  python v5_pipeline.py phase1   --data_dir data --sample sample_submission.csv [--refit monthly]
  python v5_pipeline.py live     --data_dir data --sample sample_submission.csv --date 2026-11-17
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

# --------------------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------------------
COLMAP = {
    "etl:adj_open": "o",
    "etl:adj_high": "h",
    "etl:adj_low": "l",
    "etl:adj_close": "c",
    "price:成交筆數": "trades",
    "price:成交金額": "amt",
    "price:成交股數": "vol",
    "foreign_investors_shareholding:全體外資及陸資持股比率": "fhold",
    "institutional_investors_trading_summary:外陸資買賣超股數(不含外資自營商)": "f_net",
    "institutional_investors_trading_summary:投信買賣超股數": "trust_net",
    "institutional_investors_trading_summary:自營商買賣超股數(自行買賣)": "dself_net",
    "institutional_investors_trading_summary:自營商買賣超股數(避險)": "dhedge_net",
    "RSI": "rsi",
    "SMA": "sma",
    "MACD": "macd",
    "ATR": "atr",
    "BBANDS_upper": "bbu",
    "BBANDS_mid": "bbm",
    "BBANDS_lower": "bbl",
    "y": "y",
}
RAW_COLS = [v for v in COLMAP.values() if v != "y"]
GLOBAL_COLS = ["^VIX", "^IXIC", "^GSPC", "^TWII", "^KS11", "TX_OI"]

# lag (in trading rows) applied to external feature groups, by name prefix
EXTRA_LAG = {"K_pre": 0, "L_macro": 0, "M_cal": 0, "I_cal": 0}
EXTRA_DEFAULT_LAG = 1
MIN_COVERAGE = 0.01   # keep features present on >1% of training rows (ADR features exist for 4 stocks only)
IC_WARN, IC_DROP = 0.08, 0.30  # |Spearman IC with same-day r| thresholds


@dataclass
class Cfg:
    seeds: tuple = (0, 1, 2)
    lgb_params: dict = field(default_factory=lambda: dict(
        learning_rate=0.03, num_leaves=15, max_depth=5, min_child_samples=300,
        subsample=0.7, subsample_freq=1, colsample_bytree=0.6,
        reg_lambda=10.0, reg_alpha=1.0, n_estimators=2000, verbose=-1, n_jobs=-1,
    ))
    inner_valid_frac: float = 0.15   # last share of training dates used for early stopping / calibration
    z_clip: float = 5.0
    w_clip_q: float = 1.0      # M3 weight = |r|, no clipping (clipping biased M3 towards long)


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------
def _read_csv(path):
    return pd.read_csv(path, encoding="utf-8-sig")


def load_market(data_dir: str, pool_dir: str | None = None) -> pd.DataFrame:
    frames = []
    if pool_dir:
        pf = sorted(glob.glob(os.path.join(pool_dir, "*.csv")))
        for f in pf:
            df = _read_csv(f)
            df["stock"] = os.path.splitext(os.path.basename(f))[0]
            df["src"] = -1                       # lowest priority: professor data wins on overlaps
            frames.append(df)
        print(f"[pool] {len(pf)} files from {pool_dir} (training only)")
    for sub in ["fin_pred_data", "live_data"]:
        for f in sorted(glob.glob(os.path.join(data_dir, sub, "market", "*.csv"))):
            df = _read_csv(f)
            df["stock"] = os.path.splitext(os.path.basename(f))[0]
            df["src"] = 0 if sub == "fin_pred_data" else 1
            frames.append(df)
    if not frames:
        raise FileNotFoundError(f"no market csv under {data_dir}/(fin_pred_data|live_data)/market/")
    df = pd.concat(frames, ignore_index=True).rename(columns=COLMAP)
    df["date"] = pd.to_datetime(df["date"])
    df = (df.sort_values(["stock", "date", "src"])
            .drop_duplicates(["stock", "date"], keep="last")
            .drop(columns="src").reset_index(drop=True))
    for c in RAW_COLS + ["y"]:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return drop_holidays(df, "o", "c")


def drop_holidays(df, o="o", c="c", min_share=0.9, min_stocks=20):
    """Days on which (almost) every stock has close == open are exchange holidays filled with dummy
    rows (e.g. a typhoon day). They are not trading days: drop them so they neither train the model nor
    sit inside rolling windows."""
    flat = (df[c] == df[o]).groupby(df["date"]).mean()
    size = df.groupby("date").size()
    bad = flat[(flat >= min_share) & (size >= min_stocks)].index
    if len(bad):
        print(f"[data] dropped {len(bad)} holiday day(s) with dummy rows: {[d.date().isoformat() for d in bad]}")
        df = df[~df["date"].isin(bad)].reset_index(drop=True)
    return df


def load_global(data_dir: str) -> pd.DataFrame:
    frames = []
    for sub in ["fin_pred_data", "live_data"]:
        f = os.path.join(data_dir, sub, "global", "global_data.csv")
        if os.path.exists(f):
            g = _read_csv(f)
            g["src"] = 0 if sub == "fin_pred_data" else 1
            frames.append(g)
    g = pd.concat(frames, ignore_index=True)
    g["date"] = pd.to_datetime(g["date"])
    g = (g.sort_values(["date", "src"]).drop_duplicates("date", keep="last")
          .drop(columns="src").reset_index(drop=True))
    for c in GLOBAL_COLS:
        g[c] = pd.to_numeric(g[c], errors="coerce")
    return g


def load_extras(paths: str | None, groups: str | None = None) -> list:
    """Comma-separated feature files -> list of tables (files without selected groups are skipped)."""
    if not paths:
        return []
    out = []
    for p in [x.strip() for x in paths.split(",") if x.strip()]:
        try:
            ex = load_extra(p, groups)
        except ValueError as e:
            if "no '<GROUP>__name' feature columns selected" in str(e):
                print(f"[extra] {p}: none of the requested groups, skipped")
                continue
            raise
        if ex is not None:
            out.append(ex)
    if not out:
        raise ValueError("no feature columns selected from --extra_features - check --extra_groups")
    return out


def load_extra(path: str | None, groups: str | None = None) -> pd.DataFrame | None:
    """Wide table: date, [stock], features. Only columns named '<GROUP>__<name>' are used
    (so raw prices / targets that may sit in the same file can never slip in)."""
    if not path:
        return None
    if path.endswith((".pkl", ".pickle")):
        ex = pd.read_pickle(path)
    elif path.endswith(".parquet"):
        ex = pd.read_parquet(path)
    else:
        ex = _read_csv(path)
    ex = ex.reset_index() if "date" not in ex.columns else ex
    ex = ex.rename(columns={k: "stock" for k in ["stock_id", "id", "ticker", "code"] if k in ex})
    if {"source", "field", "value"} <= set(ex.columns):
        raise ValueError(f"{path} is the raw long table from extra_data.py, not a feature table. "
                         f"Use features_extra.pkl (output of extra_features.py).")
    ex["date"] = pd.to_datetime(ex["date"]).dt.normalize()
    if "stock" in ex:
        ex["stock"] = ex["stock"].astype(str).str.replace(r"\.0$", "", regex=True)
    feat = [c for c in ex.columns if "__" in str(c)]
    if groups:
        want = [g.strip() for g in groups.split(",") if g.strip()]
        feat = [c for c in feat if c.split("__")[0] in want]
    ignored = [c for c in ex.columns if c not in feat and c not in ("date", "stock")]
    print(f"[extra] {path}: {ex.shape[0]} rows; using {len(feat)} feature columns "
          f"from groups {sorted({c.split('__')[0] for c in feat})}; ignoring {len(ignored)} other columns")
    if not feat:
        raise ValueError("no '<GROUP>__name' feature columns selected - check --extra_groups")
    keep = ["date"] + (["stock"] if "stock" in ex else []) + feat
    return ex[keep]


def add_placeholder_rows(mk: pd.DataFrame, stocks, dates) -> pd.DataFrame:
    """Rows for (stock, date) pairs that are missing. All values NaN -> nothing from day t can be used."""
    want = pd.MultiIndex.from_product([list(map(str, stocks)), pd.to_datetime(list(dates))],
                                      names=["stock", "date"])
    have = pd.MultiIndex.from_frame(mk[["stock", "date"]])
    miss = want.difference(have)
    if len(miss) == 0:
        return mk
    add = pd.DataFrame(index=miss).reset_index()
    return pd.concat([mk, add], ignore_index=True).sort_values(["stock", "date"]).reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Feature engineering  (day-t "end of day" quantities, shifted by one row at the end)
# --------------------------------------------------------------------------------------
def _per_stock_eod(d: pd.DataFrame) -> pd.DataFrame:
    """d: one stock, sorted by date. Returns end-of-day features for each row (NOT yet shifted)."""
    o, h, l, c = d["o"], d["h"], d["l"], d["c"]
    vol = d["vol"].replace(0, np.nan)
    f = pd.DataFrame(index=d.index)

    intra = c / o - 1
    ret1 = c / c.shift(1) - 1
    gap = o / c.shift(1) - 1   # overnight gap of day t (known after the open of t -> used only after shift)

    # A: k-bar of the day
    f["A_kmid"] = intra
    f["A_klen"] = (h - l) / o
    f["A_kup"] = (h - np.maximum(o, c)) / o
    f["A_klow"] = (np.minimum(o, c) - l) / o
    f["A_ksft"] = (2 * c - h - l) / o
    f["A_kmid2"] = (c - o) / (h - l + 1e-12)

    # B: momentum
    f["B_ret1"] = ret1
    for n in (5, 10, 20, 60):
        f[f"B_roc_{n}"] = c / c.shift(n) - 1
        f[f"B_ma_bias_{n}"] = c / c.rolling(n).mean() - 1
        hh, ll = h.rolling(n).max(), l.rolling(n).min()
        f[f"B_rsv_{n}"] = (c - ll) / (hh - ll + 1e-12)

    # C: volatility
    for n in (5, 20, 60):
        f[f"C_std_{n}"] = ret1.rolling(n).std()
        f[f"C_range_{n}"] = f["A_klen"].rolling(n).mean()
    f["C_std_ratio_5_20"] = f["C_std_5"] / (f["C_std_20"] + 1e-12)
    f["C_atr_rel"] = d["atr"] / c
    f["C_bb_width"] = (d["bbu"] - d["bbl"]) / d["bbm"]

    # D: volume
    lv = np.log(vol)
    f["D_vchg_1"] = lv - lv.shift(1)
    for n in (5, 20, 60):
        f[f"D_vrel_{n}"] = vol / vol.rolling(n).mean()
    f["D_amt_rel20"] = d["amt"] / d["amt"].rolling(20).mean()
    size = d["amt"] / d["trades"].replace(0, np.nan)
    f["D_size_rel20"] = size / size.rolling(20).mean()
    f["D_corr_rv_20"] = ret1.rolling(20).corr(f["D_vchg_1"])

    # E: chips (normalised by volume)
    for k in ("f_net", "trust_net", "dself_net", "dhedge_net"):
        f[f"E_{k}"] = d[k] / vol
        for n in (5, 20):
            f[f"E_{k}_{n}"] = d[k].rolling(n).sum() / vol.rolling(n).sum()
    inst = d["f_net"] + d["trust_net"] + d["dself_net"] + d["dhedge_net"]
    f["E_inst"] = inst / vol
    f["E_inst_5"] = inst.rolling(5).sum() / vol.rolling(5).sum()
    sgn = np.sign(d["f_net"]).fillna(0)
    grp = (sgn != sgn.shift()).cumsum()
    f["E_f_streak"] = sgn * sgn.groupby(grp).cumcount().add(1)
    f["E_fhold"] = d["fhold"]
    for n in (1, 5, 20):
        f[f"E_fhold_d{n}"] = d["fhold"] - d["fhold"].shift(n)

    # F: provided indicators (relative forms)
    f["F_rsi"] = d["rsi"]
    f["F_rsi_chg5"] = d["rsi"] - d["rsi"].shift(5)
    f["F_macd_rel"] = d["macd"] / c
    f["F_sma_bias"] = c / d["sma"] - 1
    f["F_bb_pctb"] = (c - d["bbl"]) / (d["bbu"] - d["bbl"] + 1e-12)

    # J: history of the target itself (past intraday returns / overnight gaps)
    for n in (5, 20, 60):
        f[f"J_intra_mean_{n}"] = intra.rolling(n).mean()
    f["J_up_rate_20"] = (intra > 0).astype(float).where(intra.notna()).rolling(20).mean()
    f["J_intra_std_20"] = intra.rolling(20).std()
    f["J_intra_sharpe_20"] = f["J_intra_mean_20"] / (f["J_intra_std_20"] + 1e-12)
    f["J_gap"] = gap
    f["J_gap_mean_5"] = gap.rolling(5).mean()
    f["J_gap_mean_20"] = gap.rolling(20).mean()
    f["J_gap_intra_corr_60"] = gap.rolling(60).corr(intra)
    return f


def build_stock_features(mk: pd.DataFrame) -> pd.DataFrame:
    mk = mk.sort_values(["stock", "date"]).reset_index(drop=True)
    parts = []
    for _, d in mk.groupby("stock", sort=False):
        eod = _per_stock_eod(d)
        parts.append(eod.shift(1))          # <<< the key anti-leak step: only info up to t-1
    feats = pd.concat(parts).loc[mk.index]
    out = pd.concat([mk[["stock", "date"]], feats], axis=1)

    # sigma for target scaling (already lagged: std of intraday returns up to t-1)
    out["sigma"] = out["J_intra_std_20"].clip(lower=1e-3)

    # I: calendar (trading calendar is known in advance)
    cal = pd.Series(sorted(mk["date"].unique()))
    gapd = pd.Series(cal.diff().dt.days.values, index=cal.values)
    out["I_dow"] = out["date"].dt.day_of_week
    out["I_month"] = out["date"].dt.month
    out["I_dom"] = out["date"].dt.day
    out["I_gap_days"] = out["date"].map(gapd)
    # pure calendar rule (no peeking at the next row of the data, which does not exist live)
    out["I_month_last_bd"] = ((out["date"] + pd.offsets.BDay(1)).dt.month != out["date"].dt.month).astype(float)

    # H: cross-sectional (built from already-lagged columns only)
    rank_cols = ["B_ret1", "B_roc_5", "B_roc_20", "B_ma_bias_20", "C_std_20", "D_vrel_20",
                 "E_f_net", "E_f_net_5", "E_inst", "F_rsi", "J_intra_mean_5", "J_intra_mean_20", "A_kmid"]
    g = out.groupby("date")
    for col in rank_cols:
        out[f"H_rank_{col}"] = g[col].rank(pct=True)
    out["H_mkt_kmid"] = g["A_kmid"].transform("mean")
    out["H_mkt_ret1"] = g["B_ret1"].transform("mean")
    out["H_mkt_up_ratio"] = g["A_kmid"].transform(lambda s: (s > 0).mean())
    out["H_mkt_f_net"] = g["E_f_net"].transform("mean")
    out["H_kmid_vs_mkt"] = out["A_kmid"] - out["H_mkt_kmid"]
    out["H_ret1_vs_mkt"] = out["B_ret1"] - out["H_mkt_ret1"]
    return out


def build_global_features(gl: pd.DataFrame) -> pd.DataFrame:
    g = gl.sort_values("date").set_index("date")[GLOBAL_COLS].ffill()   # ffill uses past only
    f = pd.DataFrame(index=g.index)
    for col, nm in [("^IXIC", "ixic"), ("^GSPC", "gspc"), ("^TWII", "twii"), ("^KS11", "ks11")]:
        s = g[col]
        r = s.pct_change(fill_method=None)
        f[f"G_{nm}_ret1"] = r
        f[f"G_{nm}_ret5"] = s.pct_change(5, fill_method=None)
        f[f"G_{nm}_ret20"] = s.pct_change(20, fill_method=None)
        f[f"G_{nm}_ma20_bias"] = s / s.rolling(20).mean() - 1
        f[f"G_{nm}_std20"] = r.rolling(20).std()
    v = g["^VIX"]
    f["G_vix"] = v
    f["G_vix_chg1"] = v.diff()
    f["G_vix_rel20"] = v / v.rolling(20).mean() - 1
    oi = g["TX_OI"]
    f["G_txoi_chg1"] = oi.pct_change(fill_method=None)
    f["G_txoi_chg5"] = oi.pct_change(5, fill_method=None)
    f["G_txoi_z20"] = (oi - oi.rolling(20).mean()) / (oi.rolling(20).std() + 1e-12)
    f["G_us_minus_tw_ret1"] = f["G_gspc_ret1"] - f["G_twii_ret1"]
    return f.reset_index()


def attach_global(feat: pd.DataFrame, gfeat: pd.DataFrame) -> pd.DataFrame:
    left = feat.sort_values("date").reset_index()
    gf = gfeat.sort_values("date").rename(columns={"date": "gdate"})
    m = pd.merge_asof(left, gf, left_on="date", right_on="gdate",
                      direction="backward", allow_exact_matches=False)   # strictly earlier global row
    m["G_staleness_days"] = (m["date"] - m["gdate"]).dt.days
    return m.drop(columns="gdate").set_index("index").sort_index()


def attach_extra(feat: pd.DataFrame, ex: pd.DataFrame | None, r: pd.Series | None = None) -> pd.DataFrame:
    if ex is None:
        return feat
    cols = [c for c in ex.columns if c not in ("date", "stock")]
    keys = ["stock", "date"]
    if "stock" in ex and set(ex["stock"]).isdisjoint(set(feat["stock"])):
        raise ValueError("extra-feature stock ids do not match market file names")
    if "stock" in ex:
        # features.py may have been built on fewer stocks; day-level groups (same value for every
        # stock on a date) can be spread to all stocks, per-stock groups cannot
        pass
    else:
        keys = ["date"]
    ex = ex[keys + cols].drop_duplicates(keys, keep="last")
    # put extra features on the model's own (stock, date) grid, then lag per group
    m = (feat[["stock", "date"]].reset_index()
         .merge(ex, on=keys, how="left")
         .set_index("index")
         .sort_values(["stock", "date"]))
    lag_info = {c: next((v for k, v in EXTRA_LAG.items() if c.startswith(k)), EXTRA_DEFAULT_LAG) for c in cols}
    if "stock" in ex:
        # day-level groups (K/L/M/I) are identical across stocks -> fill stocks missing from the file
        for c in cols:
            if c.split("__")[0] in EXTRA_LAG:
                m[c] = m[c].fillna(m.groupby("date")[c].transform("first"))
    if r is not None and VERBOSE:
        _timing_probe(m, r, lag_info)
    for c in cols:
        if lag_info[c]:
            m[c] = m.groupby("stock")[c].shift(lag_info[c])
    m = m.reindex(feat.index)
    cov = m[cols].notna().groupby(feat["date"].dt.year).mean().mean(axis=1)
    if VERBOSE:
        print("[extra] coverage by year: " + ", ".join(f"{y}:{v:.0%}" for y, v in cov.items()))
    out = feat.copy()
    for c in cols:
        out[f"X_{c}"] = pd.to_numeric(m[c], errors="coerce")
    lag0 = sorted({c.split("__")[0] for c, v in lag_info.items() if v == 0})
    lag1 = sorted({c.split("__")[0] for c, v in lag_info.items() if v == 1})
    if VERBOSE:
        print(f"[extra] attached {len(cols)} features | lag 0 (known before 09:00): {lag0} | lag 1: {lag1}")
    return out


def _timing_probe(m: pd.DataFrame, r: pd.Series, lag_info: dict):
    """Before lagging: how strongly does each lag-1 group relate to SAME-DAY r?
    A group built from day-t closes (e.g. A_kbar__kmid = close/open-1 of day t) shows |IC| near 1,
    which means lag 1 is required (and applied). A small |IC| means the file was already shifted,
    so the extra lag only costs one day of freshness - it never leaks."""
    rr = r.reindex(m.index)
    by_group = {}
    for c, lag in lag_info.items():
        if lag != 1:
            continue
        x = pd.to_numeric(m[c], errors="coerce")
        ok = x.notna() & rr.notna()
        if ok.sum() < 1000:
            continue
        ic = abs(x[ok].rank().corr(rr[ok].rank()))
        g = c.split("__")[0]
        if ic > by_group.get(g, (0, ""))[0]:
            by_group[g] = (ic, c)
    if by_group:
        print("[extra] timing probe (max |IC| with same-day r BEFORE lag; ~1 = day-t data, lag needed):")
        for g, (ic, c) in sorted(by_group.items()):
            print(f"         {g:<10} {ic:.3f}  ({c})")


EXPOSURE_SIGNALS = {
    "night": "X_K_pre__tx_night_ret",
    "asia": "X_K_pre__asia_gap_mean",
    "sox": "X_K_pre__sox_ret_1",
    "tsm": "X_K_pre__tsm_ret_1",
    "adrchg": "X_K_pre__adr_prem_chg_1",
    "spx": "G_gspc_ret1",
}
EXPO_WIN, EXPO_MINP = 120, 60
VERBOSE = True          # selftest turns this off after the first build
USE_EXPOSURE = False    # N_ features: off by default (hurt selection in CV); --exposure turns them on


def build_exposure_features(feat: pd.DataFrame, r: pd.Series) -> pd.DataFrame:
    """Stock-specific reaction to today's pre-open signals.
    beta_i,t = Cov(r_i, x) / Var(x) over the 120 days ending at t-1 (both series shifted by one
    row, so day t's r is never used); feature = beta_i,t * x_t, where x_t is known before 09:00."""
    sig = {k: v for k, v in EXPOSURE_SIGNALS.items() if v in feat.columns}
    if not sig:
        return feat
    out = feat.copy()
    order = out.sort_values(["stock", "date"]).index
    g_r = r.reindex(order).groupby(out.loc[order, "stock"])
    r_lag = g_r.shift(1)
    grp = out.loc[order, "stock"]
    new = {}
    # beta to the universe's own intraday mean (generic market beta)
    mkt = r.groupby(out["date"]).transform("mean").reindex(order)
    m_lag = mkt.groupby(grp).shift(1)
    def _beta(x_lag, y_lag):
        xy = (x_lag * y_lag).groupby(grp).rolling(EXPO_WIN, min_periods=EXPO_MINP).mean().droplevel(0)
        mx = x_lag.groupby(grp).rolling(EXPO_WIN, min_periods=EXPO_MINP).mean().droplevel(0)
        my = y_lag.groupby(grp).rolling(EXPO_WIN, min_periods=EXPO_MINP).mean().droplevel(0)
        vx = x_lag.groupby(grp).rolling(EXPO_WIN, min_periods=EXPO_MINP).var(ddof=0).droplevel(0)
        return ((xy - mx * my) / vx.where(vx > 1e-14)).reindex(order)
    new["N_beta_mkt"] = _beta(m_lag, r_lag)
    for k, col in sig.items():
        x = out.loc[order, col].astype(float)
        x_lag = x.groupby(grp).shift(1)
        b = _beta(x_lag, r_lag).clip(-10, 10)
        new[f"N_beta_{k}"] = b
        new[f"N_expo_{k}"] = b * x
    nd = pd.DataFrame(new).reindex(out.index)
    for k in sig:
        e = nd[f"N_expo_{k}"]
        nd[f"N_expo_{k}_rel"] = e - e.groupby(out["date"]).transform("mean")
    nd["N_expo_sum_rel"] = nd[[f"N_expo_{k}_rel" for k in sig]].sum(axis=1, min_count=1)
    return pd.concat([out, nd], axis=1)


def make_dataset(mk, gl, ex=None, target_dates=None, stocks=None):
    if target_dates is not None:
        mk = add_placeholder_rows(mk, stocks if stocks is not None else mk["stock"].unique(), target_dates)
    feat = build_stock_features(mk)
    feat = attach_global(feat, build_global_features(gl))
    lab = mk.sort_values(["stock", "date"]).reset_index(drop=True)
    r = pd.Series((lab["c"] / lab["o"] - 1).values, index=feat.index)
    for e in (ex if isinstance(ex, list) else [ex]):
        feat = attach_extra(feat, e, r)
    feat = feat.copy()
    if USE_EXPOSURE:
        feat = build_exposure_features(feat, r)
    feat["r"] = r.values
    feat["y"] = lab["y"].values if "y" in lab else np.nan
    # float32 halves memory (matters with a few hundred pool stocks); r stays float64
    f64 = [c for c in feat.columns if feat[c].dtype == np.float64 and c not in ("r", "y")]
    feat[f64] = feat[f64].astype(np.float32)
    return feat


def feature_cols(df):
    skip = {"stock", "date", "r", "y", "sigma"}
    return [c for c in df.columns if c not in skip]


# --------------------------------------------------------------------------------------
# Leakage checks
# --------------------------------------------------------------------------------------
def _trunc(ex, T):
    if ex is None:
        return None
    if isinstance(ex, list):
        return [e[e["date"] <= T] for e in ex]
    return ex[ex["date"] <= T]


def leakage_selftest(mk, gl, n_dates=4, seed=0, ex=None):
    """Truncation + perturbation test.
    For a cut-off date T: drop everything after T and replace every value on date T (market and
    global) with random garbage. Features at date T must be identical to the full build.
    If any feature changes, it used same-day or future information."""
    global VERBOSE
    rng = np.random.default_rng(seed)
    full = make_dataset(mk, gl, ex)
    VERBOSE = False
    dates = sorted(full["date"].unique())
    picks = rng.choice(dates[100:], size=n_dates, replace=False)
    fc = feature_cols(full)
    bad = set()
    for T in picks:
        T = pd.Timestamp(T)
        m2 = mk[mk["date"] <= T].copy()
        sel = m2["date"] == T
        for c in RAW_COLS:
            m2.loc[sel, c] = rng.normal(100, 50, sel.sum())
        g2 = gl[gl["date"] <= T].copy()
        gsel = g2["date"] == T
        for c in GLOBAL_COLS:
            g2.loc[gsel, c] = rng.normal(100, 50, gsel.sum())
        part = make_dataset(m2, g2, _trunc(ex, T))
        a = full[full["date"] == T].set_index("stock")[fc].sort_index()
        b = part[part["date"] == T].set_index("stock")[fc].sort_index()
        for c in fc:
            x, y = a[c].to_numpy(float), b[c].to_numpy(float)
            if not np.allclose(x, y, equal_nan=True, rtol=1e-5, atol=1e-9):
                bad.add(c)
    # live-mode check: data strictly before T + empty placeholder rows for T must give the same features
    for T in picks[:2]:
        T = pd.Timestamp(T)
        stocks_T = full.loc[full["date"] == T, "stock"].unique()
        part = make_dataset(mk[mk["date"] < T], gl[gl["date"] < T],
                            _trunc(ex, T), target_dates=[T], stocks=stocks_T)
        a = full[full["date"] == T].set_index("stock")[fc].sort_index()
        b = part[part["date"] == T].set_index("stock")[fc].sort_index()
        for c in fc:
            if not np.allclose(a[c].to_numpy(float), b[c].to_numpy(float), equal_nan=True, rtol=1e-5, atol=1e-9):
                bad.add(c + " (live)")
    VERBOSE = True
    print(f"[selftest] checked {len(fc)} features on {n_dates} cut-off dates + live placeholder mode -> "
          f"{'PASS' if not bad else 'FAIL: ' + str(sorted(bad))}")
    return sorted(bad)


def ic_scan(df, cols, train_mask):
    """Spearman IC of each feature with SAME-DAY r. Real signals are tiny (|IC| < 0.05);
    anything large almost certainly contains same-day information."""
    d = df.loc[train_mask, cols + ["r"]]
    ics = d[cols].rank().corrwith(d["r"].rank()).abs().sort_values(ascending=False)
    warn = ics[ics > IC_WARN]
    drop = ics[ics > IC_DROP]
    if len(warn):
        print("[ic_scan] suspicious features (|IC| with same-day r):")
        print(warn.round(3).to_string())
    return ics, list(drop.index)


# --------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------
import lightgbm as lgb
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge, RidgeCV


# compact market model: a few pre-open signals with a clear story (missing ones are skipped)
MKT_COMPACT = [
    "X_K_pre__tx_night_ret",      # night-session futures move after the Taiwan close
    "X_K_pre__adr_prem_chg_1",    # change of TSM ADR premium
    "X_K_pre__asia_gap_mean",     # Nikkei / KOSPI opening gap today
    "X_K_pre__sox_ret_1",         # SOX last US session
    "G_gspc_ret1",                # S&P 500 last US session
    "G_vix_chg1",                 # VIX change
    "H_mkt_kmid",                 # yesterday's average intraday return of the universe (reversal)
    "X_M_cal__is_settle_day",     # futures settlement day
]


def fit_market(train, test, dcols, target_stocks=None, window_years=None, half_life_days=None):
    """Ridge on one row per day. Target m_t = mean intraday r of the target stocks on day t.
    window_years: only use the last N years of the training period.
    half_life_days: exponential time-decay sample weights (recent days count more)."""
    tgt = train if target_stocks is None else train[train["stock"].isin(target_stocks)]
    m_day = tgt.groupby("date")["r"].mean().dropna()
    if window_years:
        m_day = m_day[m_day.index > m_day.index.max() - pd.DateOffset(years=window_years)]
    Xd = train.groupby("date")[dcols].first().reindex(m_day.index)
    med = Xd.median()
    mu_d, sd_d = Xd.fillna(med).mean(), Xd.fillna(med).std().replace(0, 1)
    Ad = ((Xd.fillna(med) - mu_d) / sd_d).clip(-5, 5).fillna(0)
    w = None
    if half_life_days:
        age = (m_day.index.max() - m_day.index).days.values
        w = np.power(0.5, age / half_life_days)
    mk = RidgeCV(alphas=np.logspace(0, 5, 21)).fit(Ad, m_day.values, sample_weight=w)
    Xt = test.groupby("date")[dcols].first()
    Bt = ((Xt.fillna(med) - mu_d) / sd_d).clip(-5, 5).fillna(0)
    m_hat = pd.Series(mk.predict(Bt), index=Xt.index)
    info = dict(alpha=float(mk.alpha_), n_days=len(m_day), n_feat=len(dcols),
                coef=pd.Series(mk.coef_, index=dcols))
    return m_hat, info


def day_level_cols(df, cols, sample_dates=200):
    """Columns that take a single value per date (market-wide features)."""
    ds = np.sort(df["date"].unique())
    ds = ds[np.linspace(0, len(ds) - 1, min(sample_dates, len(ds))).astype(int)]
    sub = df[df["date"].isin(ds)]
    g = sub.groupby("date")[cols]
    spread = (g.max() - g.min()).abs().fillna(0)
    return [c for c in cols if (spread[c] <= 1e-12).mean() > 0.98]


def _split_inner(train, frac):
    ds = np.sort(train["date"].unique())
    cut = ds[int(len(ds) * (1 - frac))]
    return train["date"] < cut, train["date"] >= cut


def _fit_es(kind, X, y, w, Xv, yv, wv, cfg, seed, objective):
    p = dict(cfg.lgb_params, random_state=seed)
    Model = lgb.LGBMClassifier if kind == "clf" else lgb.LGBMRegressor
    m = Model(objective=objective, **p)
    m.fit(X, y, sample_weight=w, eval_set=[(Xv, yv)],
          eval_sample_weight=[wv] if wv is not None else None,
          callbacks=[lgb.early_stopping(100, verbose=False)])
    best = m.best_iteration_ or p["n_estimators"]
    oof = _pred(m, Xv, kind, best)
    return max(50, int(best * 1.1)), oof


def _refit(kind, X, y, w, cfg, seed, objective, n_est):
    p = dict(cfg.lgb_params, random_state=seed, n_estimators=n_est)
    Model = lgb.LGBMClassifier if kind == "clf" else lgb.LGBMRegressor
    return Model(objective=objective, **p).fit(X, y, sample_weight=w)


def _pred(m, X, kind, n=None):
    if kind == "clf":
        return m.predict_proba(X, num_iteration=n)[:, 1]
    return m.predict(X, num_iteration=n)


def _rank_labels(e, dates, n_bins=5):
    pct = e.groupby(dates).rank(pct=True, method="first")
    return np.minimum((pct * n_bins).astype(int), n_bins - 1)


def _day_z(score, dates):
    s = pd.Series(score, index=dates.index)
    g = s.groupby(dates)
    return ((s - g.transform("mean")) / g.transform("std").replace(0, np.nan)).fillna(0)


def fit_rank_selection(train, test, cols, e, cfg):
    """Two LambdaRank models: 'up' ranks by e (top = strongest), 'down' by -e (top = weakest).
    score = z(up) - z(down) within each day, calibrated to return units with kappa estimated on
    the inner validation slice (out-of-sample), so it can be added to the market forecast."""
    tr = train.sort_values("date")
    e = e.reindex(tr.index)
    inner_tr, inner_va = _split_inner(tr, cfg.inner_valid_frac)
    te_dates = test["date"]
    p = dict(cfg.lgb_params)
    p.pop("n_estimators")
    preds_test, preds_va = [], []
    for sign in (1, -1):
        lab = _rank_labels(sign * e, tr["date"])
        a, b = tr[inner_tr], tr[inner_va]
        ga, gb = a.groupby("date").size().values, b.groupby("date").size().values
        pt, pv = [], []
        for sd in cfg.seeds:
            m = lgb.LGBMRanker(objective="lambdarank", n_estimators=2000, random_state=sd,
                               lambdarank_truncation_level=20, **p)
            m.fit(a[cols], lab[inner_tr], group=ga, eval_set=[(b[cols], lab[inner_va])], eval_group=[gb],
                  eval_at=[10], callbacks=[lgb.early_stopping(100, verbose=False)])
            best = m.best_iteration_ or 200
            pv.append(m.predict(b[cols], num_iteration=best))
            mf = lgb.LGBMRanker(objective="lambdarank", n_estimators=max(50, int(best * 1.1)),
                                random_state=sd, lambdarank_truncation_level=20, **p)
            mf.fit(tr[cols], lab, group=tr.groupby("date").size().values)
            pt.append(mf.predict(test[cols]))
        preds_test.append(np.mean(pt, 0))
        preds_va.append(np.mean(pv, 0))
    va = tr[inner_va]
    zv = _day_z(preds_va[0], va["date"]) - _day_z(preds_va[1], va["date"])
    ev = e[inner_va]
    kappa = float((zv * ev).sum() / ((zv * zv).sum() + 1e-12))
    zt = _day_z(preds_test[0], te_dates) - _day_z(preds_test[1], te_dates)
    return (zt * kappa).values, kappa


def train_predict(train, test, cols, cfg: Cfg, methods=("M1", "M2", "M3", "RIDGE", "MS"),
                  target_stocks=None):
    """Returns DataFrame of mu-like scores per method for test rows (sign = decision)."""
    train = train[train["r"].notna() & train["sigma"].notna()].copy()
    test = test.copy()
    test["sigma"] = test["sigma"].fillna(train["sigma"].median())
    Xtr, Xte = train[cols], test[cols]
    z = (train["r"] / train["sigma"]).clip(-cfg.z_clip, cfg.z_clip)
    up = (train["r"] > 0).astype(int)
    inner_tr, inner_va = _split_inner(train, cfg.inner_valid_frac)
    out = pd.DataFrame(index=test.index)
    info = {}

    def ensemble(kind, yfull, wfull, rows, objective, Xpred):
        """early-stop on the inner (time-ordered) split, refit on all `rows`, average seeds."""
        preds, oof = [], []
        rtr, rva = rows & inner_tr, rows & inner_va
        W = (lambda r: None) if wfull is None else (lambda r: wfull[r])
        m = None
        for s in cfg.seeds:
            n, o = _fit_es(kind, Xtr[rtr], yfull[rtr], W(rtr), Xtr[rva], yfull[rva], W(rva), cfg, s, objective)
            oof.append(o)
            m = _refit(kind, Xtr[rows], yfull[rows], W(rows), cfg, s, objective, n)
            preds.append(_pred(m, Xpred, kind))
            info.setdefault(f"n_estimators_{kind}_{objective}", []).append(n)
        return np.mean(preds, 0), np.mean(oof, 0), m

    allrows = pd.Series(True, index=train.index)

    if "M1" in methods:
        p, _, m = ensemble("reg", z, None, allrows, "huber", Xte)
        out["M1"] = p * test["sigma"].values
        info["M1_importance"] = pd.Series(m.booster_.feature_importance("gain"), index=cols)

    if "M2" in methods:
        q, q_oof, _ = ensemble("clf", up, None, train["r"] != 0, "binary", Xte)
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.01, y_max=0.99)
        va_mask = inner_va & (train["r"] != 0)
        iso.fit(q_oof, up[va_mask])
        qc = iso.predict(q)
        pos, neg = train["r"] > 0, train["r"] < 0
        mup, _, _ = ensemble("reg", z, None, pos, "huber", Xte)
        mun, _, _ = ensemble("reg", z, None, neg, "huber", Xte)
        mup, mun = np.maximum(mup, 0), np.minimum(mun, 0)
        out["M2"] = (qc * mup + (1 - qc) * mun) * test["sigma"].values
        out["M2_q"] = qc
        out["M2_mu_pos"] = mup * test["sigma"].values
        out["M2_mu_neg"] = mun * test["sigma"].values

    if "M3" in methods:
        w = train["r"].abs()
        if cfg.w_clip_q < 1:
            w = w.clip(upper=w.quantile(cfg.w_clip_q))
        w = w / w.mean()
        p, _, _ = ensemble("clf", up, w, train["r"] != 0, "binary", Xte)
        out["M3"] = p - 0.5
        out["M3_prob"] = p

    if "RIDGE" in methods:
        med = Xtr.median()
        mu, sd = Xtr.fillna(med).mean(), Xtr.fillna(med).std().replace(0, 1)
        A = ((Xtr.fillna(med) - mu) / sd).clip(-5, 5)
        B = ((Xte.fillna(med) - mu) / sd).clip(-5, 5)
        rg = Ridge(alpha=1000.0).fit(A, z)
        out["RIDGE"] = rg.predict(B) * test["sigma"].values

    if "SELONLY" in methods and "MS" not in methods:
        e = train["r"] - train.groupby("date")["r"].transform("mean")
        z_sel = (e / train["sigma"]).clip(-cfg.z_clip, cfg.z_clip)
        s, _, msel = ensemble("reg", z_sel, None, allrows, "huber", Xte)
        s = pd.Series(s * test["sigma"].values, index=test.index)
        out["SEL"] = (s - s.groupby(test["date"]).transform("mean")).values
        info["SEL_importance"] = pd.Series(msel.booster_.feature_importance("gain"), index=cols)

    if "MS" in methods:
        # ---------- market models: one row per day ----------
        dcols = day_level_cols(train, cols)
        m_full, fi = fit_market(train, test, dcols, target_stocks)
        ccols = [c for c in MKT_COMPACT if c in dcols]
        m_comp, ci = fit_market(train, test, ccols, target_stocks)
        info.update(MKT_alpha=fi["alpha"], MKT_n_days=fi["n_days"], MKT_features=fi["n_feat"],
                    MKT_coef=fi["coef"], MKTC_alpha=ci["alpha"], MKTC_features=ci["n_feat"],
                    MKTC_coef=ci["coef"])

        # ---------- selection model: cross-sectional excess return ----------
        e = train["r"] - train.groupby("date")["r"].transform("mean")
        z_sel = (e / train["sigma"]).clip(-cfg.z_clip, cfg.z_clip)
        s, _, msel = ensemble("reg", z_sel, None, allrows, "huber", Xte)
        s = pd.Series(s * test["sigma"].values, index=test.index)
        s_med = s - s.groupby(test["date"]).transform("median")   # exact half long / half short
        s = s - s.groupby(test["date"]).transform("mean")         # purely relative within each day
        info["SEL_importance"] = pd.Series(msel.booster_.feature_importance("gain"), index=cols)

        mh = test["date"].map(m_full).values
        mc = test["date"].map(m_comp).values
        out["SEL"] = s.values
        out["SELMED"] = s_med.values
        out["MKT"] = mh
        for lam, nm in ((0.25, "MS25"), (0.5, "MS50"), (1.0, "MS")):
            out[nm] = lam * mh + s.values
        out["MKTC"] = mc
        for lam, nm in ((0.25, "MSC25"), (0.5, "MSC50"), (1.0, "MSC")):
            out[nm] = lam * mc + s.values

        if "RANK" in methods:
            sr, kappa = fit_rank_selection(train, test, cols, e, cfg)
            info["SELR_kappa"] = kappa
            sr = pd.Series(sr, index=test.index)
            sr = sr - sr.groupby(test["date"]).transform("mean")
            out["SELR"] = sr.values
            for lam, nm in ((0.25, "MSR25"), (0.5, "MSR50")):
                out[nm] = lam * mh + sr.values
            out["SELX"] = 0.5 * (s.values + sr.values)          # regression + ranking selection
            out["MSX50"] = 0.5 * mh + out["SELX"].values

    ens = [m for m in ("M1", "M2", "RIDGE") if m in out]
    if ens:   # all three are expected returns in the same units -> plain average, no scaling needed
        out["ENS"] = out[ens].mean(axis=1)
    out["ALL1"] = 1.0
    out["ALL0"] = -1.0
    return out, info


# --------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------
SCORE_METHODS = ["M1", "M2", "M3", "RIDGE", "ENS",
                 "SEL", "SELMED", "MKT", "MS25", "MS50", "MS", "MKTC", "MSC25", "MSC50", "MSC",
                 "SELR", "MSR25", "MSR50", "SELX", "MSX50",
                 "ALL1", "ALL0"]
SHOW = ["AR_bp", "ex0_bp", "ex0_t", "timing_bp", "select_bp", "select_t", "pct_long"]


def evaluate(scores: pd.DataFrame, df: pd.DataFrame):
    """AR as the competition computes it (mean over stocks, then days), plus
    ex0 = AR minus the all-0 baseline and its paired t-stat over days (the model's real edge).
    hit_nz = hit rate on rows with r != 0 (close == open rows score 0 whatever you predict)."""
    d = df.loc[scores.index, ["date", "r"]].join(scores)
    d = d[d["r"].notna()]
    base = (-d["r"]).groupby(d["date"]).mean()
    mkt = d.groupby("date")["r"].transform("mean")             # m_t over the evaluated stocks
    nz = d["r"] != 0
    rows = {}
    for m in SCORE_METHODS:
        if m not in d:
            continue
        p = (d[m] > 0).astype(int)
        R = (2 * p - 1) * d["r"]
        daily = R.groupby(d["date"]).mean()
        diff = daily - base
        sgn = 2 * p - 1
        timing = (sgn * mkt).groupby(d["date"]).mean()            # AR from the market direction
        select = (sgn * (d["r"] - mkt)).groupby(d["date"]).mean() # AR from relative picks
        rows[m] = dict(AR_bp=daily.mean() * 1e4,
                       timing_bp=timing.mean() * 1e4,
                       select_bp=select.mean() * 1e4,
                       select_t=select.mean() / (select.std() + 1e-15) * np.sqrt(len(select)),
                       ex0_bp=diff.mean() * 1e4,
                       ex0_t=diff.mean() / (diff.std() + 1e-15) * np.sqrt(len(diff)),
                       daily_t=daily.mean() / (daily.std() + 1e-12) * np.sqrt(len(daily)),
                       hit_nz=(np.sign(d.loc[nz, "r"]) == (2 * p[nz] - 1)).mean(),
                       pct_long=p.mean(), n_days=len(daily))
    return pd.DataFrame(rows).T


# --------------------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------------------
def prepare(args, target_dates=None, stocks=None):
    global USE_EXPOSURE, MIN_COVERAGE
    USE_EXPOSURE = bool(getattr(args, "exposure", False)) and not getattr(args, "no_exposure", False)
    MIN_COVERAGE = getattr(args, "min_coverage", MIN_COVERAGE)
    mk, gl = load_market(args.data_dir, getattr(args, "pool_dir", None)), load_global(args.data_dir)
    if "y" in mk:
        chk = mk.dropna(subset=["o", "c", "y"])
        agree = ((chk["c"] > chk["o"]).astype(int) == chk["y"]).mean()
        print(f"[data] {mk['stock'].nunique()} stocks, {mk['date'].min().date()} ~ {mk['date'].max().date()}, "
              f"y == 1[close>open] agreement: {agree:.4f}")
    ex = load_extras(getattr(args, "extra_features", None), getattr(args, "extra_groups", None))
    df = make_dataset(mk, gl, ex, target_dates=target_dates, stocks=stocks)
    return mk, gl, df


def choose_cols(df, train_mask, drop_flagged=True):
    cols = feature_cols(df)
    cols = [c for c in cols if df.loc[train_mask, c].notna().mean() > MIN_COVERAGE]
    _, drop = ic_scan(df, cols, train_mask)
    if drop and drop_flagged:
        print(f"[ic_scan] dropping {len(drop)} features with |IC| > {IC_DROP}: {drop}")
        cols = [c for c in cols if c not in drop]
    return cols


def cmd_selftest(args):
    global USE_EXPOSURE
    USE_EXPOSURE = bool(getattr(args, "exposure", False))
    mk, gl = load_market(args.data_dir, args.pool_dir), load_global(args.data_dir)
    ex = load_extras(args.extra_features, args.extra_groups)
    bad = leakage_selftest(mk, gl, ex=ex)
    if bad:
        raise SystemExit(1)


def cmd_cv(args):
    _, _, df = prepare(args)
    sel_imps = []
    target = set(_read_sample(args.sample)["id"]) if os.path.exists(args.sample) else set(df["stock"])
    print(f"[cv] train on all {df['stock'].nunique()} stocks, evaluate on {len(target & set(df['stock']))} target stocks")
    cfg = Cfg(seeds=tuple(int(x) for x in args.seeds.split(",")))
    folds = [("2023-01-01", "2024-01-01"), ("2024-01-01", "2025-01-01"),
             ("2025-01-01", "2026-01-01"), ("2026-01-01", "2026-06-01")]
    start = pd.Timestamp(args.train_start)   # default skips warm-up rows of 60-day windows
    res, all_sc = [], []
    for a, b in folds:
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        tr = (df["date"] >= start) & (df["date"] < a)
        te = (df["date"] >= a) & (df["date"] < b) & df["r"].notna() & df["stock"].isin(target)
        cols = choose_cols(df, tr, not args.keep_flagged)
        sc, info = train_predict(df[tr], df[te], cols, cfg, methods=args.methods.split(","), target_stocks=target)
        print(f"[MKT] {info.get('MKT_features')} day-level features, {info.get('MKT_n_days')} days, "
              f"ridge alpha {info.get('MKT_alpha', float('nan')):.0f} | MKTC {info.get('MKTC_features')} "
              f"features, alpha {info.get('MKTC_alpha', float('nan')):.0f}"
              + (f" | SELR kappa {info['SELR_kappa']:.5f}" if "SELR_kappa" in info else ""))
        ev = evaluate(sc, df)
        ev["fold"] = f"{a.date()}~{b.date()}"
        print(f"\n=== fold {a.date()} ~ {b.date()} | train rows {tr.sum()} test rows {te.sum()} | {len(cols)} features")
        print(ev[SHOW].round(3).to_string())
        res.append(ev)
        all_sc.append(sc)
        if "SEL_importance" in info:
            sel_imps.append(info["SEL_importance"])
    allr = pd.concat(res)
    pooled = evaluate(pd.concat(all_sc), df)   # all fold days together -> one t-stat over ~3.4 years
    print("\n=== walk-forward, all folds pooled (choose the method HERE, not on the Phase-1 period)")
    print(pooled[SHOW + ["n_days"]].round(3).to_string())
    os.makedirs(args.out_dir, exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""
    allr.to_csv(os.path.join(args.out_dir, f"v5_cv_folds{tag}.csv"))
    pooled.to_csv(os.path.join(args.out_dir, f"v5_cv_pooled{tag}.csv"))
    summarize_importance(sel_imps, os.path.join(args.out_dir, f"v5_sel_importance{tag}"))


def cmd_mktcurve(args):
    """Learning curve of the market model only (fast: Ridge on ~1.4k rows).
    Folds 2024 / 2025 / 2026H1 so that 1~3-year windows are always fully available."""
    _, _, df = prepare(args)
    target = set(_read_sample(args.sample)["id"]) if os.path.exists(args.sample) else set(df["stock"])
    folds = [("2024-01-01", "2025-01-01"), ("2025-01-01", "2026-01-01"), ("2026-01-01", "2026-06-01")]
    start = pd.Timestamp(args.train_start)
    settings = ([("window", w, None) for w in (1, 2, 3, None)] +
                [("half-life", None, hl) for hl in (250, 500, 750)])
    rows = []
    for a, b in folds:
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        tr = (df["date"] >= start) & (df["date"] < a)
        te = (df["date"] >= a) & (df["date"] < b) & df["r"].notna() & df["stock"].isin(target)
        cols = choose_cols(df, tr, not args.keep_flagged)
        dcols = day_level_cols(df[tr], cols)
        sets = {"full": dcols, "compact": [c for c in MKT_COMPACT if c in dcols]}
        for fs, fc in sets.items():
            for kind, wy, hl in settings:
                m_hat, info = fit_market(df[tr], df[te], fc, target, window_years=wy, half_life_days=hl)
                sc = pd.DataFrame({"MKT": df.loc[te, "date"].map(m_hat).values,
                                   "ALL0": -1.0}, index=df.index[te])
                label = (f"last {wy}y" if wy else "all years") if kind == "window" else f"half-life {hl}d"
                rows.append(dict(fold=f"{a.date()}", features=f"{fs}({len(fc)})", setting=label,
                                 n_days=info["n_days"], alpha=info["alpha"], scores=sc))
    # pool all folds per (features, setting)
    out = []
    keys = list(dict.fromkeys((r["features"].split("(")[0], r["setting"]) for r in rows))
    for fs, st in keys:
        rs = [r for r in rows if r["features"].startswith(fs) and r["setting"] == st]
        ev = evaluate(pd.concat([r["scores"] for r in rs]), df).loc["MKT"]
        out.append(dict(features=fs, setting=st, train_days_avg=int(np.mean([r["n_days"] for r in rs])),
                        alpha_avg=float(np.mean([r["alpha"] for r in rs])),
                        ex0_bp=ev["ex0_bp"], ex0_t=ev["ex0_t"], pct_long=ev["pct_long"]))
    res = pd.DataFrame(out)
    print("\n=== market-model learning curve (folds 2024, 2025, 2026H1 pooled; target stocks)")
    print(res.round(3).to_string(index=False))
    os.makedirs(args.out_dir, exist_ok=True)
    res.to_csv(os.path.join(args.out_dir, "v5_mktcurve.csv"), index=False)


GROUP_NAMES = {"A": "K棒", "B": "動能", "C": "波動", "D": "量", "E": "籌碼", "F": "技術指標",
               "G": "全域指數", "H": "橫斷面", "I": "日曆", "J": "目標歷史", "N": "個股曝險"}


def feature_group(col: str) -> str:
    if col.startswith("X_"):
        return "X_" + col[2:].split("__")[0]          # X_K_pre, X_L_macro, X_M_cal, ...
    return col.split("_")[0]                          # A, B, ..., J, N


def group_label(g: str) -> str:
    return f"{g} {GROUP_NAMES.get(g, '')}".strip()


def summarize_importance(imps: list, out_path_prefix: str, top=15):
    """Average normalised gain over folds; print top features and group shares."""
    if not imps:
        return
    norm = [i / i.sum() for i in imps if i.sum() > 0]
    imp = pd.concat(norm, axis=1).fillna(0).mean(axis=1).sort_values(ascending=False)
    grp = imp.groupby(imp.index.map(feature_group)).agg(["sum", "count"]).sort_values("sum", ascending=False)
    grp.index = [group_label(g) for g in grp.index]
    grp.columns = ["gain_share", "n_features"]
    print(f"\n=== SEL feature importance (gain share, averaged over {len(norm)} fits)")
    print(imp.head(top).round(4).to_string())
    print("\n--- by group")
    print(grp.round(4).to_string())
    imp.to_csv(out_path_prefix + "_features.csv", header=["gain_share"])
    grp.to_csv(out_path_prefix + "_groups.csv")


def cmd_ablate(args):
    """Selection model only. Drop one feature group at a time; a big drop in select_bp means the
    group carries selection information. Same seeds for every setting -> paired comparison."""
    _, _, df = prepare(args)
    target = set(_read_sample(args.sample)["id"]) if os.path.exists(args.sample) else set(df["stock"])
    cfg = Cfg(seeds=tuple(int(x) for x in args.seeds.split(",")))
    folds = [("2023-01-01", "2024-01-01"), ("2024-01-01", "2025-01-01"),
             ("2025-01-01", "2026-01-01"), ("2026-01-01", "2026-06-01")]
    start = pd.Timestamp(args.train_start)
    per_setting = {}
    for a, b in folds:
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        tr = (df["date"] >= start) & (df["date"] < a)
        te = (df["date"] >= a) & (df["date"] < b) & df["r"].notna() & df["stock"].isin(target)
        cols = choose_cols(df, tr, not args.keep_flagged)
        groups = sorted({feature_group(c) for c in cols})
        settings = [("(none dropped)", cols)] + [(g, [c for c in cols if feature_group(c) != g]) for g in groups]
        print(f"\n[ablate] fold {a.date()}: {len(cols)} features, {len(groups)} groups, seeds {cfg.seeds}")
        for g, cs in settings:
            sc, _ = train_predict(df[tr], df[te], cs, cfg, methods=("SELONLY",))
            per_setting.setdefault(g, []).append(sc)
            ev = evaluate(sc, df).loc["SEL"]
            print(f"   drop {group_label(g):<14} ({len(cols) - len(cs):>3} feats)  "
                  f"select_bp {ev['select_bp']:7.3f}  select_t {ev['select_t']:6.2f}")
    base_sc = per_setting["(none dropped)"]
    base = evaluate(pd.concat(base_sc), df).loc["SEL"]
    base_daily = _daily_select(pd.concat(base_sc), df)
    rows = []
    for g, scs in per_setting.items():
        ev = evaluate(pd.concat(scs), df).loc["SEL"]
        fold_d = [evaluate(x, df).loc["SEL", "select_bp"] - evaluate(y, df).loc["SEL", "select_bp"]
                  for x, y in zip(scs, base_sc)]
        diff = _daily_select(pd.concat(scs), df) - base_daily
        rows.append(dict(dropped=group_label(g),
                         n_dropped=0 if g == "(none dropped)" else
                         sum(feature_group(c) == g for c in feature_cols(df)),
                         select_bp=ev["select_bp"], select_t=ev["select_t"],
                         delta_bp=ev["select_bp"] - base["select_bp"],
                         delta_t=diff.mean() / (diff.std() + 1e-15) * np.sqrt(len(diff)),
                         folds_worse=f"{sum(d < 0 for d in fold_d)}/{len(fold_d)}"))
    res = pd.DataFrame(rows).sort_values("delta_bp")
    print("\n=== selection ablation, folds pooled (delta < 0: dropping the group HURTS -> the group is useful)")
    print("    delta_t = paired t-stat of the daily difference; |delta_t| < 2 is within noise")
    print(res.round(3).to_string(index=False))
    os.makedirs(args.out_dir, exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""
    res.to_csv(os.path.join(args.out_dir, f"v5_ablation{tag}.csv"), index=False)


def _daily_select(scores, df):
    d = df.loc[scores.index, ["date", "r"]].join(scores[["SEL"]])
    d = d[d["r"].notna()]
    m = d.groupby("date")["r"].transform("mean")
    return ((2 * (d["SEL"] > 0).astype(int) - 1) * (d["r"] - m)).groupby(d["date"]).mean()


def _read_sample(path):
    s = pd.read_csv(path, encoding="utf-8-sig", dtype={"id": str})
    s.columns = [c.strip().lstrip("﻿") for c in s.columns]
    s["id"] = s["id"].astype(str)
    return s


def _write_submissions(sample, df, scores, out_dir, tag):
    os.makedirs(out_dir, exist_ok=True)
    d = df.loc[scores.index, ["stock", "date"]].join(scores)
    date_cols = [c for c in sample.columns if c != "id"]
    paths = {}
    for m in ["M1", "M2", "M3", "RIDGE", "ENS", "SEL", "SELMED", "MKT", "MS25", "MS50", "MS",
              "MKTC", "MSC25", "MSC50", "MSC", "SELR", "MSR25", "MSR50", "SELX", "MSX50"]:
        if m not in d:
            continue
        piv = d.assign(p=(d[m] > 0).astype(int)).pivot(index="stock", columns="date", values="p")
        piv.columns = [c.strftime("%Y-%m-%d") for c in piv.columns]
        sub = sample[["id"]].copy()
        filled = piv.reindex(index=sub["id"], columns=date_cols)
        nmiss = int(filled.isna().sum().sum())
        if nmiss:
            print(f"[warn] {m}: {nmiss} missing cells filled with 1")
        sub[date_cols] = filled.fillna(1).astype(int).values
        p = os.path.join(out_dir, f"submission_v5_{m.lower()}{tag}.csv")
        sub.to_csv(p, index=False, encoding="utf-8-sig")
        paths[m] = p
    d.to_csv(os.path.join(out_dir, f"v5_scores{tag}.csv"), index=False)
    return paths


def cmd_phase1(args):
    sample = _read_sample(args.sample)
    tdates = pd.to_datetime([c for c in sample.columns if c != "id"])
    stocks = sample["id"].tolist()
    _, _, df = prepare(args, target_dates=tdates, stocks=stocks)
    cfg = Cfg(seeds=tuple(int(x) for x in args.seeds.split(",")))
    start, t0 = pd.Timestamp(args.train_start), tdates.min()
    test_all = df["date"].isin(tdates) & df["stock"].isin(stocks)

    if args.refit == "once":
        blocks = [(t0, tdates.max() + pd.Timedelta(days=1))]
    else:   # monthly expanding refit = what Phase 2 can do (labels up to t-1 are known)
        months = sorted({(d.year, d.month) for d in tdates})
        blocks = [(pd.Timestamp(y, m, 1), pd.Timestamp(y, m, 1) + pd.offsets.MonthBegin(1)) for y, m in months]

    all_sc, last_info = [], None
    for a, b in blocks:
        tr = (df["date"] >= start) & (df["date"] < a)
        te = test_all & (df["date"] >= a) & (df["date"] < b)
        cols = choose_cols(df, tr, not args.keep_flagged)
        print(f"[phase1] train < {a.date()} ({tr.sum()} rows, {len(cols)} features) -> predict {te.sum()} rows")
        sc, last_info = train_predict(df[tr], df[te], cols, cfg, methods=args.methods.split(","),
                                      target_stocks=set(stocks))
        print(f"[MKT] {last_info.get('MKT_features')} day-level features, {last_info.get('MKT_n_days')} days, "
              f"ridge alpha {last_info.get('MKT_alpha', float('nan')):.0f} | MKTC {last_info.get('MKTC_features')} "
              f"features, alpha {last_info.get('MKTC_alpha', float('nan')):.0f}")
        all_sc.append(sc)
    scores = pd.concat(all_sc)
    tag = "" if args.refit == "once" else "_monthly"
    paths = _write_submissions(sample, df, scores, args.out_dir, tag)

    ev = evaluate(scores, df)
    if len(ev):
        print("\n=== Phase-1 period (labels available locally). REFERENCE ONLY - do not tune on this.")
        print(ev[SHOW + ["n_days"]].round(3).to_string())
        ev.to_csv(os.path.join(args.out_dir, f"v5_phase1_eval{tag}.csv"))
    imp = last_info.get("M1_importance")
    if imp is not None:
        imp.sort_values(ascending=False).to_csv(os.path.join(args.out_dir, f"v5_m1_importance{tag}.csv"))
    if "SEL_importance" in last_info:
        summarize_importance([last_info["SEL_importance"]], os.path.join(args.out_dir, f"v5_sel_importance{tag}"))
    for key, name in (("MKT_coef", "v5_mkt_coef"), ("MKTC_coef", "v5_mktc_coef")):
        coef = last_info.get(key)
        if coef is not None:
            coef.reindex(coef.abs().sort_values(ascending=False).index).to_csv(
                os.path.join(args.out_dir, f"{name}{tag}.csv"))
    print("\nwritten:", json.dumps(paths, indent=1, ensure_ascii=False))


def cmd_live(args):
    """Phase 2: predict one date using data up to the previous trading day."""
    sample = _read_sample(args.sample)
    stocks = sample["id"].tolist()
    T = pd.Timestamp(args.date)
    _, _, df = prepare(args, target_dates=[T], stocks=stocks)
    tr = (df["date"] >= pd.Timestamp(args.train_start)) & (df["date"] < T)
    te = (df["date"] == T) & df["stock"].isin(stocks)
    cols = choose_cols(df, tr, not args.keep_flagged)
    sc, _ = train_predict(df[tr], df[te], cols, Cfg(seeds=tuple(int(x) for x in args.seeds.split(","))), methods=args.methods.split(","),
                          target_stocks=set(stocks))
    d = df.loc[sc.index, ["stock"]].join(sc)
    os.makedirs(args.out_dir, exist_ok=True)
    for m in ["M1", "M2", "M3", "ENS", "MS", "MS50", "MSR50", "MSX50"]:
        if m not in d:
            continue
        res = sample[["id"]].copy()
        res[T.strftime("%Y-%m-%d")] = res["id"].map(d.set_index("stock")[m].gt(0).astype(int)).fillna(1).astype(int)
        res.to_csv(os.path.join(args.out_dir, f"live_{T.date()}_{m.lower()}.csv"), index=False, encoding="utf-8-sig")
    show = [c for c in ["M1", "M2", "M3", "ENS", "MKT", "SEL", "MS50", "SELR", "MSR50", "MSX50"] if c in d]
    print(d[["stock"] + show].round(5).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["selftest", "cv", "phase1", "live", "mktcurve", "ablate"])
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--sample", default="sample_submission.csv")
    ap.add_argument("--extra_features", default=None, help="features_extra.pkl (or csv/parquet) with date, stock, <GROUP>__name columns")
    ap.add_argument("--extra_groups", default=None, help="comma list, e.g. K_pre,L_macro,M_cal (default: all groups in the file)")
    ap.add_argument("--tag", default="", help="suffix for cv output files, e.g. klm")
    ap.add_argument("--exposure", action="store_true", help="add the N_ stock-specific exposure features (off by default)")
    ap.add_argument("--no_exposure", action="store_true", help=argparse.SUPPRESS)   # kept for old commands
    ap.add_argument("--pool_dir", default=None, help="extra stocks (professor CSV format) for training, e.g. data/pool/market")
    ap.add_argument("--train_start", default="2020-04-01", help="first training date (earlier needs pool/extended files)")
    ap.add_argument("--min_coverage", type=float, default=0.01, help="drop features present on fewer training rows")
    ap.add_argument("--seeds", default="0,1,2", help="LightGBM seeds, e.g. 0 for a fast ablation")
    ap.add_argument("--methods", default="M1,M2,M3,RIDGE,MS",
                    help="models to train; MS = all market/selection variants. e.g. --methods MS for a fast run")
    ap.add_argument("--out_dir", default="output_v5")
    ap.add_argument("--refit", choices=["once", "monthly"], default="once")
    ap.add_argument("--date", default=None)
    ap.add_argument("--keep_flagged", action="store_true", help="keep features flagged by the IC leak scan")
    args = ap.parse_args()
    {"selftest": cmd_selftest, "cv": cmd_cv, "phase1": cmd_phase1, "live": cmd_live,
     "mktcurve": cmd_mktcurve, "ablate": cmd_ablate}[args.cmd](args)


if __name__ == "__main__":
    main()
