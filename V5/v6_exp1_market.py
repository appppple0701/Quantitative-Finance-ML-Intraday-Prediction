# -*- coding: utf-8 -*-
"""
V6 實驗 1：只換大盤模型（選股端固定為 V5 的 LightGBM SEL）
==========================================================

  score = lambda * m_hat_t + s_hat_i      (跟 V5 MS 一樣，都是報酬單位)

  選股 s_hat：V5 原本的 SEL（LightGBM Huber，target = (r - 當日平均) / sigma，預測後再去平均）
              -> 所有大盤模型共用同一份 SEL，差異「只」來自大盤端。

  大盤 m_hat（target m_t = 50 檔目標股當天 close/open-1 的平均，一天一筆）：
    V5RIDGE   V5 原本的 RidgeCV（完全呼叫 v5_pipeline.fit_market）  <- 比較基準
    V5RIDGEC  V5 的 compact ridge（8 個盤前特徵）
    PREV      前一日全市場平均日內報酬（H_mkt_kmid）的方向
    以下每個模型都跑兩組特徵：_F = 全部日層級特徵、_C = 精簡盤前特徵（約 21 個）
    RIDGEP    RidgeCV，但用跟 SVM 一樣的前處理（隔離「前處理」與「模型」的效果）
    LOGIT     LogisticRegressionCV 預測 P(m>0) -> 拆解成期望報酬
    LSVR      LinearSVR（epsilon-insensitive）
    RSVR      RBF-kernel SVR
    RSVCW     RBF-kernel SVC，sample_weight = |m|，Platt scaling 校準 -> 拆解成期望報酬

  分類器 -> 報酬單位：m_hat = q * E[m | m>0] + (1-q) * E[m | m<0]（訓練期平均），跟 V5 M2 同一個想法

  前處理（SVM 系列與 RIDGEP）：I_dow -> one-hot、I_month / I_dom -> sin/cos、
    重複的 I_month_last_bd 拿掉、訓練期中位數補值、標準化、clip ±5

  SVM 超參數：只在訓練期內用時間序列 inner split（3 段、往前切）挑，
    挑選標準 = 驗證段的 mean(sign(pred) * m)，也就是比賽的計分方式。網格是事先固定的。

三層評估
  cv  : walk-forward 2023 / 2024 / 2025 / 2026H1（跟 V5 cv 同一組 fold）  <- 主要依據
  p1  : 用 < 2026-06-01 訓練一次，固定預測 6/1 ~ 9/30                    <- 只確認
  p2  : 10/1 ~ --live_end 每日更新：大盤模型每天重訓（< d），
        選股 SEL 預設每週重訓（--sel_refit daily 可改每天）              <- 只確認

用法（放在 phase1_internal 根目錄、跟 v5_pipeline.py 同一層）
  python v6_exp1_market.py --stages cv,p1,p2
  python v6_exp1_market.py --stages cv --seeds 0          # 快速版
輸出：output_v6/exp1_*.csv、exp1_params.json
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_pipeline as v5  # noqa: E402

from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV, RidgeCV  # noqa: E402
from sklearn.model_selection import TimeSeriesSplit  # noqa: E402
from sklearn.svm import SVC, SVR, LinearSVR  # noqa: E402

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

CV_FOLDS = [("2023-01-01", "2024-01-01"), ("2024-01-01", "2025-01-01"),
            ("2025-01-01", "2026-01-01"), ("2026-01-01", "2026-06-01")]
P1_RANGE = ("2026-06-01", "2026-10-01")
LAMS = (0.25, 0.5, 1.0)
REF_MS = "MS50:V5RIDGE"     # V5 現行版本
REF_MKT = "MKT:V5RIDGE"

# 精簡版大盤特徵：盤前訊號 + 少數美股 / VIX / 昨日市場（不存在的會自動略過）
COMPACT = [
    "X_K_pre__tx_night_ret", "X_K_pre__tx_night_absret", "X_K_pre__tx_night_range",
    "X_K_pre__n225_gap", "X_K_pre__ks11_gap", "X_K_pre__asia_gap_mean",
    "X_K_pre__sox_ret_1", "X_K_pre__sox_ret_5", "X_K_pre__sox_rel_ixic_1",
    "X_K_pre__tsm_ret_1", "X_K_pre__adr_prem", "X_K_pre__adr_prem_chg_1", "X_K_pre__adr_prem_z20",
    "G_gspc_ret1", "G_ixic_ret1", "G_vix", "G_vix_chg1",
    "H_mkt_kmid", "H_mkt_ret1",
    "X_M_cal__is_settle_day", "X_M_cal__bdays_to_settle",
]


# --------------------------------------------------------------------------------------
# 前處理
# --------------------------------------------------------------------------------------
class DayPrep:
    """日層級特徵 -> SVM 可用的矩陣。所有統計量只用訓練期。"""

    @staticmethod
    def _expand(X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        if "I_month_last_bd" in X and "X_M_cal__is_month_last_bd" in X:
            X = X.drop(columns="I_month_last_bd")
        if "I_dow" in X:
            dow = X.pop("I_dow")
            for k in range(5):
                X[f"I_dow_{k}"] = (dow == k).astype(float).where(dow.notna())
        if "I_month" in X:
            mo = X.pop("I_month").astype(float)
            X["I_month_sin"], X["I_month_cos"] = np.sin(2 * np.pi * mo / 12), np.cos(2 * np.pi * mo / 12)
        if "I_dom" in X:
            dm = X.pop("I_dom").astype(float)
            X["I_dom_sin"], X["I_dom_cos"] = np.sin(2 * np.pi * dm / 31), np.cos(2 * np.pi * dm / 31)
        return X.astype(float)

    def fit(self, X):
        X = self._expand(X)
        self.cols = list(X.columns)
        self.med = X.median().fillna(0)
        Xf = X.fillna(self.med)
        self.mu, self.sd = Xf.mean(), Xf.std().replace(0, 1).fillna(1)
        return self

    def transform(self, X):
        X = self._expand(X).reindex(columns=self.cols)
        return ((X.fillna(self.med) - self.mu) / self.sd).clip(-5, 5).fillna(0).to_numpy(float)


# --------------------------------------------------------------------------------------
# 大盤模型
# --------------------------------------------------------------------------------------
def _splits(n, k=3):
    ts = max(60, n // 8)
    while k > 1 and n < ts * (k + 1):
        k -= 1
    return list(TimeSeriesSplit(n_splits=k, test_size=ts).split(np.arange(n)))


def _timing(pred, m):
    return float(np.mean(np.where(pred > 0, 1.0, -1.0) * m))


def _tune(fit_pred, grid, n, m):
    """在訓練期內往前切 3 段，挑 mean(sign(pred)*m) 最高的參數；平手取網格中較前（較簡單）的。"""
    sp = _splits(n)
    best, best_s = grid[0], -np.inf
    for p in grid:
        s = np.mean([_timing(fit_pred(p, tr, va), m[va]) for tr, va in sp])
        if s > best_s + 1e-12:
            best, best_s = p, s
    return best, best_s


def _decompose(q, m):
    mu_p, mu_n = m[m > 0].mean(), m[m < 0].mean()
    return q * mu_p + (1 - q) * mu_n


def _gamma0(A):
    v = A.var()
    return 1.0 / (A.shape[1] * v) if v > 0 else 1.0


def mdl_ridgep(A, m, B):
    rg = RidgeCV(alphas=np.logspace(0, 5, 21)).fit(A, m)
    return rg.predict(B), dict(alpha=float(rg.alpha_))


def mdl_logit(A, m, B):
    y = (m > 0).astype(int)
    lr = LogisticRegressionCV(Cs=np.logspace(-4, 1, 11), cv=TimeSeriesSplit(3),
                              scoring="neg_log_loss", max_iter=5000).fit(A, y)
    q = lr.predict_proba(B)[:, 1]
    return _decompose(q, m), dict(C=float(lr.C_[0]))


def mdl_lsvr(A, m, B):
    sd = m.std()
    y = m / sd
    grid = [dict(C=c, epsilon=e) for c in (0.001, 0.01, 0.1, 1.0) for e in (0.0, 0.25, 0.5)]

    def mk(p):
        return LinearSVR(C=p["C"], epsilon=p["epsilon"], dual=True, max_iter=20000, random_state=0)

    p, s = _tune(lambda p, tr, va: mk(p).fit(A[tr], y[tr]).predict(A[va]), grid, len(y), m)
    return mk(p).fit(A, y).predict(B) * sd, dict(p, inner_bp=s * 1e4)


def mdl_rsvr(A, m, B):
    sd = m.std()
    y = m / sd
    g0 = _gamma0(A)
    grid = [dict(C=c, gm=g, epsilon=e) for c in (0.1, 1.0, 10.0) for g in (0.25, 1.0) for e in (0.25, 0.5)]

    def mk(p):
        return SVR(kernel="rbf", C=p["C"], gamma=g0 * p["gm"], epsilon=p["epsilon"])

    p, s = _tune(lambda p, tr, va: mk(p).fit(A[tr], y[tr]).predict(A[va]), grid, len(y), m)
    return mk(p).fit(A, y).predict(B) * sd, dict(p, inner_bp=s * 1e4)


def mdl_rsvcw(A, m, B):
    y = (m > 0).astype(int)
    w = np.abs(m) / np.abs(m).mean()
    g0 = _gamma0(A)
    grid = [dict(C=c, gm=g) for c in (0.1, 1.0, 10.0) for g in (0.25, 1.0)]

    def mk(p):
        return SVC(kernel="rbf", C=p["C"], gamma=g0 * p["gm"])

    p, s = _tune(lambda p, tr, va: mk(p).fit(A[tr], y[tr], sample_weight=w[tr]).decision_function(A[va]),
                 grid, len(y), m)
    # Platt scaling：前 85% 訓練、後 15% 校準（時間順序），再用全部資料重訓 SVC
    cut = int(len(y) * 0.85)
    dv = mk(p).fit(A[:cut], y[:cut], sample_weight=w[:cut]).decision_function(A[cut:])
    dt = mk(p).fit(A, y, sample_weight=w).decision_function(B)
    if len(np.unique(y[cut:])) < 2:
        q = 1 / (1 + np.exp(-dt))
    else:
        cal = LogisticRegression(C=1e4).fit(dv.reshape(-1, 1), y[cut:])
        q = cal.predict_proba(dt.reshape(-1, 1))[:, 1]
    return _decompose(q, m), dict(p, inner_bp=s * 1e4)


MODELS = {"RIDGEP": mdl_ridgep, "LOGIT": mdl_logit, "LSVR": mdl_lsvr, "RSVR": mdl_rsvr, "RSVCW": mdl_rsvcw}


def market_block(train, test, dcols, target):
    """一個訓練 / 測試切分 -> 每個大盤模型的 m_hat（index = 測試日期）。"""
    tgt = train[train["stock"].isin(target)]
    m_day = tgt.groupby("date")["r"].mean().dropna()
    Xd = train.groupby("date")[dcols].first().reindex(m_day.index)
    Xt = test.groupby("date")[dcols].first()
    m = m_day.to_numpy(float)
    out, params = {}, {}

    out["V5RIDGE"], _ = v5.fit_market(train, test, dcols, target)
    ccols_v5 = [c for c in v5.MKT_COMPACT if c in dcols]
    out["V5RIDGEC"], _ = v5.fit_market(train, test, ccols_v5, target)
    if "H_mkt_kmid" in Xt:
        out["PREV"] = Xt["H_mkt_kmid"].astype(float).fillna(0)

    featsets = {"F": list(dcols), "C": [c for c in COMPACT if c in dcols]}
    for fs, fcols in featsets.items():
        if not fcols:
            continue
        prep = DayPrep().fit(Xd[fcols])
        A, B = prep.transform(Xd[fcols]), prep.transform(Xt[fcols])
        for name, fn in MODELS.items():
            pred, p = fn(A, m, B)
            out[f"{name}_{fs}"] = pd.Series(pred, index=Xt.index)
            params[f"{name}_{fs}"] = dict(p, n_feat=A.shape[1])
    params["_n_days"] = len(m)
    return pd.DataFrame(out), params


# --------------------------------------------------------------------------------------
# 選股（V5 SEL，原封不動）與合併
# --------------------------------------------------------------------------------------
def sel_scores(train, test, cols, cfg):
    sc, _ = v5.train_predict(train, test, cols, cfg, methods=("SELONLY",))
    return sc["SEL"]


def assemble(test, sel, mkt):
    sc = pd.DataFrame(index=test.index)
    sc["SEL"] = sel.reindex(test.index).values
    dates = test["date"]
    for k in mkt.columns:
        mh = dates.map(mkt[k]).to_numpy(float)
        sc[f"MKT:{k}"] = mh
        for lam in LAMS:
            sc[f"MS{int(lam * 100)}:{k}"] = lam * mh + sc["SEL"].values
    sc["ALL1"], sc["ALL0"] = 1.0, -1.0
    return sc


# --------------------------------------------------------------------------------------
# 評估
# --------------------------------------------------------------------------------------
def _t(x):
    sd = x.std()
    return float(x.mean() / sd * np.sqrt(len(x))) if sd > 0 and len(x) > 1 else 0.0


def evaluate(sc, df):
    """跟 v5_pipeline.evaluate 同樣的定義，另外加上「每天跟 V5 的差」的成對 t。
    MKT:* 欄位跟 MKT:V5RIDGE 比（純大盤品質），其他欄位跟 MS50:V5RIDGE（V5 現行版）比。"""
    d = df.loc[sc.index, ["date", "r"]].join(sc)
    d = d[d["r"].notna()]
    dt = d["date"]
    r = d["r"].to_numpy(float)
    mkt = d.groupby("date")["r"].transform("mean").to_numpy(float)
    base = pd.Series(-r, index=d.index).groupby(dt).mean()

    def sgn(col):
        return np.where(d[col].to_numpy(float) > 0, 1.0, -1.0)

    def daily(s):
        return pd.Series(s * r, index=d.index).groupby(dt).mean()

    ref = {k: daily(sgn(k)) for k in (REF_MS, REF_MKT) if k in d}
    rows = {}
    for c in sc.columns:
        s = sgn(c)
        dly = daily(s)
        diff = dly - base
        rk = REF_MKT if c.startswith("MKT:") else REF_MS
        vs = dly - ref[rk] if rk in ref else dly * 0
        rows[c] = dict(
            AR_bp=dly.mean() * 1e4, ex0_bp=diff.mean() * 1e4, ex0_t=_t(diff),
            timing_bp=pd.Series(s * mkt, index=d.index).groupby(dt).mean().mean() * 1e4,
            select_bp=pd.Series(s * (r - mkt), index=d.index).groupby(dt).mean().mean() * 1e4,
            vsV5_bp=vs.mean() * 1e4, vsV5_t=_t(vs), pct_long=(s > 0).mean(), n_days=len(dly))
    return pd.DataFrame(rows).T


def market_names(cols):
    return list(dict.fromkeys(c.split(":", 1)[1] for c in cols if c.startswith("MKT:")))


def show(ev, title):
    names = market_names(ev.index)
    t = pd.DataFrame({
        "MKT_ex0": [ev.loc[f"MKT:{k}", "ex0_bp"] for k in names],
        "MKT_vsV5": [ev.loc[f"MKT:{k}", "vsV5_bp"] for k in names],
        "MS50_ex0": [ev.loc[f"MS50:{k}", "ex0_bp"] for k in names],
        "MS50_t": [ev.loc[f"MS50:{k}", "ex0_t"] for k in names],
        "MS50_vsV5": [ev.loc[f"MS50:{k}", "vsV5_bp"] for k in names],
        "MS50_vsV5_t": [ev.loc[f"MS50:{k}", "vsV5_t"] for k in names],
        "pct_long": [ev.loc[f"MS50:{k}", "pct_long"] for k in names],
    }, index=names)
    print(f"\n=== {title}  ({int(ev['n_days'].iloc[0])} 天) | SEL 單獨 ex0 {ev.loc['SEL', 'ex0_bp']:.2f} bp "
          f"| 全1 AR {ev.loc['ALL1', 'AR_bp']:.2f} bp")
    print(t.round(2).to_string())


def summarize(cv_pooled, cv_folds, p1, p2):
    rows = []
    for k in market_names(cv_pooled.index):
        ms = f"MS50:{k}"
        r = dict(model=k,
                 CV_MKT_ex0=cv_pooled.loc[f"MKT:{k}", "ex0_bp"],
                 CV_MKT_vsV5_t=cv_pooled.loc[f"MKT:{k}", "vsV5_t"],
                 CV_MS50_ex0=cv_pooled.loc[ms, "ex0_bp"], CV_MS50_t=cv_pooled.loc[ms, "ex0_t"],
                 CV_vsV5_bp=cv_pooled.loc[ms, "vsV5_bp"], CV_vsV5_t=cv_pooled.loc[ms, "vsV5_t"],
                 folds_better=f"{sum(f.loc[ms, 'vsV5_bp'] > 0 for f in cv_folds)}/{len(cv_folds)}",
                 best_lam=max(LAMS, key=lambda l: cv_pooled.loc[f"MS{int(l * 100)}:{k}", "ex0_bp"]))
        r["CV_bestlam_ex0"] = cv_pooled.loc[f"MS{int(r['best_lam'] * 100)}:{k}", "ex0_bp"]
        for nm, ev in (("P1", p1), ("P2", p2)):
            if ev is not None and ms in ev.index:
                r[f"{nm}_vsV5_bp"], r[f"{nm}_vsV5_t"] = ev.loc[ms, "vsV5_bp"], ev.loc[ms, "vsV5_t"]
        nb = int(r["folds_better"].split("/")[0])
        r["flag"] = "候選" if (r["CV_vsV5_t"] >= 2 and nb >= 3) else ""
        rows.append(r)
    return pd.DataFrame(rows).set_index("model").sort_values("CV_vsV5_t", ascending=False)


# --------------------------------------------------------------------------------------
# 三個階段
# --------------------------------------------------------------------------------------
def _quiet():
    return contextlib.redirect_stdout(io.StringIO())


def stage_cv(df, args, cfg, target, start, params):
    folds_ev, all_sc = [], []
    for a, b in CV_FOLDS:
        t0 = time.time()
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        tr = (df["date"] >= start) & (df["date"] < a)
        te = (df["date"] >= a) & (df["date"] < b) & df["r"].notna() & df["stock"].isin(target)
        if te.sum() == 0:
            continue
        cols = v5.choose_cols(df, tr, not args.keep_flagged)
        dcols = v5.day_level_cols(df[tr], cols)
        sel = sel_scores(df[tr], df[te], cols, cfg)
        mkt, p = market_block(df[tr], df[te], dcols, target)
        params[f"cv_{a.date()}"] = p
        sc = assemble(df[te], sel, mkt)
        ev = evaluate(sc, df)
        ev["fold"] = f"{a.date()}~{b.date()}"
        folds_ev.append(ev)
        all_sc.append(sc)
        show(ev, f"CV fold {a.date()} ~ {b.date()} | {len(cols)} 特徵 / 大盤 {len(dcols)} 個 | {time.time() - t0:.0f}s")
    pooled = evaluate(pd.concat(all_sc), df)
    show(pooled, "CV 四個 fold 合併（主要依據）")
    return pooled, folds_ev, pd.concat(all_sc)


def stage_p1(df, args, cfg, target, start, params):
    a, b = map(pd.Timestamp, P1_RANGE)
    tr = (df["date"] >= start) & (df["date"] < a)
    te = (df["date"] >= a) & (df["date"] < b) & df["r"].notna() & df["stock"].isin(target)
    if te.sum() == 0:
        print("[p1] 沒有 6/1~9/30 的資料，略過")
        return None, None
    with _quiet():
        cols = v5.choose_cols(df, tr, not args.keep_flagged)
    dcols = v5.day_level_cols(df[tr], cols)
    sel = sel_scores(df[tr], df[te], cols, cfg)
    mkt, p = market_block(df[tr], df[te], dcols, target)
    params["p1"] = p
    sc = assemble(df[te], sel, mkt)
    ev = evaluate(sc, df)
    show(ev, "Phase 1 固定測試 6/1 ~ 9/30（只確認，不調參）")
    return ev, sc


def stage_p2(df, args, cfg, target, start, params):
    lo = pd.Timestamp(args.live_start)
    hi = pd.Timestamp(args.live_end) if args.live_end else df.loc[df["r"].notna(), "date"].max()
    ok = (df["date"] >= lo) & (df["date"] <= hi) & df["r"].notna() & df["stock"].isin(target)
    days = sorted(df.loc[ok, "date"].unique())
    if not days:
        print("[p2] 沒有可評分的日期，略過")
        return None, None
    print(f"\n[p2] 每日更新 {pd.Timestamp(days[0]).date()} ~ {pd.Timestamp(days[-1]).date()}，共 {len(days)} 天"
          f"（大盤每天重訓，選股 {args.sel_refit} 重訓）")
    if args.sel_refit == "daily":
        blocks = [[d] for d in days]
    else:
        wk = pd.Series(days).map(lambda d: d - pd.Timedelta(days=pd.Timestamp(d).weekday()))
        blocks = [list(g) for _, g in pd.Series(days).groupby(wk.values)]
    out = []
    for blk in blocks:
        b0 = pd.Timestamp(blk[0])
        tr_s = (df["date"] >= start) & (df["date"] < b0)
        te_b = ok & df["date"].isin(blk)
        with _quiet():
            cols = v5.choose_cols(df, tr_s, not args.keep_flagged)
            sel = sel_scores(df[tr_s], df[te_b], cols, cfg)
        dcols = v5.day_level_cols(df[tr_s], cols)
        for d in blk:
            d = pd.Timestamp(d)
            tr = (df["date"] >= start) & (df["date"] < d)
            te = te_b & (df["date"] == d)
            mkt, p = market_block(df[tr], df[te], dcols, target)
            params[f"p2_{d.date()}"] = p
            sc = assemble(df[te], sel, mkt)
            out.append(sc)
            m_true = df.loc[te, "r"].mean()
            print(f"  {d.date()}  實際 m {m_true * 1e4:+7.1f} bp | V5RIDGE {mkt['V5RIDGE'].iloc[0] * 1e4:+6.1f}"
                  f" | RSVR_F {mkt['RSVR_F'].iloc[0] * 1e4:+6.1f} | RSVR_C {mkt['RSVR_C'].iloc[0] * 1e4:+6.1f}")
    sc = pd.concat(out)
    ev = evaluate(sc, df)
    show(ev, "Phase 2 每日更新（只確認，不調參）")
    return ev, sc


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="cv,p1,p2")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--sample", default="sample_submission.csv")
    ap.add_argument("--extra_features", default="features_extra_daily.pkl,features_crawl.pkl")
    ap.add_argument("--extra_groups", default="K_pre,L_macro,M_cal,T1_chip,K_pre_stk")
    ap.add_argument("--pool_dir", default=None)
    ap.add_argument("--train_start", default="2020-04-01")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--min_coverage", type=float, default=0.01)
    ap.add_argument("--keep_flagged", action="store_true")
    ap.add_argument("--live_start", default="2026-10-01")
    ap.add_argument("--live_end", default=None, help="預設 = 資料中最後一個有標籤的日期")
    ap.add_argument("--sel_refit", choices=["weekly", "daily"], default="weekly")
    ap.add_argument("--out_dir", default="output_v6")
    args = ap.parse_args()
    args.exposure = False
    t0 = time.time()

    _, _, df = v5.prepare(args)
    v5.VERBOSE = False
    target = set(v5._read_sample(args.sample)["id"].astype(str))
    cfg = v5.Cfg(seeds=tuple(int(x) for x in args.seeds.split(",")))
    start = pd.Timestamp(args.train_start)
    stages = [s.strip() for s in args.stages.split(",")]
    os.makedirs(args.out_dir, exist_ok=True)
    params = {}

    def save_scores(sc, name):
        keep = ["SEL"] + [c for c in sc.columns if c.startswith(("MKT:", "MS50:"))]
        df.loc[sc.index, ["stock", "date", "r"]].join(sc[keep]).to_csv(
            os.path.join(args.out_dir, f"exp1_{name}_scores.csv"), index=False, encoding="utf-8-sig")

    cv_pooled = cv_folds = p1 = p2 = None
    if "cv" in stages:
        cv_pooled, cv_folds, sc = stage_cv(df, args, cfg, target, start, params)
        pd.concat(cv_folds).to_csv(os.path.join(args.out_dir, "exp1_cv_folds.csv"), encoding="utf-8-sig")
        cv_pooled.to_csv(os.path.join(args.out_dir, "exp1_cv_pooled.csv"), encoding="utf-8-sig")
        save_scores(sc, "cv")
    if "p1" in stages:
        p1, sc = stage_p1(df, args, cfg, target, start, params)
        if p1 is not None:
            p1.to_csv(os.path.join(args.out_dir, "exp1_p1.csv"), encoding="utf-8-sig")
            save_scores(sc, "p1")
    if "p2" in stages:
        p2, sc = stage_p2(df, args, cfg, target, start, params)
        if p2 is not None:
            p2.to_csv(os.path.join(args.out_dir, "exp1_p2.csv"), encoding="utf-8-sig")
            save_scores(sc, "p2")

    with open(os.path.join(args.out_dir, "exp1_params.json"), "w", encoding="utf-8") as f:
        json.dump(_jsonable(params), f, ensure_ascii=False, indent=1)

    if cv_pooled is not None:
        summ = summarize(cv_pooled, cv_folds, p1, p2)
        summ.to_csv(os.path.join(args.out_dir, "exp1_summary.csv"), encoding="utf-8-sig")
        print("\n" + "=" * 100)
        print("總表（依 CV_vsV5_t 排序；V5RIDGE = 現行 V5，其 vsV5 恆為 0）")
        print("  CV_MKT_*   : 只用大盤方向（50 檔同向）→ 純粹比較大盤模型本身")
        print("  CV_MS50_*  : λ=0.5 + V5 SEL（事先固定的主要比較）；best_lam 只供參考")
        print("  判定：CV_vsV5_t ≥ 2 且 folds_better ≥ 3/4 → 候選；再看 P1/P2_vsV5_bp 不要明顯為負")
        print("=" * 100)
        print(summ.round(2).to_string())
    print(f"\n完成，{time.time() - t0:.0f}s，輸出在 {args.out_dir}/")


if __name__ == "__main__":
    main()
