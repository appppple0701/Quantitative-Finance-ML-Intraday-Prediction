# -*- coding: utf-8 -*-
"""
v5_daily.py - V5 (MS50) prediction for ONE trading day, common team interface
=============================================================================

  python v5_daily.py --data_dir data --date 2026-10-28 --out upload_v5_2026-10-28.csv

Contract (same for every model in replay.py):
  --data_dir  competition layout: <data_dir>/fin_pred_data/{market,global}, <data_dir>/live_data/{market,global}
  --date      the day to predict (t)
  --out       upload-format CSV: id,<t>  (0/1)

Leak safety: every market / global row dated >= t is dropped HERE, even if the folder contains it, so
the same command is safe for live use (morning of t) and for replaying past days.
Extra feature files are cut at <= t: V5 only uses day-t values of groups that are known before 09:00
(K_pre, L_macro, M_cal, K_pre_stk) and lags everything else by one day.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_pipeline as v5  # noqa: E402

DEFAULT_EXTRAS = "features_extra_daily.pkl,features_crawl.pkl"
FALLBACK_EXTRA = "features_extra.pkl"
DEFAULT_GROUPS = "K_pre,L_macro,M_cal,T1_chip,K_pre_stk"
CHECK_GROUPS = {"K_pre": 0.9, "T1_chip": 0.5, "K_pre_stk": 0.2}   # min share of target rows with values


def resolve_extras(paths: str) -> str:
    out = []
    for p in [x.strip() for x in paths.split(",") if x.strip()]:
        if os.path.exists(p):
            out.append(p)
        elif os.path.basename(p) == "features_extra_daily.pkl" and os.path.exists(FALLBACK_EXTRA):
            print(f"[v5] {p} not found - using {FALLBACK_EXTRA} (run daily_update.py to refresh K/L/M)")
            out.append(FALLBACK_EXTRA)
        else:
            print(f"[v5] !! extra feature file {p} not found - its features will be missing")
    return ",".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--date", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sample", default="sample_submission.csv", help="any upload-format CSV: only the id column is used")
    ap.add_argument("--extra_features", default=DEFAULT_EXTRAS)
    ap.add_argument("--extra_groups", default=DEFAULT_GROUPS)
    ap.add_argument("--lam", type=float, default=0.5, help="weight of the market model (MS50 = 0.5)")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--train_start", default="2020-04-01")
    ap.add_argument("--scores_out", default=None, help="optional CSV with MKT / SEL / score per stock")
    a = ap.parse_args()
    t0 = time.time()
    T = pd.Timestamp(a.date)
    v5.VERBOSE = False

    sample = v5._read_sample(a.sample)
    stocks = sample["id"].astype(str).tolist()

    mk = v5.load_market(a.data_dir)
    gl = v5.load_global(a.data_dir)
    n_future = int((mk["date"] >= T).sum())
    mk, gl = mk[mk["date"] < T].copy(), gl[gl["date"] < T].copy()
    last = mk["date"].max()
    print(f"[v5] predict {T.date()} | market data used up to {last.date()}"
          + (f" | {n_future} rows dated >= {T.date()} ignored" if n_future else ""))
    if (T - last).days > 5:
        print(f"[v5] !! the last market date is {(T - last).days} days before {T.date()} - is live_data up to date?")

    ex = v5.load_extras(resolve_extras(a.extra_features), a.extra_groups)
    ex = [e[e["date"] <= T].copy() for e in ex]

    df = v5.make_dataset(mk, gl, ex, target_dates=[T], stocks=stocks)
    tr = (df["date"] >= pd.Timestamp(a.train_start)) & (df["date"] < T)
    te = (df["date"] == T) & df["stock"].isin(stocks)

    # are today's pre-open / chip features really there?
    for g, need in CHECK_GROUPS.items():
        cols = [c for c in df.columns if c.startswith(f"X_{g}__")]
        if not cols:
            continue
        share = df.loc[te, cols].notna().any(axis=1).mean()
        flag = "" if share >= need else "   <-- !! missing for the prediction day (data not updated?)"
        print(f"[v5] {g:<10} available for {share:.0%} of target stocks on {T.date()}{flag}")

    cols = v5.choose_cols(df, tr)
    cfg = v5.Cfg(seeds=tuple(int(x) for x in a.seeds.split(",")))
    sc, info = v5.train_predict(df[tr], df[te], cols, cfg, methods=("MS",), target_stocks=set(stocks))
    score = a.lam * sc["MKT"] + sc["SEL"]
    d = df.loc[sc.index, ["stock"]].assign(MKT=sc["MKT"].values, SEL=sc["SEL"].values, score=score.values)
    pred = d.set_index("stock")["score"].gt(0).astype(int)

    res = sample[["id"]].copy()
    res[T.strftime("%Y-%m-%d")] = res["id"].astype(str).map(pred)
    miss = int(res.iloc[:, 1].isna().sum())
    if miss:
        print(f"[v5] !! {miss} stocks had no prediction - filled with 1")
    res.iloc[:, 1] = res.iloc[:, 1].fillna(1).astype(int)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    res.to_csv(a.out, index=False, encoding="utf-8-sig")
    if a.scores_out:
        d.to_csv(a.scores_out, index=False, encoding="utf-8-sig")
    m = float(sc["MKT"].iloc[0]) if len(sc) else float("nan")
    print(f"[v5] market forecast {m * 1e4:+.1f} bp | long {pred.mean():.0%} of {len(pred)} stocks | "
          f"{len(cols)} features | {time.time() - t0:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
