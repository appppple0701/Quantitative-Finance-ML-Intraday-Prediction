# -*- coding: utf-8 -*-
"""
daily_update.py - bring every data source up to date before predicting day T
=============================================================================

  python daily_update.py --date 2026-10-28                      # full morning update
  python daily_update.py --date 2026-10-28 --skip crawl,yf      # e.g. evening run without Yahoo

Steps (each one can be skipped with --skip):
  sync    merge the professor's download (data/data/{market,global}) into data/live_data/...
          (the download holds 9/1 ~ newest; rows are merged by date, a backup is kept)
  extras  run extra_data.py (night session, Nikkei/KOSPI open, SOX, TSM, FX ...) and rebuild the
          day-level K_pre / L_macro / M_cal table -> features_extra_daily.pkl
          (needs Nikkei/KOSPI opening prices: run after 08:05 on day T)
  crawl   recent chips (margin, SBL, day trading) and TWSE quotes (published after 21:00 on T-1)
  yf      ADRs and US sector ETFs (US close of T-1, available around 05:00 on T)
  build   twbuild.py parse (only the refreshed sources) + features --add_dates T
  check   is every input really there for day T?   (always runs)

Then:  python v5_daily.py --date T --out upload_v5_T.csv   /   python v3_daily.py ...
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
import sys
import time

import pandas as pd


def comp_files(data_dir, pattern):
    """Market files of the competition layout only (fin_pred_data + live_data), never data/data/ downloads."""
    out = []
    for sub in ("fin_pred_data", "live_data"):
        out += glob.glob(os.path.join(data_dir, sub, "market", pattern))
    return out

HERE = os.path.dirname(os.path.abspath(__file__))
CRAWL_SOURCES = ["twse_margin", "tpex_margin", "twse_sbl", "tpex_sbl", "twse_daytrade", "tpex_daytrade",
                 "twse_quotes"]
EXTRA_OUT = "features_extra_daily.pkl"


def run(cmd, what):
    print(f"\n[{what}] $ {' '.join(cmd)}")
    t0 = time.time()
    rc = subprocess.run(cmd).returncode
    print(f"[{what}] {'done' if rc == 0 else 'FAILED (exit ' + str(rc) + ')'} in {time.time() - t0:.0f}s")
    return rc == 0


# --------------------------------------------------------------------------------------
def step_sync(a):
    src_root = a.download_dir
    dst_root = os.path.join(a.data_dir, "live_data")
    if not os.path.isdir(src_root):
        print(f"[sync] {src_root} not found - download today's files from the course site first")
        return False
    stamp = time.strftime("%Y%m%d_%H%M%S")
    bdir = os.path.join(a.data_dir, "backup")
    if os.path.isdir(dst_root):
        shutil.copytree(dst_root, os.path.join(bdir, f"live_data_{stamp}"))
        olds = sorted(glob.glob(os.path.join(bdir, "live_data_*")))
        for o in olds[:-5]:                               # keep the 5 newest backups
            shutil.rmtree(o, ignore_errors=True)
    last = {}
    for kind in ("market", "global"):
        files = glob.glob(os.path.join(src_root, kind, "*.csv"))
        os.makedirs(os.path.join(dst_root, kind), exist_ok=True)
        for f in files:
            new = pd.read_csv(f, encoding="utf-8-sig", dtype=str)
            dst = os.path.join(dst_root, kind, os.path.basename(f))
            if os.path.exists(dst):
                old = pd.read_csv(dst, encoding="utf-8-sig", dtype=str)
                if list(old.columns) != list(new.columns):
                    print(f"[sync] !! {kind}/{os.path.basename(f)}: columns differ from the stored file - "
                          f"new columns used, please check")
                merged = pd.concat([old, new], ignore_index=True)
            else:
                merged = new
            merged["_d"] = pd.to_datetime(merged["date"])
            merged = merged.drop_duplicates("_d", keep="last").sort_values("_d")
            last[(kind, os.path.basename(f))] = merged["_d"].max()
            merged.drop(columns="_d").to_csv(dst, index=False, encoding="utf-8")
        print(f"[sync] {kind}: merged {len(files)} files into {dst_root}/{kind}")
    lm = pd.Series({k[1]: v for k, v in last.items() if k[0] == "market"})
    if len(lm):
        common = lm.mode().iloc[0]
        odd = lm[lm != common]
        print(f"[sync] market data now ends on {common.date()}"
              + (f"; {len(odd)} files end on another date: {dict(odd.dt.date.head(5))}" if len(odd) else ""))
    return True


def trading_dates(data_dir):
    ds = set()
    for f in comp_files(data_dir, "2330.csv"):
        ds |= set(pd.to_datetime(pd.read_csv(f, usecols=["date"])["date"]))
    return ds


def step_extras(a, T, fetch=True):
    if fetch:
        if not os.path.exists(os.path.join(HERE, "extra_data.py")):
            print("[extras] extra_data.py not found next to this script - skipped")
            return False
        if not run([sys.executable, os.path.join(HERE, "extra_data.py"), "--out", a.raw_long], "extras"):
            return False
    else:
        print(f"[extras] fetch skipped - rebuilding from the existing {a.raw_long}")
    sys.path.insert(0, HERE)
    import extra_features as xf
    dates = sorted(trading_dates(a.data_dir) | {T})
    ext = xf.build_extra_table(a.raw_long, dates)
    ext.index.name = "date"
    ext = ext.reset_index()
    ext.to_pickle(EXTRA_OUT)
    print(f"[extras] wrote {EXTRA_OUT}: {len(ext)} days x {ext.shape[1] - 1} features (K_pre / L_macro / M_cal)")
    return True


def step_crawl(a, T):
    start = (T - pd.Timedelta(days=21)).strftime("%Y-%m-%d")
    return run([sys.executable, os.path.join(HERE, "twcrawl.py"), "crawl", "--sources", ",".join(CRAWL_SOURCES),
                "--start", start, "--data_dir", a.data_dir], "crawl")


def step_yf(a):
    return run([sys.executable, os.path.join(HERE, "twcrawl.py"), "yf", "--what", "preopen",
                "--start", "2017-01-01", "--max_age", "0"], "yf")


def step_build(a, T):
    ok = run([sys.executable, os.path.join(HERE, "twbuild.py"), "parse", "--sources", ",".join(CRAWL_SOURCES)],
             "build")
    return ok and run([sys.executable, os.path.join(HERE, "twbuild.py"), "features", "--data_dir", a.data_dir,
                       "--add_dates", T.strftime("%Y-%m-%d")], "build")


# --------------------------------------------------------------------------------------
def step_check(a, T):
    print(f"\n=== readiness for {T.date()} ===")
    problems = []
    td = sorted(d for d in trading_dates(a.data_dir) if d < T)
    prev = td[-1] if td else None
    gap = (T - prev).days if prev is not None else None
    print(f"  market data (live_data)     : last day {prev.date() if prev is not None else '-'}"
          + ("" if gap is not None and gap <= 4 else "   <-- !! older than expected"))
    if gap is None or gap > 4:
        problems.append("market data not up to date (download + sync)")

    if os.path.exists(EXTRA_OUT):
        e = pd.read_pickle(EXTRA_OUT)
        row = e[pd.to_datetime(e["date"]) == T]
        kp = [c for c in e.columns if c.startswith("K_pre__")]
        if row.empty:
            print(f"  K_pre / L_macro / M_cal     : no row for {T.date()}   <-- !!")
            problems.append("pre-open table has no row for T (rerun extras)")
        else:
            miss = [c.split("__")[1] for c in kp if pd.isna(row[c].iloc[0])]
            print(f"  K_pre (pre-open, day T)     : {len(kp) - len(miss)}/{len(kp)} available"
                  + (f"   missing: {miss}" if miss else ""))
            if len(miss) > len(kp) // 2:
                problems.append("most pre-open features missing (run after 08:05?)")
    else:
        print(f"  K_pre / L_macro / M_cal     : {EXTRA_OUT} not built yet   <-- !!")
        problems.append("run the extras step")

    fc = "features_crawl.pkl"
    if os.path.exists(fc):
        f = pd.read_pickle(fc)
        f["date"] = pd.to_datetime(f["date"])
        prof = {os.path.splitext(os.path.basename(x))[0] for x in comp_files(a.data_dir, "*.csv")}
        f = f[f["stock"].astype(str).isin(prof)]          # the professor's stocks only (not the pool)
        chip = [c for c in f.columns if c.startswith("T1_chip__")]
        stk = [c for c in f.columns if c.startswith("K_pre_stk__")]
        if prev is not None and chip:
            share = f.loc[f["date"] == prev, chip].notna().any(axis=1).mean() if (f["date"] == prev).any() else 0
            print(f"  chips of {prev.date()} (T-1)    : {share:.0%} of the {len(prof)} stocks"
                  + ("" if share > 0.5 else "   <-- !! (published after ~21:00; rerun crawl + build)"))
            if share <= 0.5:
                problems.append("chips for T-1 missing")
        if stk:
            share = f.loc[f["date"] == T, stk].notna().any(axis=1).mean() if (f["date"] == T).any() else 0
            print(f"  ADR / sector ETF for T      : {share:.0%} of the {len(prof)} stocks"
                  + ("" if share > 0.3 else "   <-- !! (yf + build with --add_dates T)"))
            if share <= 0.3:
                problems.append("ADR / sector features for T missing")
    else:
        problems.append("features_crawl.pkl missing")

    print("\n  READY" if not problems else "\n  NOT READY: " + "; ".join(problems))
    print(f"  next: python v5_daily.py --date {T.date()} --out upload_v5_{T.date()}.csv")
    return not problems


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", required=True, help="the trading day you are about to predict")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--download_dir", default=os.path.join("data", "data"))
    ap.add_argument("--raw_long", default=os.path.join("data", "extra", "raw_long.csv"))
    ap.add_argument("--skip", default="", help="comma list of steps to skip: sync,extras,fetch,crawl,yf,build "
                    "(fetch = rebuild K/L/M from the existing raw_long.csv without downloading)")
    a = ap.parse_args()
    T = pd.Timestamp(a.date)
    skip = {s.strip() for s in a.skip.split(",") if s.strip()}
    t0 = time.time()
    steps = [("sync", lambda: step_sync(a)), ("extras", lambda: step_extras(a, T, fetch="fetch" not in skip)),
             ("crawl", lambda: step_crawl(a, T)), ("yf", lambda: step_yf(a)), ("build", lambda: step_build(a, T))]
    for name, fn in steps:
        if name in skip:
            print(f"[{name}] skipped")
            continue
        try:
            fn()
        except Exception as e:                       # keep going: the readiness check reports what is missing
            print(f"[{name}] ERROR: {type(e).__name__}: {e}")
    step_check(a, T)
    print(f"\n[daily_update] total {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
