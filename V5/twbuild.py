# -*- coding: utf-8 -*-
"""
twbuild.py - turn the twcrawl.py cache into leak-free V5 inputs
===============================================================

  python twbuild.py parse                         # raw cache -> data/crawl/parsed/<source>.pkl
  python twbuild.py pool-list --top 200           # liquid extra stocks (by traded value, last ~250 days)
  python twbuild.py pool [--extend_targets]       # professor-format CSVs -> data/pool/market/<code>.csv
  python twbuild.py features                      # -> features_crawl.pkl   (groups below)
  python twbuild.py alpha158                      # -> features_a158.pkl    (Alpha158 factors V5 lacks)

Feature groups and their timing (V5 lags every group by 1 trading day unless its name starts
with K_pre / L_macro / M_cal / I_cal):
  T1_chip    margin, short, SBL, day-trading of day d         -> published after the close -> lag 1
  K_pre_stk  ADR return / premium, US sector ETF return       -> US date strictly < t      -> lag 0
  M_cal_stk  ex-dividend day, under-disposition flag          -> announced in advance      -> lag 0
  T4_val     PE / PB / dividend yield of day d                -> lag 1
  T4_rev     monthly revenue; month M usable from the 11th of M+1 (legal deadline: 10th) -> + lag 1
  T4_evt     attention notices (announced after the close)    -> lag 1
  T4_fut     TAIFEX institutional futures OI, put/call ratio  -> lag 1 (day-level, all stocks)
  A158       Alpha158 factors V5 lacks (BETA/RSQR/RESI/QTLU/QTLD/RANK/IMXD/CORR/CORD/CNT*/SUM*/WVMA/VSUM*)
"""
from __future__ import annotations

import argparse
import glob
import io
import os
import re
import sys

import numpy as np
import pandas as pd


def comp_files(data_dir, pattern):
    """Market files of the competition layout only (fin_pred_data + live_data), never data/data/ downloads."""
    out = []
    for sub in ("fin_pred_data", "live_data"):
        out += glob.glob(os.path.join(data_dir, sub, "market", pattern))
    return out

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import twcrawl as tc  # noqa: E402

ROOT = tc.ROOT
PARSED = os.path.join(ROOT, "parsed")
PROF_COLS = ["date", "etl:adj_close", "etl:adj_open", "etl:adj_high", "etl:adj_low", "price:成交筆數",
             "price:成交金額", "price:成交股數", "foreign_investors_shareholding:全體外資及陸資持股比率",
             "institutional_investors_trading_summary:外陸資買賣超股數(不含外資自營商)",
             "institutional_investors_trading_summary:投信買賣超股數",
             "institutional_investors_trading_summary:自營商買賣超股數(自行買賣)",
             "institutional_investors_trading_summary:自營商買賣超股數(避險)",
             "RSI", "SMA", "MACD", "ATR", "BBANDS_upper", "BBANDS_mid", "BBANDS_lower", "y"]


# ======================================================================================
# helpers
# ======================================================================================
def num(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return np.nan
    if isinstance(x, (int, float, np.number)):
        return float(x)
    s = re.sub(r"<[^>]+>", "", str(x)).replace(",", "").replace("%", "").strip()
    if s in ("", "-", "--", "---", "X", "x", "N/A", "除權息", "None"):
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def parse_date(s):
    """ROC or western dates: 113年07月10日, 113/07/10, 2024/07/10, 20240710."""
    s = re.sub(r"<[^>]+>", "", str(s)).strip()
    m = re.match(r"^(\d{2,3})\D(\d{1,2})\D(\d{1,2})", s)
    if m and int(m.group(1)) < 1911:
        return pd.Timestamp(int(m.group(1)) + 1911, int(m.group(2)), int(m.group(3)))
    m = re.match(r"^(\d{4})\D?(\d{1,2})\D?(\d{1,2})", s)
    if m:
        return pd.Timestamp(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    return pd.NaT


def clean_code(x):
    s = re.sub(r"<[^>]+>", "", str(x)).strip().replace("=", "").replace('"', "")
    m = re.match(r"^([0-9A-Z]{4,6})", s)
    return m.group(1) if m else None


def keys(df, *date_cols):
    """Uniform join keys: code -> plain Python str (object), dates -> datetime64[ns].
    pandas 3 creates 'str' (StringDtype) columns in some places and object in others; merges then fail."""
    if df is None:
        return None
    df = df.copy()
    for c in ("code", "stock"):
        if c in df:
            df[c] = df[c].astype(object).where(df[c].isna(), df[c].astype(str)).astype(object)
    for c in ("date",) + date_cols:
        if c in df:
            df[c] = pd.to_datetime(df[c]).astype("datetime64[ns]")
    return df


def save(df, name):
    os.makedirs(PARSED, exist_ok=True)
    df.to_pickle(os.path.join(PARSED, f"{name}.pkl"))


def load(name):
    p = os.path.join(PARSED, f"{name}.pkl")
    return keys(pd.read_pickle(p), *(["exdate", "announce"])) if os.path.exists(p) else None


def keys_of(src):
    d = os.path.join(tc.RAW, src)
    return sorted(f[:-3] for f in os.listdir(d) if f.endswith(".gz")) if os.path.isdir(d) else []


# ======================================================================================
# parse
# ======================================================================================
def payload_date(js):
    d = tc.payload_date(js)
    return None if d is None else pd.Timestamp(d)


def parse_json_source(name):
    src = tc.SOURCES[name]
    out, warned, skipped, wrong_date = [], False, [], []
    for key in keys_of(name):
        js = tc.load_raw(name, key, "json")
        if src.freq == "daily":
            got = payload_date(js)
            if got is not None and got != pd.Timestamp(key):
                wrong_date.append((key, got))
                continue
        t = tc.pick_table(js, src.must)
        if t is None:
            continue
        _, fields, rows = t
        if src.n_fields and len(fields) != src.n_fields:
            skipped.append(key)
            if len(skipped) == 1:
                print(f"   [{name}] {key}: {len(fields)} columns instead of {src.n_fields} - layout differs, "
                      f"skipped (fields: {fields})")
            continue
        idx = {k: tc._col_index(fields, alts) for k, alts in src.columns.items()}
        miss = [k for k, v in idx.items() if v is None]
        if miss and not warned:
            print(f"   [{name}] columns not found {miss} in fields {fields}")
            warned = True
        recs = []
        for r in rows:
            rec = {}
            for k, i in idx.items():
                v = r[i] if i is not None and i < len(r) else None
                if k == "code":
                    rec[k] = clean_code(v)
                elif k in ("exdate", "announce"):
                    rec[k] = parse_date(v)
                elif k in ("period", "kind"):
                    rec[k] = None if v is None else re.sub(r"<[^>]+>", "", str(v)).strip()
                else:
                    rec[k] = num(v)
            if rec.get("code"):
                recs.append(rec)
        df = pd.DataFrame(recs)
        if src.freq == "daily":
            df["date"] = pd.Timestamp(key)
        out.append(df)
    if wrong_date:
        k, g = wrong_date[0]
        print(f"   !! [{name}] {len(wrong_date)} files contain data for ANOTHER date than requested "
              f"(e.g. asked {k}, got {g.date()}) - dropped. If this is most files, the date parameter "
              f"is ignored by the site: delete data/crawl/raw/{name} and fix the source before recrawling.")
    if skipped:
        print(f"   [{name}] {len(skipped)} days skipped because of a different layout "
              f"({skipped[0]} ~ {skipped[-1]}); send me one of them to add the old layout")
    if not out:
        return None
    df = pd.concat(out, ignore_index=True)
    if "date" in df:
        df = df.drop_duplicates(["date", "code"], keep="last")
    return df


def parse_taifex_inst():
    out = []
    for key in keys_of("taifex_inst"):
        tx = tc.load_raw("taifex_inst", key, "text")
        try:
            # index_col=False: TAIFEX rows end with a trailing comma; without it pandas shifts every
            # column one to the right (dates become the index, '日期' gets put volumes -> 1970 dates)
            df = pd.read_csv(io.StringIO(tx), index_col=False)
        except Exception:
            continue
        df.columns = [str(c).strip() for c in df.columns]
        col = lambda kw: next((c for c in df.columns if kw in c), None)  # noqa: E731
        d, who, net = col("日期"), col("身份別"), col("多空未平倉口數淨額")
        if not (d and who and net):
            continue
        x = pd.DataFrame({"date": pd.to_datetime(df[d], errors="coerce"),
                          "who": df[who].astype(str).str.strip(), "net_oi": df[net].map(num)})
        out.append(x.dropna(subset=["date"]))
    if not out:
        return None
    x = pd.concat(out).drop_duplicates(["date", "who"], keep="last")
    piv = x.pivot(index="date", columns="who", values="net_oi")
    ren = {}
    for c in piv.columns:
        ren[c] = "foreign_net_oi" if "外資" in c else "trust_net_oi" if "投信" in c else \
                 "dealer_net_oi" if "自營" in c else c
    return piv.rename(columns=ren).reset_index()


def parse_taifex_pcr():
    out = []
    for key in keys_of("taifex_pcr"):
        tx = tc.load_raw("taifex_pcr", key, "text")
        try:
            # index_col=False: TAIFEX rows end with a trailing comma; without it pandas shifts every
            # column one to the right (dates become the index, '日期' gets put volumes -> 1970 dates)
            df = pd.read_csv(io.StringIO(tx), index_col=False)
        except Exception:
            continue
        df.columns = [str(c).strip() for c in df.columns]
        col = lambda kw: next((c for c in df.columns if kw in c), None)  # noqa: E731
        d, v, oi = col("日期"), col("成交量比率"), col("未平倉量比率")
        if not (d and v and oi):
            continue
        out.append(pd.DataFrame({"date": pd.to_datetime(df[d], errors="coerce"),
                                 "pcr_vol": df[v].map(num), "pcr_oi": df[oi].map(num)}))
    return pd.concat(out).dropna(subset=["date"]).drop_duplicates("date", keep="last") if out else None


def parse_mops(name):
    out = []
    for key in keys_of(name):
        html = tc.load_raw(name, key, "text")
        try:
            tables = pd.read_html(io.StringIO(html))
        except Exception:
            continue
        for t in tables:
            if isinstance(t.columns, pd.MultiIndex):
                t.columns = ["-".join(str(x) for x in c if "Unnamed" not in str(x)) for c in t.columns]
            cols = [re.sub(r"[\s\u3000]", "", str(c)) for c in t.columns]
            if not any("公司代號" in c for c in cols):
                continue
            t.columns = cols
            col = lambda kw: next((c for c in cols if kw in c), None)  # noqa: E731
            m = {"code": col("公司代號"), "rev": col("當月營收"), "rev_mom": col("上月比較增減"),
                 "rev_yoy": col("去年同月增減"), "rev_acc_yoy": col("前期比較增減")}
            if not m["code"] or not m["rev_yoy"]:
                continue
            df = pd.DataFrame({k: t[v] for k, v in m.items() if v})
            df["code"] = df["code"].map(clean_code)
            for k in df.columns:
                if k != "code":
                    df[k] = df[k].map(num)
            df["month"] = pd.Period(f"{key[:4]}-{key[4:6]}", freq="M")
            out.append(df[df["code"].notna()])
    if not out:
        return None
    return pd.concat(out).drop_duplicates(["month", "code"], keep="last")


def cmd_parse(args):
    only = set(args.sources.split(",")) if getattr(args, "sources", None) else None
    for name, src in tc.SOURCES.items():
        if only and name not in only:
            continue
        if src.kind == "json" and src.columns:
            df = parse_json_source(name)
        elif name == "taifex_inst":
            df = parse_taifex_inst()
        elif name == "taifex_pcr":
            df = parse_taifex_pcr()
        elif name.startswith("mops_rev"):
            df = parse_mops(name)
        else:
            df = None
        if df is None or len(df) == 0:
            continue
        save(df, name)
        print(f"[parse] {name:<14} {len(df):>9} rows")


# ======================================================================================
# market data (professor + pool) for normalisation
# ======================================================================================
def load_markets(data_dir="data", pool_dir="data/pool/market"):
    frames = []
    for f in comp_files(data_dir, "*.csv") + glob.glob(os.path.join(pool_dir, "*.csv")):
        d = pd.read_csv(f, encoding="utf-8-sig")
        d["stock"] = os.path.splitext(os.path.basename(f))[0]
        frames.append(d)
    if not frames:
        return None
    m = pd.concat(frames, ignore_index=True)
    m["date"] = pd.to_datetime(m["date"])
    m = m.drop_duplicates(["stock", "date"], keep="first")
    m = m.rename(columns={"etl:adj_open": "o", "etl:adj_high": "h", "etl:adj_low": "l", "etl:adj_close": "c",
                          "price:成交股數": "vol", "price:成交金額": "amt"})
    return keys(m)


# ======================================================================================
# pool list + professor-format pool files
# ======================================================================================
def cmd_pool_list(args):
    q = pd.concat([x.assign(market=mk) for mk, x in
                   (("twse", load("twse_quotes")), ("tpex", load("tpex_quotes"))) if x is not None])
    uni = pd.read_csv(os.path.join(ROOT, "universe.csv"), dtype=str)
    common = set(uni.loc[uni["common"].astype(str) == "True", "code"])
    prof = {os.path.splitext(os.path.basename(f))[0] for f in comp_files(args.data_dir, "*.csv")}
    last = q["date"].max()
    recent = q[q["date"] > last - pd.Timedelta(days=365)]
    liq = recent.groupby(["code", "market"])["amt"].mean().reset_index()
    liq = liq[liq["code"].isin(common) & ~liq["code"].isin(prof)].sort_values("amt", ascending=False)
    pool = liq.head(args.top).copy()
    pool["yf_ticker"] = pool["code"] + np.where(pool["market"] == "twse", ".TW", ".TWO")
    pool.to_csv(os.path.join(ROOT, "pool_list.csv"), index=False, encoding="utf-8-sig")
    print(f"[pool-list] {len(pool)} stocks (excluding the professor's {len(prof)}), "
          f"traded value {pool['amt'].min() / 1e6:.0f}M ~ {pool['amt'].max() / 1e6:.0f}M TWD/day")


# ---------- indicator calibration (match the professor's RSI/SMA/MACD/ATR/BBANDS) ----------
def _rsi(c, n, wilder=True):
    d = c.diff()
    up, dn = d.clip(lower=0), (-d).clip(lower=0)
    if wilder:
        au, ad = up.ewm(alpha=1 / n, adjust=False).mean(), dn.ewm(alpha=1 / n, adjust=False).mean()
    else:
        au, ad = up.rolling(n).mean(), dn.rolling(n).mean()
    return 100 - 100 / (1 + au / ad.replace(0, np.nan))


def _macd(c, which):
    line = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    sig = line.ewm(span=9, adjust=False).mean()
    return {"line": line, "signal": sig, "hist": line - sig, "hist2": 2 * (line - sig)}[which]


def _atr(h, l, c, n, wilder=True):
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean() if wilder else tr.rolling(n).mean()


def _bb(c, n, k, ddof):
    mid = c.rolling(n).mean()
    sd = c.rolling(n).std(ddof=ddof)
    return mid + k * sd, mid, mid - k * sd


def calibrate(ref: pd.DataFrame) -> dict:
    """Pick the indicator settings that best reproduce the professor's columns on one stock."""
    o, h, l, c = ref["etl:adj_open"], ref["etl:adj_high"], ref["etl:adj_low"], ref["etl:adj_close"]
    sl = slice(120, None)

    def err(a, b):
        a, b = a.iloc[sl], b.iloc[sl]
        ok = a.notna() & b.notna()
        return float((a[ok] - b[ok]).abs().mean() / (b[ok].abs().mean() + 1e-12)) if ok.sum() > 50 else 9e9

    best = {}
    cands = {("rsi", n, w): _rsi(c, n, w) for n in (6, 9, 12, 14, 20) for w in (True, False)}
    best["rsi"] = min(cands, key=lambda k: err(cands[k], ref["RSI"]))
    cands = {("sma", n): c.rolling(n).mean() for n in (5, 10, 20, 30, 60)}
    best["sma"] = min(cands, key=lambda k: err(cands[k], ref["SMA"]))
    cands = {("macd", w): _macd(c, w) for w in ("line", "signal", "hist", "hist2")}
    best["macd"] = min(cands, key=lambda k: err(cands[k], ref["MACD"]))
    cands = {("atr", n, w): _atr(h, l, c, n, w) for n in (10, 14, 20) for w in (True, False)}
    best["atr"] = min(cands, key=lambda k: err(cands[k], ref["ATR"]))
    cands = {("bb", n, k, dd): _bb(c, n, k, dd)[0] for n in (10, 20) for k in (1.5, 2.0, 2.5) for dd in (0, 1)}
    best["bb"] = min(cands, key=lambda k: err(cands[k], ref["BBANDS_upper"]))
    scores = {
        "RSI": err(_rsi(c, best["rsi"][1], best["rsi"][2]), ref["RSI"]),
        "SMA": err(c.rolling(best["sma"][1]).mean(), ref["SMA"]),
        "MACD": err(_macd(c, best["macd"][1]), ref["MACD"]),
        "ATR": err(_atr(h, l, c, best["atr"][1], best["atr"][2]), ref["ATR"]),
        "BB": err(_bb(c, *best["bb"][1:])[0], ref["BBANDS_upper"])}
    print("[calibrate] best settings:", {k: v[1:] for k, v in best.items()})
    print("[calibrate] mean relative error vs professor:", {k: f"{v:.2%}" for k, v in scores.items()})
    bad = [k for k, v in scores.items() if v > 0.05]
    if bad:
        print(f"   !! {bad} do not match well (>5%). Pool stocks will have a slightly different definition "
              f"for these columns; consider dropping V5 features built on them (F_ group) when using the pool.")
    return best


def indicators(df, best):
    o, h, l, c = df["etl:adj_open"], df["etl:adj_high"], df["etl:adj_low"], df["etl:adj_close"]
    df["RSI"] = _rsi(c, best["rsi"][1], best["rsi"][2])
    df["SMA"] = c.rolling(best["sma"][1]).mean()
    df["MACD"] = _macd(c, best["macd"][1])
    df["ATR"] = _atr(h, l, c, best["atr"][1], best["atr"][2])
    df["BBANDS_upper"], df["BBANDS_mid"], df["BBANDS_lower"] = _bb(c, *best["bb"][1:])
    return df


def _yf(code_or_ticker):
    p = os.path.join(tc.RAW, "yf", f"{code_or_ticker.replace('=', '_').replace('^', '')}.csv")
    if not os.path.exists(p):
        return None
    y = pd.read_csv(p, parse_dates=["date"]).set_index("date").sort_index()
    for c in ("Open", "High", "Low", "Close", "Adj Close", "Volume"):
        if c in y:
            y[c] = pd.to_numeric(y[c], errors="coerce")
    return y


def build_prof_format(code, market, yf_ticker, quotes, insti, qfii, best):
    y = _yf(yf_ticker)
    if y is None or "Adj Close" not in y:
        return None
    fac = (y["Adj Close"] / y["Close"]).replace([np.inf, -np.inf], np.nan)
    df = pd.DataFrame({"date": y.index,
                       "etl:adj_open": (y["Open"] * fac).values, "etl:adj_high": (y["High"] * fac).values,
                       "etl:adj_low": (y["Low"] * fac).values, "etl:adj_close": y["Adj Close"].values})
    q = quotes[quotes["code"] == code].set_index("date") if quotes is not None else None
    df = df.set_index("date")
    if q is not None and len(q):
        df["price:成交股數"] = q["vol"].reindex(df.index)
        df["price:成交筆數"] = q["trades"].reindex(df.index)
        df["price:成交金額"] = q["amt"].reindex(df.index)
    else:
        df["price:成交股數"] = y["Volume"].reindex(df.index)
        df["price:成交筆數"] = np.nan
        df["price:成交金額"] = (y["Volume"] * y["Close"]).reindex(df.index)
    df["price:成交股數"] = df["price:成交股數"].fillna(y["Volume"].reindex(df.index))
    ins = insti[insti["code"] == code].set_index("date") if insti is not None else None
    for k, col in (("f_net", PROF_COLS[9]), ("trust_net", PROF_COLS[10]),
                   ("dself_net", PROF_COLS[11]), ("dhedge_net", PROF_COLS[12])):
        df[col] = ins[k].reindex(df.index) if ins is not None and len(ins) else np.nan
    qf = qfii[qfii["code"] == code].set_index("date") if qfii is not None else None
    df[PROF_COLS[8]] = qf["fhold"].reindex(df.index) if qf is not None and len(qf) else np.nan
    df = df.reset_index()
    df = df[df["etl:adj_open"].notna() & (df["etl:adj_open"] > 0)]
    df = indicators(df, best)
    df["y"] = (df["etl:adj_close"] > df["etl:adj_open"]).astype(int)
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    return df[PROF_COLS]


def cmd_pool(args):
    prof_files = glob.glob(os.path.join(args.data_dir, "fin_pred_data", "market", "*.csv"))
    ref = pd.read_csv(next(f for f in prof_files if f.endswith("2330.csv")), encoding="utf-8-sig")
    best = calibrate(ref)
    quotes = pd.concat([x for x in (load("twse_quotes"), load("tpex_quotes")) if x is not None])
    insti = pd.concat([x for x in (load("twse_insti"), load("tpex_insti")) if x is not None])
    qfii = load("twse_qfii")
    os.makedirs(args.pool_dir, exist_ok=True)
    pool = pd.read_csv(os.path.join(ROOT, "pool_list.csv"), dtype=str)
    n = 0
    for _, r in pool.iterrows():
        df = build_prof_format(r["code"], r["market"], r["yf_ticker"], quotes, insti, qfii, best)
        if df is None or len(df) < 120:
            continue
        df.to_csv(os.path.join(args.pool_dir, f"{r['code']}.csv"), index=False, encoding="utf-8-sig")
        n += 1
    print(f"[pool] wrote {n} pool stocks -> {args.pool_dir}")
    if args.extend_targets:
        uni = pd.read_csv(os.path.join(ROOT, "universe.csv"), dtype=str).set_index("code")
        m = 0
        for f in prof_files:
            code = os.path.splitext(os.path.basename(f))[0]
            prof = pd.read_csv(f, encoding="utf-8-sig")
            first = pd.to_datetime(prof["date"]).min()
            mk = uni["market"].get(code, "twse")
            tk = code + (".TW" if mk == "twse" else ".TWO")
            if _yf(tk) is None:
                continue
            df = build_prof_format(code, mk, tk, quotes, insti, qfii, best)
            if df is None:
                continue
            dd = pd.to_datetime(df["date"])
            seam = df[dd == first]
            if seam.empty:
                continue
            # rescale the pre-2020 segment so adjusted prices join the professor's series smoothly
            k = float(prof.loc[pd.to_datetime(prof["date"]) == first, "etl:adj_close"].iloc[0]) / \
                float(seam["etl:adj_close"].iloc[0])
            hist = df[dd < first].copy()
            for col in ("etl:adj_open", "etl:adj_high", "etl:adj_low", "etl:adj_close"):
                hist[col] *= k
            hist = indicators(hist, best)
            hist.to_csv(os.path.join(args.pool_dir, f"{code}.csv"), index=False, encoding="utf-8-sig")
            m += 1
        print(f"[pool] extended {m} professor stocks backwards (pre-{first.date()} history, rescaled at the seam)")


# ======================================================================================
# features_crawl.pkl
# ======================================================================================
def _calendar(args, mkt):
    cal = set(mkt["date"].unique()) if mkt is not None else set()
    q = load("twse_quotes")
    if q is not None:
        cal |= set(q["date"].unique())
    for d in (args.add_dates or "").split(","):
        if d.strip():
            cal.add(pd.Timestamp(d.strip()))
    return pd.DatetimeIndex(sorted(cal)).astype("datetime64[ns]")


def _grid(cal, codes):
    g = pd.MultiIndex.from_product([pd.DatetimeIndex(cal), [str(c) for c in codes]], names=["date", "code"])
    return keys(g.to_frame(index=False))


def chip_features(mkt):
    vol = mkt[["date", "stock", "vol"]].rename(columns={"stock": "code"})
    parts = []
    mg = pd.concat([x for x in (load("twse_margin"), load("tpex_margin")) if x is not None] or [pd.DataFrame()])
    if len(mg):
        x = mg.merge(vol, on=["date", "code"], how="inner").sort_values(["code", "date"])
        lots = 1000.0
        g = x.groupby("code")
        f = pd.DataFrame({"date": x["date"], "code": x["code"]})
        f["T1_chip__margin_chg_vol"] = (x["margin_bal"] - x["margin_prev"]) * lots / x["vol"]
        f["T1_chip__margin_util"] = x["margin_bal"] / x["margin_limit"].replace(0, np.nan)
        f["T1_chip__margin_chg5"] = x["margin_bal"] / g["margin_bal"].shift(5) - 1
        f["T1_chip__short_chg_vol"] = (x["short_bal"] - x["short_prev"]) * lots / x["vol"]
        f["T1_chip__short_margin_ratio"] = x["short_bal"] / x["margin_bal"].replace(0, np.nan)
        f["T1_chip__short_chg5"] = x["short_bal"] - g["short_bal"].shift(5)
        f["T1_chip__short_chg5"] = f["T1_chip__short_chg5"] * lots / x["vol"].groupby(x["code"]).transform(
            lambda s: s.rolling(20, min_periods=5).mean())
        f["T1_chip__offset_vol"] = x["offset"] * lots / x["vol"]
        parts.append(f)
    sb = pd.concat([x for x in (load("twse_sbl"), load("tpex_sbl")) if x is not None] or [pd.DataFrame()])
    if len(sb):
        x = sb.merge(vol, on=["date", "code"], how="inner").sort_values(["code", "date"])
        v20 = x.groupby("code")["vol"].transform(lambda s: s.rolling(20, min_periods=5).mean())
        f = pd.DataFrame({"date": x["date"], "code": x["code"]})
        f["T1_chip__sbl_sell_vol"] = x["sbl_sell"] / x["vol"]
        f["T1_chip__sbl_bal_v20"] = x["sbl_bal"] / v20
        f["T1_chip__sbl_chg_vol"] = (x["sbl_bal"] - x["sbl_prev"]) / x["vol"]
        f["T1_chip__sbl_chg5_v20"] = (x["sbl_bal"] - x.groupby("code")["sbl_bal"].shift(5)) / v20
        parts.append(f)
    dtd = pd.concat([x for x in (load("twse_daytrade"), load("tpex_daytrade")) if x is not None] or [pd.DataFrame()])
    if len(dtd):
        x = dtd.merge(vol, on=["date", "code"], how="inner").sort_values(["code", "date"])
        f = pd.DataFrame({"date": x["date"], "code": x["code"]})
        ratio = x["dt_shares"] / x["vol"]
        f["T1_chip__daytrade_ratio"] = ratio
        f["T1_chip__daytrade_ratio_rel20"] = ratio / ratio.groupby(x["code"]).transform(
            lambda s: s.rolling(20, min_periods=5).mean())
        f["T1_chip__daytrade_imb"] = (x["dt_buy_amt"] - x["dt_sell_amt"]) / (x["dt_buy_amt"] + x["dt_sell_amt"])
        parts.append(f)
    if not parts:
        return None
    out = parts[0]
    for p in parts[1:]:
        out = out.merge(p, on=["date", "code"], how="outer")
    for c in ("T1_chip__margin_chg_vol", "T1_chip__sbl_sell_vol", "T1_chip__daytrade_ratio"):
        if c in out:
            out[c.replace("T1_chip__", "T1_chip__rank_")] = out.groupby("date")[c].rank(pct=True)
    return out.replace([np.inf, -np.inf], np.nan)


def _asof_strict(t_index: pd.DatetimeIndex, series: pd.Series, max_age_days=5) -> pd.Series:
    """For each Taiwan date t: value of the latest observation with date STRICTLY before t."""
    s = series.dropna().sort_index()
    left = pd.DataFrame({"t": pd.DatetimeIndex(t_index).astype("datetime64[ns]")})
    right = pd.DataFrame({"d": pd.DatetimeIndex(s.index).astype("datetime64[ns]"), "v": s.values})
    m = pd.merge_asof(left, right, left_on="t", right_on="d", direction="backward", allow_exact_matches=False)
    stale = (m["t"] - m["d"]).dt.days > max_age_days
    return pd.Series(m["v"].mask(stale).values, index=pd.DatetimeIndex(t_index))


def preopen_stock_features(cal, codes, mkt):
    uni_p = os.path.join(ROOT, "universe.csv")
    uni = pd.read_csv(uni_p, dtype=str).set_index("code") if os.path.exists(uni_p) else None
    spy = _yf("SPY")
    fx = _yf("TWD=X")
    spy_r = _asof_strict(cal, spy["Adj Close"].pct_change(fill_method=None)) if spy is not None else None
    fx_t = _asof_strict(cal, fx["Close"]) if fx is not None else None
    q = load("twse_quotes")
    rows = []
    etf_cache = {}
    for code in codes:
        f = pd.DataFrame(index=cal)
        if code in tc.ADR and fx_t is not None and q is not None:
            tk, ratio = tc.ADR[code]
            a = _yf(tk)
            if a is not None:
                f["K_pre_stk__adr_ret_1"] = _asof_strict(cal, a["Adj Close"].pct_change(fill_method=None))
                tw = q[q["code"] == code].set_index("date")["close"].sort_index()
                tw_prev = _asof_strict(cal, tw, max_age_days=10)            # Taiwan close of the previous day
                prem = _asof_strict(cal, a["Close"]) * fx_t / ratio / tw_prev - 1
                f["K_pre_stk__adr_prem"] = prem
                f["K_pre_stk__adr_prem_chg_1"] = prem.diff()
                f["K_pre_stk__adr_prem_z20"] = (prem - prem.rolling(20, min_periods=15).mean()) / \
                    prem.rolling(20, min_periods=15).std()
        ind = uni["industry"].get(code) if uni is not None else None
        etf = tc.SECTOR_ETF.get(ind) if isinstance(ind, str) else None
        if etf:
            if etf not in etf_cache:
                e = _yf(etf)
                etf_cache[etf] = None if e is None else (
                    _asof_strict(cal, e["Adj Close"].pct_change(fill_method=None)),
                    _asof_strict(cal, e["Adj Close"].pct_change(5, fill_method=None)))
            if etf_cache[etf] is not None:
                r1, r5 = etf_cache[etf]
                f["K_pre_stk__sector_ret_1"] = r1
                f["K_pre_stk__sector_ret_5"] = r5
                if spy_r is not None:
                    f["K_pre_stk__sector_rel_1"] = r1 - spy_r
        if f.shape[1]:
            f["code"] = code
            rows.append(f.rename_axis("date").reset_index())
    return pd.concat(rows, ignore_index=True) if rows else None


def calendar_stock_features(cal, codes):
    out = _grid(cal, codes)
    have = False
    ex = load("twse_exdiv")
    if ex is not None and "exdate" in ex:
        ex = ex.dropna(subset=["exdate", "code"])
        e = set(zip(ex["exdate"], ex["code"]))
        out["M_cal_stk__exdiv_today"] = [float((d, c) in e) for d, c in zip(out["date"], out["code"])]
        nxt = {}
        cal_pos = {d: i for i, d in enumerate(cal)}
        for d, c in e:
            if d in cal_pos:
                nxt.setdefault(c, []).append(cal_pos[d])
        within = []
        for d, c in zip(out["date"], out["code"]):
            i = cal_pos[d]
            within.append(float(any(0 < j - i <= 5 for j in nxt.get(c, ()))))
        out["M_cal_stk__exdiv_within5"] = within
        have = True
    pun = pd.concat([x for x in (load("twse_punish"), load("tpex_punish")) if x is not None] or [pd.DataFrame()])
    if len(pun) and "period" in pun:
        flags = set()
        for _, r in pun.dropna(subset=["period", "code"]).iterrows():
            ds = re.findall(r"\d{2,4}\D\d{1,2}\D\d{1,2}", str(r["period"]))
            if len(ds) < 2:
                continue
            a, b = parse_date(ds[0]), parse_date(ds[1])
            ann = r.get("announce")
            for d in cal[(cal >= a) & (cal <= b)]:
                if pd.isna(ann) or ann < d:                    # announced before day t
                    flags.add((d, r["code"]))
        out["M_cal_stk__disposed"] = [float((d, c) in flags) for d, c in zip(out["date"], out["code"])]
        have = True
    return out if have else None


def experimental_features(cal, codes):
    parts = []
    val = pd.concat([x for x in (load("twse_val"), load("tpex_val")) if x is not None] or [pd.DataFrame()])
    if len(val):
        f = val[["date", "code"]].copy()
        for k in ("pe", "pb", "dy"):
            f[f"T4_val__{k}"] = val[k].where(val[k] > 0) if k != "dy" else val[k]
            f[f"T4_val__{k}_rank"] = f.groupby("date")[f"T4_val__{k}"].rank(pct=True)
        f["T4_val__ep"] = 1 / f["T4_val__pe"]
        parts.append(f)
    rev = pd.concat([x for x in (load("mops_rev_sii"), load("mops_rev_otc")) if x is not None] or [pd.DataFrame()])
    if len(rev):
        rev = rev.sort_values(["code", "month"])
        g = rev.groupby("code")
        rev["yoy_3m"] = g["rev_yoy"].transform(lambda s: s.rolling(3, min_periods=2).mean())
        rev["avail"] = rev["month"].map(lambda p: pd.Timestamp((p + 1).start_time.date()) + pd.Timedelta(days=10))
        grid = _grid(cal, codes)
        rev = keys(rev, "avail")
        m = pd.merge_asof(keys(grid).sort_values("date"), rev.sort_values("avail"), left_on="date", right_on="avail",
                          by="code", direction="backward")
        f = m[["date", "code"]].copy()
        f["T4_rev__yoy"] = m["rev_yoy"]
        f["T4_rev__mom"] = m["rev_mom"]
        f["T4_rev__acc_yoy"] = m["rev_acc_yoy"]
        f["T4_rev__yoy_3m"] = m["yoy_3m"]
        f["T4_rev__yoy_accel"] = m["rev_yoy"] - m["yoy_3m"]
        f["T4_rev__days_since"] = (m["date"] - m["avail"]).dt.days
        f["T4_rev__yoy_rank"] = f.groupby("date")["T4_rev__yoy"].rank(pct=True)
        parts.append(f)
    no = load("twse_notice")
    if no is not None and "announce" in no:
        c = no.dropna(subset=["announce", "code"]).groupby(["announce", "code"]).size().rename("n").reset_index()
        grid = _grid(cal, codes)
        x = grid.merge(c.rename(columns={"announce": "date"}), on=["date", "code"], how="left").fillna({"n": 0})
        x = x.sort_values(["code", "date"])
        f = x[["date", "code"]].copy()
        f["T4_evt__notice_today"] = (x["n"] > 0).astype(float)
        f["T4_evt__notice_cnt5"] = x.groupby("code")["n"].transform(lambda s: s.rolling(5, min_periods=1).sum())
        f["T4_evt__notice_cnt20"] = x.groupby("code")["n"].transform(lambda s: s.rolling(20, min_periods=1).sum())
        parts.append(f)
    out = None
    for p in parts:
        out = p if out is None else out.merge(p, on=["date", "code"], how="outer")
    return out


def futures_features():
    a, b = load("taifex_inst"), load("taifex_pcr")
    fr = []
    if a is not None:
        a = a.sort_values("date").set_index("date")
        f = pd.DataFrame(index=a.index)
        for c in ("foreign_net_oi", "trust_net_oi", "dealer_net_oi"):
            if c in a:
                f[f"T4_fut__{c}"] = a[c]
                f[f"T4_fut__{c}_chg1"] = a[c].diff()
        if "foreign_net_oi" in a:
            s = a["foreign_net_oi"]
            f["T4_fut__foreign_net_oi_z60"] = (s - s.rolling(60, min_periods=20).mean()) / s.rolling(60, min_periods=20).std()
        fr.append(f)
    if b is not None:
        b = b.sort_values("date").set_index("date")
        f = pd.DataFrame(index=b.index)
        f["T4_fut__pcr_oi"] = b["pcr_oi"]
        f["T4_fut__pcr_vol"] = b["pcr_vol"]
        f["T4_fut__pcr_oi_chg1"] = b["pcr_oi"].diff()
        fr.append(f)
    return pd.concat(fr, axis=1).rename_axis("date").reset_index() if fr else None


def cmd_features(args):
    mkt = load_markets(args.data_dir, args.pool_dir)
    if mkt is None:
        sys.exit("no market data found")
    cal = _calendar(args, mkt)
    codes = sorted(str(c) for c in mkt["stock"].unique())
    pieces = []
    for name, fn in (("T1_chip", lambda: chip_features(mkt)),
                     ("K_pre_stk", lambda: preopen_stock_features(cal, codes, mkt)),
                     ("M_cal_stk", lambda: calendar_stock_features(cal, codes)),
                     ("T4 (val/rev/evt)", lambda: experimental_features(cal, codes))):
        p = fn()
        if p is None:
            print(f"[features] {name}: no data in cache, skipped")
            continue
        p = keys(p)
        p = p[p["code"].isin(codes)]
        print(f"[features] {name}: {p.shape[1] - 2} columns, {len(p)} rows")
        pieces.append(p)
    out = _grid(cal, codes)
    for p in pieces:
        out = out.merge(p, on=["date", "code"], how="left")
    fut = keys(futures_features())
    if fut is not None:
        out = out.merge(fut, on="date", how="left")
        print(f"[features] T4_fut: {fut.shape[1] - 1} day-level columns")
    out = out.rename(columns={"code": "stock"})
    feat = [c for c in out.columns if "__" in c]
    out[feat] = out[feat].astype("float32")
    out = out.dropna(how="all", subset=feat)
    out.to_pickle(args.out)
    groups = sorted({c.split("__")[0] for c in feat})
    print(f"[features] wrote {args.out}: {len(out)} rows, {len(feat)} features, groups {groups}")
    print("   use in V5:  --extra_features features_extra.pkl," + args.out +
          " --extra_groups K_pre,L_macro,M_cal,T1_chip,K_pre_stk,M_cal_stk")


# ======================================================================================
# Alpha158 factors V5 does not have yet
# ======================================================================================
def _alpha_one(d: pd.DataFrame, wins=(5, 10, 20, 60)) -> pd.DataFrame:
    c, v = d["c"].astype(float), d["vol"].astype(float).replace(0, np.nan)
    f = pd.DataFrame(index=d.index)
    if "amt" in d:
        f["A158__vwap0"] = (d["amt"] / v) / c
    k = pd.Series(np.arange(len(c), dtype=float), index=c.index)
    r = c / c.shift(1) - 1
    dc = c.diff()
    dv = v.diff()
    lv = np.log1p(v)
    for n in wins:
        rm = lambda s: s.rolling(n, min_periods=max(3, n // 2))  # noqa: E731
        mk, mc = rm(k).mean(), rm(c).mean()
        cov = rm(k * c).mean() - mk * mc
        vk = (n * n - 1) / 12.0
        vc = rm(c).var(ddof=0)
        slope = cov / vk
        f[f"A158__beta_{n}"] = slope / c
        f[f"A158__rsqr_{n}"] = cov ** 2 / (vk * vc.replace(0, np.nan))
        f[f"A158__resi_{n}"] = (c - (mc + slope * (k - mk))) / c
        f[f"A158__qtlu_{n}"] = rm(c).quantile(0.8) / c
        f[f"A158__qtld_{n}"] = rm(c).quantile(0.2) / c
        f[f"A158__rank_{n}"] = rm(c).rank(pct=True)
        amax = c.rolling(n).apply(np.argmax, raw=True)
        amin = c.rolling(n).apply(np.argmin, raw=True)
        f[f"A158__imxd_{n}"] = (amax - amin) / n
        f[f"A158__corr_{n}"] = c.rolling(n).corr(lv)
        f[f"A158__cord_{n}"] = r.rolling(n).corr(np.log(v / v.shift(1)))
        up, dn = (r > 0).astype(float).where(r.notna()), (r < 0).astype(float).where(r.notna())
        f[f"A158__cntp_{n}"] = rm(up).mean()
        f[f"A158__cntn_{n}"] = rm(dn).mean()
        f[f"A158__cntd_{n}"] = f[f"A158__cntp_{n}"] - f[f"A158__cntn_{n}"]
        sp, sa = rm(dc.clip(lower=0)).sum(), rm(dc.abs()).sum().replace(0, np.nan)
        f[f"A158__sump_{n}"] = sp / sa
        f[f"A158__sumn_{n}"] = rm((-dc).clip(lower=0)).sum() / sa
        f[f"A158__sumd_{n}"] = f[f"A158__sump_{n}"] - f[f"A158__sumn_{n}"]
        wv = (r.abs() * v)
        f[f"A158__wvma_{n}"] = rm(wv).std() / rm(wv).mean().replace(0, np.nan)
        vp, va = rm(dv.clip(lower=0)).sum(), rm(dv.abs()).sum().replace(0, np.nan)
        f[f"A158__vsump_{n}"] = vp / va
        f[f"A158__vsumn_{n}"] = rm((-dv).clip(lower=0)).sum() / va
        f[f"A158__vsumd_{n}"] = f[f"A158__vsump_{n}"] - f[f"A158__vsumn_{n}"]
    return f


def cmd_alpha158(args):
    mkt = load_markets(args.data_dir, args.pool_dir)
    mkt = mkt.sort_values(["stock", "date"]).reset_index(drop=True)
    parts = []
    for i, (code, d) in enumerate(mkt.groupby("stock", sort=False), 1):
        f = _alpha_one(d)
        f["stock"], f["date"] = code, d["date"].values
        parts.append(f)
        if i % 50 == 0:
            print(f"   [alpha158] {i} stocks")
    out = pd.concat(parts, ignore_index=True).replace([np.inf, -np.inf], np.nan)
    feat = [c for c in out.columns if "__" in c]
    out[feat] = out[feat].astype("float32")
    out[["date", "stock"] + feat].to_pickle(args.out)
    print(f"[alpha158] wrote {args.out}: {len(out)} rows, {len(feat)} features "
          f"(end-of-day values; V5 lags them by one day automatically)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("parse")
    p.add_argument("--sources", default=None, help="only re-parse these sources (others keep their parsed file)")
    p = sub.add_parser("pool-list")
    p.add_argument("--top", type=int, default=200)
    p.add_argument("--data_dir", default="data")
    p = sub.add_parser("pool")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--pool_dir", default="data/pool/market")
    p.add_argument("--extend_targets", action="store_true", help="also build pre-2020 history for the professor's stocks")
    p = sub.add_parser("features")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--pool_dir", default="data/pool/market")
    p.add_argument("--out", default="features_crawl.pkl")
    p.add_argument("--add_dates", default="", help="future trading dates for live use, e.g. 2026-11-17")
    p = sub.add_parser("alpha158")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--pool_dir", default="data/pool/market")
    p.add_argument("--out", default="features_a158.pkl")
    a = ap.parse_args()
    {"parse": cmd_parse, "pool-list": cmd_pool_list, "pool": cmd_pool, "features": cmd_features,
     "alpha158": cmd_alpha158}[a.cmd](a)


if __name__ == "__main__":
    main()
