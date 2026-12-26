"""
data_loader.py — 讀取老師的資料，合併成一張乾淨的長表。

資料夾結構（放在 Baseline/data 底下，跟 V5 一樣）：
    data/fin_pred_data/market/*.csv      訓練資料 2020-01 ~ 2026-08
    data/fin_pred_data/global/global_data.csv
    data/fin_pred_data/info.json         Top50@Y / Top100@Y 股票清單
    data/live_data/market/*.csv          9/1 之後的即時資料（V5 daily_update 維護）
    data/data/market/*.csv               老師網站最新下載（若有）
同一天同一檔若多個來源都有，優先順序：data/data > live_data > fin_pred_data。

處理：
    * 去掉預測日的佔位列（所有欄位 = -1）
    * 去掉假交易日（幾乎所有股票 收盤 = 開盤，例如颱風假）
    * TX_OI = 0 視為缺值
    * y 欄位只保留作為對照，絕對不能當特徵（那是當天的答案）
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd

SOURCES = [("fin_pred_data", 0), ("live_data", 1), ("data", 2)]   # 數字越大優先權越高

COLMAP = {
    "etl:adj_close": "close", "etl:adj_open": "open", "etl:adj_high": "high", "etl:adj_low": "low",
    "price:成交筆數": "trades", "price:成交金額": "amount", "price:成交股數": "volume",
    "foreign_investors_shareholding:全體外資及陸資持股比率": "fhold",
    "institutional_investors_trading_summary:外陸資買賣超股數(不含外資自營商)": "f_net",
    "institutional_investors_trading_summary:投信買賣超股數": "trust_net",
    "institutional_investors_trading_summary:自營商買賣超股數(自行買賣)": "dself_net",
    "institutional_investors_trading_summary:自營商買賣超股數(避險)": "dhedge_net",
    "RSI": "rsi", "SMA": "sma", "MACD": "macd", "ATR": "atr",
    "BBANDS_upper": "bbu", "BBANDS_mid": "bbm", "BBANDS_lower": "bbl",
}
RAW_COLS = list(COLMAP.values())
GLOBAL_MAP = {"^VIX": "vix", "^IXIC": "ixic", "^GSPC": "gspc", "^TWII": "twii", "^KS11": "ks11", "TX_OI": "tx_oi"}


def resolve_data_dir(data_dir: str) -> str:
    """找出真正含有 fin_pred_data / live_data 的資料夾（整包 V5 data 複製進來時會多一層 data/data）。"""
    cand = [data_dir] + [os.path.join(data_dir, *["data"] * k) for k in (1, 2)]
    for d in cand:
        if any(os.path.isdir(os.path.join(d, s, "market")) for s in ("fin_pred_data", "live_data")):
            if d != data_dir:
                print(f"[data] 資料根目錄自動改為 {d}")
            return d
    return data_dir


def _read(path: str) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def load_universe(data_dir: str, universe: str = "50") -> list[str] | None:
    """回傳股票清單；找不到 info.json 就回傳 None（= 用所有檔案）。"""
    if universe == "all":
        return None
    data_dir = resolve_data_dir(data_dir)
    for src, _ in SOURCES:
        f = os.path.join(data_dir, src, "info.json")
        if os.path.exists(f):
            with open(f, encoding="utf-8") as fh:
                info = json.load(fh)
            key = "Top50@Y" if universe == "50" else "Top100@Y"
            if key in info:
                return [str(s) for s in info[key]]
    print(f"[data] 找不到 info.json，universe={universe} 改用全部股票")
    return None


def load_market(data_dir: str, stocks: list[str] | None = None, verbose: bool = True) -> pd.DataFrame:
    data_dir = resolve_data_dir(data_dir)
    frames = []
    for src, prio in SOURCES:
        files = sorted(glob.glob(os.path.join(data_dir, src, "market", "*.csv")))
        for f in files:
            code = os.path.splitext(os.path.basename(f))[0]
            if stocks is not None and code not in stocks:
                continue
            df = _read(f)
            df["stock"] = code
            df["_prio"] = prio
            frames.append(df)
        if verbose and files:
            print(f"[data] {src}/market: {len(files)} 個檔案")
    if not frames:
        raise FileNotFoundError(f"在 {data_dir}/(fin_pred_data|live_data|data)/market/ 找不到任何 csv")

    df = pd.concat(frames, ignore_index=True).rename(columns=COLMAP)
    df["date"] = pd.to_datetime(df["date"])
    for c in RAW_COLS + ["y"]:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # 預測日的佔位列：價格欄位 = -1
    placeholder = (df["close"] == -1) & (df["open"] == -1)
    if placeholder.any() and verbose:
        print(f"[data] 去掉 {placeholder.sum()} 列佔位列（預測日 {sorted(df.loc[placeholder, 'date'].dt.date.unique())}）")
    df = df[~placeholder]

    df = (df.sort_values(["stock", "date", "_prio"])
            .drop_duplicates(["stock", "date"], keep="last")
            .drop(columns="_prio").reset_index(drop=True))
    df = drop_holidays(df, verbose)
    df["r"] = df["close"] / df["open"] - 1        # 比賽的 target（當天開盤到收盤）
    if verbose:
        print(f"[data] market: {df['stock'].nunique()} 檔, {df['date'].nunique()} 天, "
              f"{df['date'].min().date()} ~ {df['date'].max().date()}")
    return df


def drop_holidays(df: pd.DataFrame, verbose=True, min_share=0.9, min_stocks=20) -> pd.DataFrame:
    flat = (df["close"] == df["open"]).groupby(df["date"]).mean()
    size = df.groupby("date").size()
    bad = flat[(flat >= min_share) & (size >= min(min_stocks, df["stock"].nunique()))].index
    if len(bad):
        if verbose:
            print(f"[data] 去掉 {len(bad)} 個假交易日: {[d.date().isoformat() for d in bad]}")
        df = df[~df["date"].isin(bad)].reset_index(drop=True)
    return df


def load_global(data_dir: str, verbose: bool = True) -> pd.DataFrame:
    data_dir = resolve_data_dir(data_dir)
    frames = []
    for src, prio in SOURCES:
        f = os.path.join(data_dir, src, "global", "global_data.csv")
        if os.path.exists(f):
            g = _read(f)
            g["_prio"] = prio
            frames.append(g)
    if not frames:
        raise FileNotFoundError(f"在 {data_dir} 底下找不到 global/global_data.csv")
    g = pd.concat(frames, ignore_index=True).rename(columns=GLOBAL_MAP)
    g["date"] = pd.to_datetime(g["date"])
    for c in GLOBAL_MAP.values():
        g[c] = pd.to_numeric(g[c], errors="coerce")
    g = g[~(g[list(GLOBAL_MAP.values())] == -1).all(axis=1)]          # 佔位列
    g = (g.sort_values(["date", "_prio"]).drop_duplicates("date", keep="last")
          .drop(columns="_prio").reset_index(drop=True))
    n0 = int((g["tx_oi"] == 0).sum())
    g.loc[g["tx_oi"] == 0, "tx_oi"] = np.nan                         # 0 是缺值，不是真的 0
    if verbose:
        print(f"[data] global: {len(g)} 天, {g['date'].min().date()} ~ {g['date'].max().date()}"
              + (f"（TX_OI = 0 有 {n0} 天，已設為缺值）" if n0 else ""))
    return g
