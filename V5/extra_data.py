"""
extra_data.py — 抓取「台股開盤前已知」的額外資料（只負責抓取，不做特徵）

輸出一張長表 raw_long.csv，欄位：source, field, date, value
  - date 一律是「該市場自己的當地交易日」，不做任何位移。
  - 什麼時候可以用（avail_ts）由 extra_features.py 的規則決定，這裡不處理，
    這樣「抓取」和「防洩漏」兩件事就分開，好檢查。

來源
----
1. Yahoo Finance（yfinance）
   ^N225 / ^KS11   : Open、Close   → 算日韓「當日開盤跳空」（只會用到當日 Open）
   ^SOX ^IXIC TSM  : Close         → 費半、那斯達克、台積電 ADR
   ^TNX DX-Y.NYB   : Close         → 美債 10 年殖利率、美元指數
   TWD=X           : Close         → 美元兌新台幣
   2330.TW         : Close（不還原）→ 只用來算 ADR 溢價
2. 期交所（TAIFEX）期貨每日交易行情，商品 TX
   一般盤：收盤價、成交量；盤後（夜盤）：開高低收
   夜盤從 2017-05-15 開始。

用法
----
    pip install yfinance requests pandas
    python extra_data.py --start 2017-06-01 --out data/extra/raw_long.csv

    # 期交所網站擋爬蟲或格式變了時，可以手動下載 CSV 放進資料夾再讀：
    python extra_data.py --taifex_manual_dir data/extra/taifex_manual

每天實盤：08:30~08:45 之間跑一次（要等日韓開盤後幾分鐘，Yahoo 可能延遲）。
"""
from __future__ import annotations

import argparse
import glob
import io
import os
import time

import numpy as np
import pandas as pd

YF_TICKERS: dict[str, list[str]] = {
    "^N225": ["Open", "Close"],
    "^KS11": ["Open", "Close"],
    "^SOX": ["Close"],
    "^IXIC": ["Close"],
    "TSM": ["Close"],
    "^TNX": ["Close"],
    "DX-Y.NYB": ["Close"],
    "TWD=X": ["Close"],
    "2330.TW": ["Close"],
}

TAIFEX_URL = "https://www.taifex.com.tw/cht/3/futDataDown"
UA = {"User-Agent": "Mozilla/5.0 (course project; daily data download)"}


# ----------------------------------------------------------------------------
# 1. Yahoo Finance
# ----------------------------------------------------------------------------
def fetch_yfinance(start: str, end: str | None = None) -> pd.DataFrame:
    import yfinance as yf

    end = end or (pd.Timestamp.today().normalize() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    rows = []
    for tk, fields in YF_TICKERS.items():
        h = None
        for attempt in range(3):
            try:
                # auto_adjust=False：Close 是「未還原」收盤，ADR 溢價要用這個
                h = yf.download(tk, start=start, end=end, auto_adjust=False,
                                progress=False, actions=False, threads=False)
                if h is not None and len(h):
                    break
            except Exception as e:  # 網路錯誤就重試
                print(f"  [yf] {tk} 第 {attempt + 1} 次失敗：{e}")
            time.sleep(2)
        if h is None or len(h) == 0:
            print(f"  [yf] ⚠ {tk} 抓不到資料，略過")
            continue
        if isinstance(h.columns, pd.MultiIndex):        # 新版 yfinance：(Price, Ticker)
            h.columns = h.columns.get_level_values(0)
        idx = pd.to_datetime(h.index)
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        h.index = idx.normalize()
        h = h[~h.index.duplicated(keep="last")]
        for f in fields:
            rows.append(pd.DataFrame({"source": tk, "field": f,
                                      "date": h.index, "value": h[f].astype(float).values}))
        print(f"  [yf] {tk:<9} {h.index.min().date()} ~ {h.index.max().date()}  {len(h)} 列")

        # 品質檢查：Yahoo 有些指數的歷史 Open 其實是「前一日收盤」複製過來的
        if "Open" in fields:
            prev_c = h["Close"].shift(1)
            same = (np.abs(h["Open"] / prev_c - 1) < 1e-7).mean()
            flag = "  ← 偏高！Open 可能不可靠，請抽查" if same > 0.05 else ""
            print(f"        Open == 前日 Close 的比例：{same:.1%}{flag}")
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["source", "field", "date", "value"])


# ----------------------------------------------------------------------------
# 2. 期交所 TX
# ----------------------------------------------------------------------------
def _fetch_taifex_range(s: pd.Timestamp, e: pd.Timestamp) -> str:
    import requests

    data = {
        "down_type": "1", "commodity_id": "TX", "commodity_id2": "",
        "queryStartDate": s.strftime("%Y/%m/%d"), "queryEndDate": e.strftime("%Y/%m/%d"),
    }
    last_err = None
    for attempt in range(5):
        try:
            r = requests.post(TAIFEX_URL, data=data, headers=UA, timeout=60)
            if r.status_code == 429 or r.status_code >= 500:
                raise requests.HTTPError(f"HTTP {r.status_code}")
            r.raise_for_status()
            break
        except (requests.HTTPError, requests.ConnectionError, requests.Timeout) as e:
            last_err = e
            wait = 10 * 2 ** attempt                     # 10, 20, 40, 80, 160 秒
            print(f"    第 {attempt + 1} 次失敗（{e}），{wait} 秒後重試")
            time.sleep(wait)
    else:
        raise RuntimeError(f"重試 5 次仍失敗：{last_err}")
    text = r.content.decode("cp950", errors="replace")
    if "交易日期" not in text[:200]:
        raise RuntimeError(f"期交所回傳的不是 CSV（可能被擋或參數改了）：{text[:200]!r}")
    return text


def fetch_taifex(start: str, cache_dir: str, sleep: float = 3.0) -> list[str]:
    """一次抓一個月（期交所有區間上限），歷史月份快取起來不重抓。"""
    os.makedirs(cache_dir, exist_ok=True)
    today = pd.Timestamp.today().normalize()
    months = pd.period_range(pd.Timestamp(start), today, freq="M")
    recent = {today.to_period("M"), (today - pd.offsets.MonthBegin(1)).to_period("M")}
    texts, failed = [], []
    for p in months:
        path = os.path.join(cache_dir, f"TX_{p.strftime('%Y%m')}.csv")
        if os.path.exists(path) and p not in recent:
            with open(path, encoding="utf-8") as f:
                texts.append(f.read())
            continue
        s, e = p.start_time, min(p.end_time.normalize(), today)
        print(f"  [taifex] 下載 {s.date()} ~ {e.date()}")
        try:
            text = _fetch_taifex_range(s, e)
        except Exception as err:
            print(f"  [taifex] ⚠ {p} 放棄：{err}")
            failed.append(str(p))
            time.sleep(30)
            continue
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        texts.append(text)
        time.sleep(sleep)
    if failed:
        print(f"\n  [taifex] ⚠⚠ 以下月份沒抓到，夜盤特徵在這些月份會是 NaN：{failed}\n"
              f"           直接再跑一次即可補抓（已成功的月份有快取，不會重抓）\n")
    return texts


def _pick(df: pd.DataFrame, name: str) -> str | None:
    for c in df.columns:
        if c == name:
            return c
    return None


def parse_taifex_csv(text: str) -> pd.DataFrame:
    """期交所 CSV → (date, expiry, session, open, high, low, close, volume)，只留 TX 月合約。"""
    df = pd.read_csv(io.StringIO(text), dtype=str, index_col=False)
    df.columns = [str(c).strip() for c in df.columns]
    col = {k: _pick(df, k) for k in
           ["交易日期", "契約", "到期月份(週別)", "開盤價", "最高價", "最低價", "收盤價", "成交量", "交易時段"]}
    missing = [k for k, v in col.items() if v is None and k != "交易時段"]
    if missing:
        raise RuntimeError(f"期交所 CSV 缺少欄位 {missing}，實際欄位：{list(df.columns)}")
    out = pd.DataFrame({
        "date": pd.to_datetime(df[col["交易日期"]].str.strip(), format="%Y/%m/%d", errors="coerce"),
        "contract": df[col["契約"]].str.strip(),
        "expiry": df[col["到期月份(週別)"]].str.strip(),
        "session": (df[col["交易時段"]].str.strip() if col["交易時段"] else "一般"),
    })
    for k, name in [("open", "開盤價"), ("high", "最高價"), ("low", "最低價"),
                    ("close", "收盤價"), ("volume", "成交量")]:
        out[k] = pd.to_numeric(df[col[name]].str.strip().replace({"-": np.nan, "": np.nan}),
                               errors="coerce")
    out = out[(out["contract"] == "TX") & out["date"].notna()]
    # 只留月合約：排除價差（含 /）與週合約（含 W）
    out = out[~out["expiry"].str.contains("/|W", regex=True, na=True)]
    return out.reset_index(drop=True)


def normalize_taifex(tx: pd.DataFrame) -> pd.DataFrame:
    """把夜盤的日期統一成「夜盤開始的那個交易日 D」（D 15:00 → D+1 05:00）。

    期交所的夜盤日期標法不確定（標開始日，或標所屬的下一交易日），
    所以用資料自己判斷：夜盤開盤價應該最接近「同合約、D 日一般盤收盤價」。
    """
    day = tx[tx["session"] == "一般"]
    night = tx[tx["session"] == "盤後"].copy()
    if night.empty:
        print("  [taifex] ⚠ 沒有夜盤資料")
        return _taifex_to_long(day, night)

    day_close = day.set_index(["date", "expiry"])["close"]
    day_close = day_close[~day_close.index.duplicated(keep="last")]
    day_dates = pd.DatetimeIndex(sorted(day["date"].unique()))

    def _ref(dates: pd.Series) -> pd.Series:
        keys = pd.MultiIndex.from_arrays([dates.values, night["expiry"].values])
        return pd.Series(day_close.reindex(keys).values, index=night.index)

    # 假設 A：標的是開始日 D
    err_a = (night["open"] / _ref(night["date"]) - 1).abs().median()
    # 假設 B：標的是下一交易日 → D = 標示日期之前最近的一般盤交易日
    pos = day_dates.searchsorted(night["date"].values, side="left") - 1
    cand = day_dates.values[np.clip(pos, 0, None)]
    prev = pd.Series(np.where(pos >= 0, cand, np.datetime64("NaT", "ns")), index=night.index)
    err_b = (night["open"] / _ref(prev) - 1).abs().median()

    print(f"  [taifex] 夜盤日期慣例判斷：標開始日誤差 {err_a:.5f}，標下一交易日誤差 {err_b:.5f}")
    if err_b < err_a:
        night["date"] = prev
        print("           → 採用「標下一交易日」，已改成開始日 D")
    else:
        print("           → 採用「標開始日」，日期不動")
    night = night[night["date"].notna()]
    return _taifex_to_long(day, night)


def _taifex_to_long(day: pd.DataFrame, night: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for frame, prefix, fields in [(day, "day", ["close", "volume"]),
                                  (night, "night", ["open", "high", "low", "close"])]:
        for f in fields:
            rows.append(pd.DataFrame({
                "source": "TX", "field": f"{prefix}_{f}@" + frame["expiry"].astype(str),
                "date": frame["date"].values, "value": frame[f].values}))
    out = pd.concat(rows, ignore_index=True)
    return out.drop_duplicates(["source", "field", "date"], keep="last")


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2017-06-01", help="含暖身期，60 日視窗需要往前多抓")
    ap.add_argument("--out", default="data/extra/raw_long.csv")
    ap.add_argument("--taifex_cache", default="data/extra/taifex_cache")
    ap.add_argument("--taifex_manual_dir", default=None, help="手動下載的期交所 CSV 資料夾")
    ap.add_argument("--skip_yf", action="store_true")
    ap.add_argument("--skip_taifex", action="store_true")
    args = ap.parse_args()

    parts = []
    if not args.skip_yf:
        print("[1/2] Yahoo Finance")
        parts.append(fetch_yfinance(args.start))
    if not args.skip_taifex:
        print("[2/2] 期交所 TX")
        if args.taifex_manual_dir:
            texts = []
            for p in sorted(glob.glob(os.path.join(args.taifex_manual_dir, "*.csv"))):
                with open(p, "rb") as f:
                    raw = f.read()
                for enc in ("utf-8-sig", "cp950"):
                    try:
                        texts.append(raw.decode(enc))
                        break
                    except UnicodeDecodeError:
                        continue
        else:
            texts = fetch_taifex(args.start, args.taifex_cache)
        tx = pd.concat([parse_taifex_csv(t) for t in texts], ignore_index=True)
        tx = tx.drop_duplicates(["date", "expiry", "session"], keep="last")
        print(f"  [taifex] {tx['date'].min().date()} ~ {tx['date'].max().date()}，"
              f"一般盤 {int((tx.session == '一般').sum())} 列，夜盤 {int((tx.session == '盤後').sum())} 列")
        parts.append(normalize_taifex(tx))

    raw = pd.concat(parts, ignore_index=True)
    raw["date"] = pd.to_datetime(raw["date"]).dt.normalize()
    raw = raw.dropna(subset=["value"]).sort_values(["source", "field", "date"])
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    raw.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"[輸出] {args.out}  ({len(raw)} 列)")


if __name__ == "__main__":
    main()