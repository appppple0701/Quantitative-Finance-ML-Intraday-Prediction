# -*- coding: utf-8 -*-
"""
twcrawl.py - polite crawler for the extra Taiwan-stock data used by V5
======================================================================

Only DOWNLOADS raw data into a cache (data/crawl/raw/...). Turning it into leak-free features is
done by twbuild.py, so "fetching" and "timing / leakage" stay separate and easy to audit.

Tiers
-----
  1  finer chips      : margin & short balance, securities-lending (SBL) short sales, day trading
  2  bigger universe  : all-stock daily quotes, institutional flows, foreign holding, stock list,
                        adjusted prices (yfinance) for a liquid pool of extra stocks (training only)
  3  stock pre-open   : ADRs (TSM/UMC/ASX/CHT) and US sector ETFs mapped to Taiwan industries
  4  experimental     : valuation (PE/PB/yield), monthly revenue (MOPS), ex-dividend dates,
                        attention / disposition notices, TAIFEX institutional futures OI and
                        put/call ratio, TDCC shareholder distribution (latest snapshot only)

Being a good citizen (and not getting blocked)
----------------------------------------------
  * one request at a time per host; base gap 4 s with +-40 % jitter (TWSE asks for <= ~3 req / 5 s)
  * AIMD delay: every "blocked" answer (HTTP 403/429/503, or an HTML page where JSON was expected)
    DOUBLES the gap for that host and triggers an escalating cool-down (1 / 3 / 10 / 30 min);
    successes shrink the gap only slowly (x0.97), never below the floor.
    The learned gap is saved to state.json, so the next run starts where the last one ended.
  * random "coffee breaks" (20-60 s every 40-80 requests) and an hourly request cap per host
  * after too many consecutive blocks for a host, that host is parked for the run (no hammering)
  * everything is cached (gzip) -> safe to stop with Ctrl-C and resume; recent "no data" days are
    re-checked on the next run (data may simply not be published yet)
  * no proxies, no CAPTCHA tricks - just a slow, consistent, browser-like client

Usage
-----
  pip install requests pandas lxml yfinance
  python twcrawl.py universe                              # stock list + industries (needed by tiers 2/3)
  python twcrawl.py probe                                 # 1 request per source: does each endpoint still work?
  python twcrawl.py crawl --tiers 1,2 --start 2017-01-01  # daily all-stock data (long: ~250 req/yr/source)
  python twcrawl.py crawl --tiers 4 --start 2017-01-01
  python twcrawl.py yf --what preopen --start 2017-01-01  # tier 3 (ADRs, sector ETFs, FX)
  python twbuild.py parse && python twbuild.py pool-list --top 300
  python twcrawl.py yf --what pool --start 2017-01-01     # tier 2 adjusted prices for the pool
  python twcrawl.py status                                # cache coverage + learned delays
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import glob
import gzip
import io
import json
import os
import random
import re
import sys
import time
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import pandas as pd


def comp_files(data_dir, pattern):
    """Market files of the competition layout only (fin_pred_data + live_data), never data/data/ downloads."""
    out = []
    for sub in ("fin_pred_data", "live_data"):
        out += glob.glob(os.path.join(data_dir, sub, "market", pattern))
    return out

ROOT = "data/crawl"
RAW = os.path.join(ROOT, "raw")
STATE = os.path.join(ROOT, "state.json")

UAS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/129.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:131.0) Gecko/20100101 Firefox/131.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.6 Safari/605.1.15",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/129.0.0.0 Safari/537.36 Edg/129.0.0.0",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36",
]
REFERER = {
    "www.twse.com.tw": "https://www.twse.com.tw/zh/index.html",
    "www.tpex.org.tw": "https://www.tpex.org.tw/zh-tw/index.html",
    "www.taifex.com.tw": "https://www.taifex.com.tw/cht/index",
    "mopsov.twse.com.tw": "https://mopsov.twse.com.tw/mops/web/index",
    "mops.twse.com.tw": "https://mops.twse.com.tw/mops/web/index",
    "isin.twse.com.tw": "https://isin.twse.com.tw/isin/",
}
# hosts that need a slower pace than the default (MOPS blocks quickly)
HOST_MIN_DELAY = {"mopsov.twse.com.tw": 12.0, "mops.twse.com.tw": 12.0}
NO_DATA_HINTS = ("沒有符合", "查無", "無資料", "no data", "查詢日期", "非交易日", "尚未")
BLOCK_HINTS = ("過於頻繁", "too many requests", "access denied", "您的連線已被", "request rejected")


# ======================================================================================
# HTTP client
# ======================================================================================
class HostParked(Exception):
    """Too many consecutive blocks for a host: stop using it for this run."""


class HostCooling(Exception):
    """The host blocked us: it is cooling down; serve other hosts meanwhile and retry this task later."""


class BadEndpoint(Exception):
    """The URL answered, but not with the expected kind of content (404 / wrong page)."""


@dataclass
class HostState:
    delay: float = 4.0
    last: float = 0.0
    n: int = 0
    next_break: int = 60
    consec_blocks: int = 0
    blocks_total: int = 0
    stamps: collections.deque = field(default_factory=lambda: collections.deque(maxlen=5000))
    parked: bool = False
    cooldown_until: float = 0.0


class PoliteClient:
    def __init__(self, base_delay=4.0, min_delay=3.0, max_delay=90.0, jitter=0.4, max_attempts=6,
                 cooldowns=(60, 180, 600, 1800), park_after=5, hourly_cap=700,
                 breaks=((40, 80), (20, 60)), base_override: dict | None = None, quiet=False, defer=False):
        import requests
        self._requests = requests
        self.base_delay, self.min_delay, self.max_delay = base_delay, min_delay, max_delay
        self.jitter, self.max_attempts, self.cooldowns = jitter, max_attempts, cooldowns
        self.park_after, self.hourly_cap, self.breaks = park_after, hourly_cap, breaks
        self.base_override = base_override or {}
        self.quiet = quiet
        self.defer = defer          # True inside crawl(): a block cools down only that host
        self.hosts: dict[str, HostState] = {}
        self.wrong_dates: dict[str, int] = {}
        self._new_session()
        self._load_state()

    # ---------- state ----------
    def _load_state(self):
        if os.path.exists(STATE):
            try:
                st = json.load(open(STATE, encoding="utf-8"))
                for h, d in st.get("delay", {}).items():
                    self.hosts[h] = HostState(delay=max(self._floor(h), float(d)))
                self.working = st.get("working", {})
                return
            except Exception:
                pass
        self.working = {}

    def save_state(self):
        os.makedirs(ROOT, exist_ok=True)
        st = {"delay": {h: round(s.delay, 2) for h, s in self.hosts.items()}, "working": self.working,
              "saved": dt.datetime.now().isoformat(timespec="seconds")}
        json.dump(st, open(STATE, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    def _new_session(self):
        self.s = self._requests.Session()
        old = getattr(self, "ua", None)
        self.ua = random.choice([u for u in UAS if u != old])

    def _floor(self, host) -> float:
        return max(self.min_delay, HOST_MIN_DELAY.get(host, 0.0))

    def host_state(self, host) -> HostState:
        if host not in self.hosts:
            self.hosts[host] = HostState(delay=max(self.base_delay, self._floor(host)))
        return self.hosts[host]

    def log(self, *a):
        if not self.quiet:
            print(*a, flush=True)

    # ---------- pacing ----------
    def next_ready(self, host) -> float:
        hs = self.host_state(host)
        return max(hs.last + hs.delay, hs.cooldown_until)

    def _pace(self, host):
        hs = self.host_state(host)
        if hs.parked:
            raise HostParked(host)
        gap = hs.delay * random.uniform(1 - self.jitter, 1 + self.jitter)
        wait = max(hs.last + gap, hs.cooldown_until) - time.time()
        if wait > 0:
            time.sleep(wait)
        # hourly cap
        now = time.time()
        while hs.stamps and now - hs.stamps[0] > 3600:
            hs.stamps.popleft()
        if len(hs.stamps) >= self.hourly_cap:
            pause = 3600 - (now - hs.stamps[0]) + random.uniform(5, 30)
            self.log(f"   [pace] {host}: hourly cap {self.hourly_cap} reached, pausing {pause / 60:.1f} min")
            time.sleep(max(0, pause))
        # coffee break
        if hs.n >= hs.next_break:
            pause = random.uniform(*self.breaks[1])
            self.log(f"   [pace] {host}: short break {pause:.0f}s after {hs.n} requests")
            time.sleep(pause)
            hs.next_break = hs.n + random.randint(*self.breaks[0])

    def _url(self, url):
        for a, b in self.base_override.items():
            if url.startswith(a):
                return b + url[len(a):]
        return url

    # ---------- request ----------
    def fetch(self, url, params=None, data=None, method="GET", kind="json", classify=None,
              discovering=False):
        """Returns ("ok"|"empty", payload). payload: dict (json) / str (text) / bytes.
        classify(payload) -> "ok" | "empty" | "blocked" (content-level check).
        discovering=True: a non-matching answer means "wrong URL" (BadEndpoint), not a block."""
        host = urlsplit(url).netloc
        hs = self.host_state(host)
        real = self._url(url)
        for attempt in range(1, self.max_attempts + 1):
            self._pace(host)
            headers = {"User-Agent": self.ua, "Accept-Language": "zh-TW,zh;q=0.9,en;q=0.6",
                       "Referer": REFERER.get(host, f"https://{host}/"),
                       "Accept": "application/json, text/javascript, */*; q=0.01" if kind == "json"
                       else "text/html,application/xhtml+xml,*/*;q=0.8"}
            outcome, payload, why, snippet = "error", None, "", ""
            try:
                r = self.s.request(method, real, params=params, data=data, headers=headers, timeout=40)
                hs.last, hs.n = time.time(), hs.n + 1
                hs.stamps.append(hs.last)
                if r.status_code in (403, 429, 503):
                    outcome, why = "blocked", f"HTTP {r.status_code}"
                elif r.status_code == 404:
                    raise BadEndpoint(f"HTTP 404 {real}")
                elif r.status_code >= 500:
                    outcome, why = "error", f"HTTP {r.status_code}"
                else:
                    payload, outcome, why = self._decode(r, kind)
                    if outcome == "ok" and classify is not None:
                        outcome = classify(payload)
                        why = "content check"
                        snippet = re.sub(r"<[^>]+>|\s+", " ", str(payload))[:90].strip()
            except BadEndpoint:
                raise
            except self._requests.RequestException as e:
                hs.last = time.time()
                outcome, why = "error", type(e).__name__

            if outcome in ("ok", "empty", "wrong_date"):
                hs.consec_blocks = 0
                hs.delay = max(self._floor(host), hs.delay * 0.97)
                return outcome, payload
            if outcome == "wrong" or (outcome == "blocked" and why == "content check"):
                if why == "content check" and not discovering:
                    why = f"content check, page says: {snippet!r}"
                if discovering:                    # URL not yet known to work -> just a wrong URL
                    raise BadEndpoint(f"{why}: {real}")
                outcome = "blocked"                # known-good URL now returns a page -> anti-bot
            if outcome == "blocked":
                hs.consec_blocks += 1
                hs.blocks_total += 1
                hs.delay = min(self.max_delay, hs.delay * 2)
                if hs.consec_blocks >= self.park_after:
                    hs.parked = True
                    self.save_state()
                    raise HostParked(f"{host}: {hs.consec_blocks} blocks in a row - parked for this run")
                cd = self.cooldowns[min(hs.consec_blocks - 1, len(self.cooldowns) - 1)] * random.uniform(1, 1.3)
                self.log(f"   [blocked] {host} ({why}). gap -> {hs.delay:.1f}s, cooling down {cd / 60:.1f} min "
                         f"(block #{hs.consec_blocks})" + (" - other sites continue" if self.defer else ""))
                self.save_state()
                self._new_session()           # fresh cookies + another browser string
                if self.defer:
                    hs.cooldown_until = time.time() + cd
                    raise HostCooling(host)
                time.sleep(cd)
            else:  # transient error
                wait = min(300, 5 * 2 ** attempt) * random.uniform(1, 1.5)
                hs.delay = min(self.max_delay, max(self._floor(host), hs.delay * 1.3))
                self.log(f"   [retry] {host} {why}; attempt {attempt}/{self.max_attempts}, waiting {wait:.0f}s")
                time.sleep(wait)
        raise RuntimeError(f"giving up on {real} after {self.max_attempts} attempts")

    @staticmethod
    def _decode(r, kind):
        raw = r.content
        if kind == "bytes":
            return raw, "ok", ""
        text = None
        for enc in ("utf-8", "cp950", "big5"):
            try:
                text = raw.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        if text is None:
            text = raw.decode("utf-8", errors="replace")
        low = text[:3000].lower()
        if any(h in low for h in BLOCK_HINTS):
            return text, "blocked", "block text"
        if kind == "json":
            t = text.lstrip()
            if t.startswith("<"):
                return text, "wrong", "HTML instead of JSON"
            try:
                return json.loads(t), "ok", ""
            except ValueError:
                return text, "wrong", "not JSON"
        return text, "ok", ""


# ======================================================================================
# JSON table helpers (shared with twbuild.py)
# ======================================================================================
def extract_tables(js) -> list[tuple[str, list, list]]:
    """Find every (title, fields, rows) table in TWSE / TPEx JSON (old & new formats)."""
    out = []
    if isinstance(js, list):
        for x in js:
            out += extract_tables(x)
        return out
    if not isinstance(js, dict):
        return out
    if isinstance(js.get("fields"), list) and isinstance(js.get("data"), list):
        out.append((str(js.get("title", "")), _with_groups(js["fields"], js.get("groups")), js["data"]))
    for k, v in js.items():                       # old MI_INDEX: fields9 / data9 ...
        m = re.fullmatch(r"fields(\d+)", k)
        if m and isinstance(js.get(f"data{m.group(1)}"), list):
            out.append((str(js.get(f"subtitle{m.group(1)}", "")), v, js[f"data{m.group(1)}"]))
    if isinstance(js.get("aaData"), list):        # old TPEx
        fields = js.get("fields") or js.get("columns") or []
        out.append((str(js.get("reportTitle", "")), fields, js["aaData"]))
    for key in ("tables", "Tables"):
        if isinstance(js.get(key), list):
            for t in js[key]:
                out += extract_tables(t)
    return out


def _with_groups(fields, groups):
    """Prefix field names with their group title (e.g. 融資 + 今日餘額 -> 融資今日餘額) when the JSON
    describes column groups, so duplicated names like 今日餘額 become unambiguous."""
    if not isinstance(groups, list) or not groups:
        return fields
    names = [str(f) for f in fields]
    spans = [(g.get("start"), int(g.get("span", 0) or 0), str(g.get("title", ""))) for g in groups if isinstance(g, dict)]
    if not spans:
        return fields
    if not all(st is not None for st, _, _ in spans):
        return fields                       # positions not given: never guess, rely on occurrence rules
    starts = [int(st) for st, _, _ in spans]
    for st, (_, sp, title) in zip(starts, spans):
        for i in range(max(0, st), min(len(names), st + sp)):
            if title and not names[i].startswith(title):
                names[i] = title + names[i]
    return names


def pick_table(js, must: list[str]):
    best = None
    for title, fields, rows in extract_tables(js):
        f = " ".join(str(x) for x in fields) + " " + title
        if all(m in f for m in must) and rows:
            if best is None or len(rows) > len(best[2]):
                best = (title, fields, rows)
    return best


def _to_date(x):
    s = re.sub(r"<[^>]+>", "", str(x)).strip()
    m = re.match(r"^(\d{2,3})\D(\d{1,2})\D(\d{1,2})", s)
    if m and int(m.group(1)) < 1911:
        return dt.date(int(m.group(1)) + 1911, int(m.group(2)), int(m.group(3)))
    m = re.match(r"^(\d{4})\D?(\d{1,2})\D?(\d{1,2})", s)
    if m:
        try:
            return dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None
    return None


def payload_date(js):
    """The date the site says this payload is for (top-level 'date', else a table's 'date')."""
    if not isinstance(js, dict):
        return None
    cands = [js.get("date"), js.get("reportDate")] + \
            [t.get("date") for t in (js.get("tables") or []) if isinstance(t, dict)]
    for c in cands:
        if c:
            d = _to_date(c)
            if d is not None:
                return d
    return None


def _flat(text) -> str:
    """Page text without tags, &nbsp; and whitespace (headers like 公司<br>代號 -> 公司代號)."""
    return re.sub(r"<[^>]+>|&nbsp;|[\s\u3000]", "", str(text))


def _text_status(tx, must) -> str:
    flat = _flat(tx)
    if all(_flat(k) in flat for k in must):
        return "ok"
    return "empty" if any(h in flat for h in NO_DATA_HINTS) else "blocked"


def payload_status(js, must) -> str:
    if not isinstance(js, (dict, list)):
        return "blocked"
    t = pick_table(js, must)
    if t is not None:
        return "ok"
    stat = json.dumps(js, ensure_ascii=False)[:400] if isinstance(js, (dict, list)) else ""
    if any(h in stat for h in NO_DATA_HINTS) or isinstance(js, dict):
        return "empty"
    return "blocked"


# ======================================================================================
# Sources
# ======================================================================================
@dataclass
class Source:
    name: str
    tier: int
    host: str
    candidates: list            # [(method, url, params or data dict)] with {tokens}
    must: list                  # keywords the wanted table's fields must contain
    columns: dict               # std name -> [(keyword, occurrence), ...] (first match wins)
    freq: str = "daily"         # daily | month_range | monthly | snapshot
    kind: str = "json"
    verified: bool = True
    note: str = ""
    n_fields: int | None = None   # parse only tables with exactly this many columns (layout guard)


def _c(*alts):
    """column alternatives: _c('A', ('B', 1)) -> [('A', 0), ('B', 1)]"""
    return [a if isinstance(a, tuple) else (a, 0) for a in alts]


TW = "https://www.twse.com.tw"
TP = "https://www.tpex.org.tw"
SOURCES: dict[str, Source] = {}


def _add(src: Source):
    SOURCES[src.name] = src


# ---------------- tier 1: finer chips ----------------
_add(Source("twse_margin", 1, "www.twse.com.tw", [
    ("GET", TW + "/rwd/zh/marginTrading/MI_MARGN", {"date": "{ymd}", "selectType": "ALL", "response": "json"}),
    ("GET", TW + "/exchangeReport/MI_MARGN", {"date": "{ymd}", "selectType": "ALL", "response": "json"})],
    must=["代號", "今日餘額"],
    columns={"code": _c("代號"),
             "margin_buy": _c("融資買進", ("買進", 0)), "margin_sell": _c("融資賣出", ("賣出", 0)),
             "margin_prev": _c("融資前日餘額", ("前日餘額", 0)), "margin_bal": _c("融資今日餘額", ("今日餘額", 0)),
             "margin_limit": _c("融資限額", ("限額", 0)),
             "short_sell": _c("融券賣出", ("賣出", 1)), "short_buy": _c("融券買進", ("買進", 1)),
             "short_prev": _c("融券前日餘額", ("前日餘額", 1)), "short_bal": _c("融券今日餘額", ("今日餘額", 1)),
             "short_limit": _c("融券限額", ("限額", 1)), "offset": _c("資券互抵")},
    note="units: lots (1,000 shares)"))
_add(Source("tpex_margin", 1, "www.tpex.org.tw", [
    ("GET", TP + "/www/zh-tw/margin/balance", {"date": "{slash}", "response": "json"}),
    ("GET", TP + "/web/stock/margin_trading/margin_balance/margin_bal_result.php", {"l": "zh-tw", "o": "json", "d": "{roc}"})],
    must=["代號", "餘額"],
    columns={"code": _c("代號"),
             "margin_buy": _c("資買", ("買進", 0)), "margin_sell": _c("資賣", ("賣出", 0)),
             "margin_prev": _c("前資餘額", ("前日餘額", 0)), "margin_bal": _c("資餘額", ("今日餘額", 0), ("餘額", 1)),
             "margin_limit": _c("資限額", ("限額", 0)),
             "short_sell": _c("券賣", ("賣出", 1)), "short_buy": _c("券買", ("買進", 1)),
             "short_prev": _c("前券餘額", ("前日餘額", 1)), "short_bal": _c("券餘額", ("今日餘額", 1), ("餘額", 3)),
             "short_limit": _c("券限額", ("限額", 1)), "offset": _c("資券相抵", "資券互抵")},
    verified=False, note="new TPEx route pattern; run probe"))
_add(Source("twse_sbl", 1, "www.twse.com.tw", [
    ("GET", TW + "/rwd/zh/marginTrading/TWT93U", {"date": "{ymd}", "response": "json"}),
    ("GET", TW + "/exchangeReport/TWT93U", {"date": "{ymd}", "response": "json"})],
    must=["代號", "餘額"],
    columns={"code": _c("代號"),
             "sbl_prev": _c("借券賣出前日餘額", ("前日餘額", 1)),
             "sbl_sell": _c("借券賣出當日賣出", "當日賣出"),
             "sbl_return": _c("借券賣出當日還券", "當日還券"),
             "sbl_bal": _c("借券賣出當日餘額", "當日餘額", ("今日餘額", 1))},
    note="units: shares"))
_add(Source("tpex_sbl", 1, "www.tpex.org.tw", [
    ("GET", TP + "/www/zh-tw/margin/sbl", {"date": "{slash}", "response": "json"}),
    ("GET", TP + "/web/stock/margin_trading/margin_sbl/margin_sbl_result.php", {"l": "zh-tw", "o": "json", "d": "{roc}"})],
    must=["代號", "餘額"],
    columns={"code": _c("代號"),
             "sbl_prev": _c("借券賣出前日餘額", ("前日餘額", 1)),
             "sbl_sell": _c("借券賣出當日賣出", "當日賣出", ("賣出", 1)),
             "sbl_return": _c("借券賣出當日還券", "當日還券", "還券"),
             "sbl_bal": _c("借券賣出當日餘額", ("當日餘額", 1))},
    verified=False, note="當日餘額 appears twice: 融券 first, 借券賣出 second"))
_add(Source("twse_daytrade", 1, "www.twse.com.tw", [
    ("GET", TW + "/rwd/zh/dayTrading/TWTB4U", {"date": "{ymd}", "selectType": "All", "response": "json"}),
    ("GET", TW + "/exchangeReport/TWTB4U", {"date": "{ymd}", "selectType": "All", "response": "json"})],
    must=["代號", "成交股數"],
    columns={"code": _c("代號"), "dt_shares": _c("當日沖銷交易成交股數", "成交股數"),
             "dt_buy_amt": _c("買進成交金額"), "dt_sell_amt": _c("賣出成交金額")}))
_add(Source("tpex_daytrade", 1, "www.tpex.org.tw", [
    ("GET", TP + "/www/zh-tw/intraday/stat", {"type": "Daily", "date": "{slash}", "response": "json"}),
    ("GET", TP + "/www/zh-tw/intraday/stat", {"type": "Daily", "sect": "EW", "date": "{slash}", "response": "json"}),
    ("GET", TP + "/www/zh-tw/intraday/stat", {"type": "EW", "date": "{slash}", "response": "json"}),
    ("GET", TP + "/www/zh-tw/intraday/stat", {"sect": "EW", "date": "{slash}", "response": "json"}),
    ("GET", TP + "/www/zh-tw/intraday/stat", {"type": "Daily", "date": "{roc}", "response": "json"}),
    ("GET", TP + "/www/zh-tw/intraday/stat", {"date": "{roc}", "response": "json"}),
    ("GET", TP + "/www/zh-tw/intraday/stat", {"type": "Daily", "date": "{ymd}", "response": "json"}),
    ("GET", TP + "/www/zh-tw/intraday/stat", {"date": "{slash}", "response": "json"}),
    ("GET", TP + "/web/stock/trading/intraday_trading/intraday_trading_list_result.php", {"l": "zh-tw", "o": "json", "d": "{roc}"})],
    must=["代號", "成交股數"],
    columns={"code": _c("代號"), "dt_shares": _c("當日沖銷交易成交股數", "當沖成交股數", "成交股數"),
             "dt_buy_amt": _c("買進成交金額", "買進金額"), "dt_sell_amt": _c("賣出成交金額", "賣出金額")},
    verified=False, note="route intraday/stat confirmed; parameters tried in turn"))

# ---------------- tier 2: bigger universe ----------------
_add(Source("twse_quotes", 2, "www.twse.com.tw", [
    ("GET", TW + "/rwd/zh/afterTrading/MI_INDEX", {"date": "{ymd}", "type": "ALLBUT0999", "response": "json"}),
    ("GET", TW + "/exchangeReport/MI_INDEX", {"date": "{ymd}", "type": "ALLBUT0999", "response": "json"})],
    must=["代號", "成交股數", "收盤價"],
    columns={"code": _c("證券代號", "代號"), "vol": _c("成交股數"), "trades": _c("成交筆數"),
             "amt": _c("成交金額"), "open": _c("開盤價"), "high": _c("最高價"), "low": _c("最低價"),
             "close": _c("收盤價")}))
_add(Source("tpex_quotes", 2, "www.tpex.org.tw", [
    ("GET", TP + "/www/zh-tw/afterTrading/otc", {"date": "{slash}", "type": "EW", "response": "json"}),
    ("GET", TP + "/www/zh-tw/afterTrading/otc", {"date": "{ymd}", "type": "EW", "response": "json"}),
    ("GET", TP + "/web/stock/aftertrading/daily_close_quotes/stk_quote_result.php", {"l": "zh-tw", "o": "json", "d": "{roc}"})],
    must=["代號", "收盤"],
    columns={"code": _c("代號"), "vol": _c("成交股數"), "trades": _c("成交筆數"), "amt": _c("成交金額"),
             "open": _c("開盤"), "high": _c("最高"), "low": _c("最低"), "close": _c("收盤")},
    verified=False, note="route confirmed (afterTrading/otc), date format tried both ways"))
_add(Source("twse_insti", 2, "www.twse.com.tw", [
    ("GET", TW + "/rwd/zh/fund/T86", {"date": "{ymd}", "selectType": "ALLBUT0999", "response": "json"}),
    ("GET", TW + "/fund/T86", {"date": "{ymd}", "selectType": "ALLBUT0999", "response": "json"})],
    must=["代號", "投信"],
    columns={"code": _c("證券代號", "代號"),
             "f_net": _c("外陸資買賣超股數(不含外資自營商)", "外資買賣超股數", "外陸資買賣超股數"),
             "trust_net": _c("投信買賣超股數"),
             "dself_net": _c("自營商買賣超股數(自行買賣)", "自營商(自行買賣)買賣超股數"),
             "dhedge_net": _c("自營商買賣超股數(避險)", "自營商(避險)買賣超股數")}))
_add(Source("tpex_insti", 2, "www.tpex.org.tw", [
    ("GET", TP + "/www/zh-tw/insti/dailyTrade", {"type": "Daily", "sect": "EW", "date": "{slash}", "response": "json"}),
    ("GET", TP + "/web/stock/3insti/daily_trade/3itrade_hedge_result.php", {"l": "zh-tw", "o": "json", "se": "EW", "t": "D", "d": "{roc}"})],
    must=["代號", "買賣超股數"],
    # groups (unlabeled, verified by sums on 2026-09-15): 0 外資(不含自營) 1 外資自營 2 外資合計
    # 3 投信 4 自營(自行) 5 自營(避險) 6 自營合計, then 三大法人合計
    columns={"code": _c("代號"),
             "f_net": _c(("買賣超股數", 0)), "trust_net": _c(("買賣超股數", 3)),
             "dself_net": _c(("買賣超股數", 4)), "dhedge_net": _c(("買賣超股數", 5))},
    n_fields=24, note="7 unlabeled (買進,賣出,買賣超) groups; parse checks 24 columns"))
_add(Source("twse_qfii", 2, "www.twse.com.tw", [
    ("GET", TW + "/rwd/zh/fund/MI_QFIIS", {"date": "{ymd}", "selectType": "ALLBUT0999", "response": "json"}),
    ("GET", TW + "/fund/MI_QFIIS", {"date": "{ymd}", "selectType": "ALLBUT0999", "response": "json"})],
    must=["代號", "持股比率"],
    columns={"code": _c("證券代號", "代號"), "fhold": _c("全體外資及陸資持股比率", ("持股比率", 0)),
             "shares_out": _c("發行股數")}))

# ---------------- tier 4: experimental ----------------
_add(Source("twse_val", 4, "www.twse.com.tw", [
    ("GET", TW + "/rwd/zh/afterTrading/BWIBBU_d", {"date": "{ymd}", "selectType": "ALL", "response": "json"}),
    ("GET", TW + "/exchangeReport/BWIBBU_d", {"date": "{ymd}", "selectType": "ALL", "response": "json"})],
    must=["代號", "本益比"],
    columns={"code": _c("證券代號", "代號"), "pe": _c("本益比"), "pb": _c("股價淨值比"), "dy": _c("殖利率")}))
_add(Source("tpex_val", 4, "www.tpex.org.tw", [
    ("GET", TP + "/www/zh-tw/afterTrading/peQryDate", {"date": "{slash}", "response": "json"}),
    ("GET", TP + "/web/stock/aftertrading/peratio_analysis/pera_result.php", {"l": "zh-tw", "o": "json", "d": "{roc}"})],
    must=["代號", "本益比"],
    columns={"code": _c("代號"), "pe": _c("本益比"), "pb": _c("股價淨值比"), "dy": _c("殖利率")},
    verified=False))
_add(Source("twse_exdiv", 4, "www.twse.com.tw", [
    ("GET", TW + "/rwd/zh/exRight/TWT49U", {"startDate": "{m_start}", "endDate": "{m_end}", "response": "json"}),
    ("GET", TW + "/exchangeReport/TWT49U", {"strDate": "{m_start}", "endDate": "{m_end}", "response": "json"})],
    must=["代號", "除權息"],
    columns={"exdate": _c("資料日期"), "code": _c("股票代號", "代號"),
             "kind": _c("權/息"), "value": _c("權值+息值", "權值")},
    freq="month_range"))
_add(Source("twse_punish", 4, "www.twse.com.tw", [
    ("GET", TW + "/rwd/zh/announcement/punish", {"startDate": "{m_start}", "endDate": "{m_end}", "response": "json"})],
    must=["代號", "處置"],
    columns={"announce": _c("公布日期"), "code": _c("證券代號", "代號"), "period": _c("處置起迄時間", "處置期間")},
    freq="month_range", verified=False))
_add(Source("tpex_punish", 4, "www.tpex.org.tw", [
    ("GET", TP + "/www/zh-tw/bulletin/disposal", {"startDate": "{m_start_slash}", "endDate": "{m_end_slash}", "response": "json"})],
    must=["代號"],
    columns={"announce": _c("公布日期", "公告日期"), "code": _c("證券代號", "代號"), "period": _c("處置期間", "處置起訖", "起迄")},
    freq="month_range", note="route confirmed by a public sample (startDate/endDate YYYY/MM/DD)"))
_add(Source("twse_notice", 4, "www.twse.com.tw", [
    ("GET", TW + "/rwd/zh/announcement/notice", {"startDate": "{m_start}", "endDate": "{m_end}", "response": "json"})],
    must=["代號"],
    columns={"announce": _c("日期", "公布日期"), "code": _c("證券代號", "代號")},
    freq="month_range", verified=False))
_add(Source("taifex_inst", 4, "www.taifex.com.tw", [
    ("POST", "https://www.taifex.com.tw/cht/3/futContractsDateDown",
     {"queryStartDate": "{m_start_slash}", "queryEndDate": "{m_end_slash}", "commodityId": "TXF"})],
    must=["日期"], columns={}, freq="month_range", kind="text",
    note="CSV (cp950): 3 institutions' TX futures positions"))
_add(Source("taifex_pcr", 4, "www.taifex.com.tw", [
    ("POST", "https://www.taifex.com.tw/cht/3/pcRatioDown",
     {"queryStartDate": "{m_start_slash}", "queryEndDate": "{m_end_slash}"})],
    must=["日期"], columns={}, freq="month_range", kind="text", note="CSV: TXO put/call ratios"))
_add(Source("mops_rev_sii", 4, "mopsov.twse.com.tw", [
    ("GET", "https://mopsov.twse.com.tw/nas/t21/sii/t21sc03_{roc_y}_{m}_0.html", None),
    ("GET", "https://mops.twse.com.tw/nas/t21/sii/t21sc03_{roc_y}_{m}_0.html", None)],
    must=["公司代號"], columns={}, freq="monthly", kind="text", note="listed monthly revenue"))
_add(Source("mops_rev_otc", 4, "mopsov.twse.com.tw", [
    ("GET", "https://mopsov.twse.com.tw/nas/t21/otc/t21sc03_{roc_y}_{m}_0.html", None),
    ("GET", "https://mops.twse.com.tw/nas/t21/otc/t21sc03_{roc_y}_{m}_0.html", None)],
    must=["公司代號"], columns={}, freq="monthly", kind="text", note="OTC monthly revenue"))
_add(Source("tdcc_dist", 4, "opendata.tdcc.com.tw", [
    ("GET", "https://opendata.tdcc.com.tw/getOD.ashx", {"id": "1-5"})],
    must=["證券代號"], columns={}, freq="snapshot", kind="text",
    note="latest week only - history cannot be crawled politely; collect forward from now"))


# ======================================================================================
# Dates & cache
# ======================================================================================
def _tokens(d: dt.date | None = None, month: tuple | None = None) -> dict:
    t = {}
    if d is not None:
        t.update(ymd=d.strftime("%Y%m%d"), slash=d.strftime("%Y/%m/%d"),
                 roc=f"{d.year - 1911}/{d.month:02d}/{d.day:02d}")
    if month is not None:
        y, m = month
        start = dt.date(y, m, 1)
        end = (dt.date(y + (m == 12), m % 12 + 1, 1) - dt.timedelta(days=1))
        t.update(m_start=start.strftime("%Y%m%d"), m_end=end.strftime("%Y%m%d"),
                 m_start_slash=start.strftime("%Y/%m/%d"), m_end_slash=end.strftime("%Y/%m/%d"),
                 roc_y=str(y - 1911), m=str(m))
    return t


def _fill(obj, tok):
    if obj is None:
        return None
    if isinstance(obj, str):
        return obj.format(**tok)
    return {k: _fill(v, tok) for k, v in obj.items()}


def cache_path(src, key, empty=False):
    d = os.path.join(RAW, src)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{key}.empty" if empty else f"{key}.gz")


def is_cached(src, key, recheck_after: dt.date | None = None) -> bool:
    if os.path.exists(cache_path(src, key)):
        return True
    e = cache_path(src, key, empty=True)
    if os.path.exists(e):
        if recheck_after is None:
            return True
        k = dt.datetime.strptime(key[:8].ljust(8, "1"), "%Y%m%d").date()
        return k < recheck_after          # recent empty days get re-checked
    return False


def save_raw(src, key, payload, kind):
    with gzip.open(cache_path(src, key), "wb") as f:
        if kind == "json":
            f.write(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
        elif kind == "text":
            f.write(payload.encode("utf-8"))
        else:
            f.write(payload)
    e = cache_path(src, key, empty=True)
    if os.path.exists(e):
        os.remove(e)


def load_raw(src, key, kind="json"):
    with gzip.open(cache_path(src, key), "rb") as f:
        b = f.read()
    return json.loads(b.decode("utf-8")) if kind == "json" else b.decode("utf-8") if kind == "text" else b


def mark_empty(src, key):
    open(cache_path(src, key, empty=True), "w").close()


def trading_day_guess(start: dt.date, end: dt.date, known_calendar: set | None) -> list:
    """Weekdays; inside the professor's data range, only real trading days."""
    days, d = [], start
    lo = min(known_calendar) if known_calendar else None
    hi = max(known_calendar) if known_calendar else None
    while d <= end:
        if d.weekday() < 5:
            if known_calendar and lo <= d <= hi:
                if d in known_calendar:
                    days.append(d)
            else:
                days.append(d)
        d += dt.timedelta(days=1)
    return days


def professor_calendar(data_dir="data"):
    """Taiwan trading days from the professor's 2330 files (None if not found)."""
    import glob
    tw = set()
    for f in comp_files(data_dir, "2330.csv"):
        tw |= set(pd.to_datetime(pd.read_csv(f, usecols=["date"])["date"]).dt.date)
    return tw or None


# ======================================================================================
# Crawling
# ======================================================================================
def _try_candidates(client: PoliteClient, src: Source, tok: dict):
    """Use the remembered working candidate first; discover otherwise."""
    order = list(range(len(src.candidates)))
    w = client.working.get(src.name)
    if w is not None and w < len(order):
        order.remove(w)
        order.insert(0, w)
    last_err = None
    empty_answers = []
    for i in order:
        method, url, args = src.candidates[i]
        url = url.format(**tok)
        args = _fill(args, tok)
        discovering = client.working.get(src.name) != i
        want = tok.get("ymd") if src.freq == "daily" else None

        def _json_classify(js, m=src.must, want=want):
            st = payload_status(js, m)
            if st == "ok" and want:
                d = payload_date(js)
                if d is not None and d.strftime("%Y%m%d") != want:
                    return "wrong_date"          # site ignored our date (or a holiday -> last day)
            return st
        classify = _json_classify if src.kind == "json" else \
                   (lambda tx, m=src.must: _text_status(tx, m))
        try:
            st, payload = client.fetch(url, params=args if method == "GET" else None,
                                       data=args if method == "POST" else None, method=method,
                                       kind=src.kind, classify=classify, discovering=discovering)
            if st == "ok" and client.working.get(src.name) != i:
                client.working[src.name] = i
                client.save_state()
            if st in ("empty", "wrong_date") and discovering:
                empty_answers.append((i, payload))
                continue                     # might be a wrong route / ignored date parameter
            if st == "wrong_date":           # known-good route answered for another day
                n = client.wrong_dates.get(src.name, 0) + 1
                client.wrong_dates[src.name] = n
                if n >= 5:
                    print(f"   !! {src.name}: 5 answers in a row were for another date - the date "
                          f"parameter of candidate #{i} is ignored. Forgetting it and rediscovering.")
                    client.working.pop(src.name, None)
                    client.wrong_dates[src.name] = 0
                    client.save_state()
                return "empty", payload, i
            if st == "ok":
                client.wrong_dates[src.name] = 0
            return st, payload, i
        except BadEndpoint as e:
            last_err = e
            continue
    if empty_answers:                        # every route answered "no data": treat the day as empty
        return "empty", empty_answers[0][1], empty_answers[0][0]
    if client.working.get(src.name) is not None:
        return "empty", None, client.working[src.name]   # e.g. 404 for one month on a known-good route
    raise BadEndpoint(f"{src.name}: no candidate URL works ({last_err}). Run `probe` and check the site.")


def _tasks(src: Source, start: dt.date, end: dt.date, cal):
    if src.freq == "daily":
        for d in trading_day_guess(start, end, cal):
            yield d.strftime("%Y%m%d"), _tokens(d=d)
    elif src.freq in ("month_range", "monthly"):
        y, m = start.year, start.month
        last = (end.year, end.month)
        if src.freq == "monthly":          # revenue of month M is complete in M+1
            ly, lm = (end.year, end.month - 1) if end.month > 1 else (end.year - 1, 12)
            last = (ly, lm)
        while (y, m) <= last:
            yield f"{y}{m:02d}", _tokens(month=(y, m))
            y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    elif src.freq == "snapshot":
        today = dt.date.today()
        yield today.strftime("%Y%m%d"), {}


def crawl(sources: list[Source], start, end, client: PoliteClient, cal=None, newest_first=True):
    """Interleave hosts: always serve the host that becomes ready first (polite AND efficient)."""
    recheck = dt.date.today() - dt.timedelta(days=4)
    queues = collections.defaultdict(collections.deque)
    todo = 0
    for src in sources:
        items = list(_tasks(src, start, end, cal))
        if newest_first:
            items.reverse()
        for key, tok in items:
            if src.freq == "snapshot" or not is_cached(src.name, key, recheck_after=recheck):
                queues[src.host].append((src, key, tok))
                todo += 1
    print(f"[crawl] {todo} requests to make over {len(queues)} host(s)")
    done, t0, dead_sources = 0, time.time(), set()
    try:
        while any(queues.values()):
            host = min((h for h in queues if queues[h]), key=client.next_ready)
            src, key, tok = queues[host].popleft()
            if src.name in dead_sources:
                continue
            try:
                st, payload, _ = _try_candidates(client, src, tok)
                if st == "ok":
                    save_raw(src.name, key, payload, src.kind)
                else:
                    mark_empty(src.name, key)
            except BadEndpoint as e:
                print(f"   [skip source] {e}")
                dead_sources.add(src.name)
            except HostCooling:
                queues[host].appendleft((src, key, tok))   # same task again after the cool-down
                continue
            except HostParked as e:
                print(f"   [parked] {e}. Remaining tasks for this host are kept for the next run.")
                queues[host].clear()
            done += 1
            if done % 25 == 0:
                rate = done / max(1, time.time() - t0) * 3600
                left = sum(len(q) for q in queues.values())
                print(f"   [{done}/{todo}] {src.name} {key} | ~{rate:.0f} req/h | {left} left "
                      f"(~{left / max(rate, 1):.1f} h) | gaps: " +
                      ", ".join(f"{h.split('.')[1]}={client.host_state(h).delay:.1f}s" for h in queues))
                client.save_state()
    except KeyboardInterrupt:
        print("\n[crawl] interrupted - progress is cached, rerun the same command to resume")
    finally:
        client.save_state()
    print(f"[crawl] finished {done} requests in {(time.time() - t0) / 60:.1f} min")


# ======================================================================================
# yfinance (tier 2 adjusted prices, tier 3 pre-open)
# ======================================================================================
ADR = {"2330": ("TSM", 5), "2303": ("UMC", 5), "3711": ("ASX", 2), "2412": ("CHT", 10)}
SECTOR_ETF = {
    "半導體業": "SOXX", "電腦及週邊設備業": "XLK", "其他電子業": "XLK", "電子零組件業": "XLK", "光電業": "XLK",
    "通信網路業": "XLK", "電子通路業": "XLK", "資訊服務業": "XLK", "數位雲端": "XLK",
    "金融保險業": "XLF", "金融業": "XLF", "航運業": "IYT", "鋼鐵工業": "SLX", "塑膠工業": "XLB",
    "化學工業": "XLB", "水泥工業": "XLB", "玻璃陶瓷": "XLB", "造紙工業": "XLB", "橡膠工業": "XLB",
    "生技醫療業": "XLV", "油電燃氣業": "XLE", "綠能環保": "ICLN", "建材營造業": "XHB",
    "汽車工業": "XLY", "紡織纖維": "XLY", "貿易百貨": "XLY", "觀光餐旅": "XLY", "觀光事業": "XLY",
    "運動休閒": "XLY", "居家生活": "XLY", "食品工業": "XLP", "電機機械": "XLI", "電器電纜": "XLI",
}
PREOPEN_EXTRA = ["SPY", "TWD=X"]


def yf_download(tickers: list, start: str, out_dir: str, pause=(1.5, 3.5), max_age_h: float = 12):
    """One ticker per request, polite pauses, exponential back-off on rate limits, cached CSVs."""
    import yfinance as yf
    os.makedirs(out_dir, exist_ok=True)
    delay = 0.0
    for i, tk in enumerate(tickers, 1):
        path = os.path.join(out_dir, f"{tk.replace('=', '_').replace('^', '')}.csv")
        if os.path.exists(path) and (time.time() - os.path.getmtime(path)) < max_age_h * 3600:
            continue
        for attempt in range(6):
            time.sleep(random.uniform(*pause) + delay)
            try:
                h = yf.download(tk, start=start, auto_adjust=False, progress=False, actions=False, threads=False)
                if h is None or len(h) == 0:
                    raise ValueError("empty")
                if isinstance(h.columns, pd.MultiIndex):
                    h.columns = h.columns.get_level_values(0)
                idx = pd.to_datetime(h.index)
                h.index = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()
                h = h[~h.index.duplicated(keep="last")]
                h.index.name = "date"
                h.to_csv(path)
                delay = max(0.0, delay * 0.8)
                break
            except Exception as e:
                msg = str(e)
                delay = min(60.0, max(2.0, delay * 2))
                wait = (30 if "Rate" in msg or "429" in msg else 5) * 2 ** attempt * random.uniform(1, 1.3)
                print(f"   [yf] {tk}: {msg[:60]} -> wait {wait:.0f}s (attempt {attempt + 1})")
                time.sleep(min(wait, 900))
        if i % 20 == 0:
            print(f"   [yf] {i}/{len(tickers)}")


def cmd_yf(args):
    out = os.path.join(RAW, "yf")
    if args.what == "preopen":
        tks = [a for a, _ in ADR.values()] + sorted(set(SECTOR_ETF.values())) + PREOPEN_EXTRA
    else:
        pl = os.path.join(ROOT, "pool_list.csv")
        if not os.path.exists(pl):
            sys.exit("pool_list.csv missing: run `python twbuild.py parse` and `python twbuild.py pool-list` first")
        tks = pd.read_csv(pl, dtype=str)["yf_ticker"].tolist()
        # the professor's 50+50 stocks are already adjusted in his data; still fetch them for ADR raw prices
    print(f"[yf] {len(tks)} tickers -> {out}")
    yf_download(tks, args.start, out, max_age_h=args.max_age)


# ======================================================================================
# Universe (stock list + industry)
# ======================================================================================
def cmd_universe(args):
    client = PoliteClient()
    rows = []
    for mode, market in (("2", "twse"), ("4", "tpex")):
        st, html = client.fetch("https://isin.twse.com.tw/isin/C_public.jsp", params={"strMode": mode},
                                kind="text", classify=lambda t: "ok" if "有價證券代號" in t else "blocked")
        tbl = pd.read_html(io.StringIO(html), header=0)[0]
        tbl.columns = [str(c).strip() for c in tbl.columns]
        first = tbl.columns[0]
        for _, r in tbl.iterrows():
            cell = str(r[first])
            parts = re.split(r"[\s　]+", cell.strip(), maxsplit=1)
            if len(parts) != 2 or not re.fullmatch(r"\d{4,6}", parts[0]):
                continue
            rows.append(dict(code=parts[0], name=parts[1], market=market,
                             industry=str(r.get("產業別", "")).strip(), cfi=str(r.get("CFICode", "")).strip(),
                             listed=str(r.get("上市日", r.get("上櫃日", ""))).strip()))
        print(f"[universe] {market}: {sum(x['market'] == market for x in rows)} rows")
    u = pd.DataFrame(rows)
    u["common"] = u["cfi"].str.startswith("ES") & u["code"].str.fullmatch(r"\d{4}")
    os.makedirs(ROOT, exist_ok=True)
    u.to_csv(os.path.join(ROOT, "universe.csv"), index=False, encoding="utf-8-sig")
    print(f"[universe] saved {len(u)} securities ({int(u['common'].sum())} common stocks)")


# ======================================================================================
# CLI
# ======================================================================================
def cmd_probe(args):
    client = PoliteClient(base_delay=4.0)
    d = dt.datetime.strptime(args.date, "%Y-%m-%d").date() if args.date else None
    names = args.sources.split(",") if args.sources else list(SOURCES)
    for name in names:
        src = SOURCES[name]
        if d is None:
            day = dt.date.today() - dt.timedelta(days=7)
            while day.weekday() >= 5:
                day -= dt.timedelta(days=1)
        else:
            day = d
        tok = {**_tokens(d=day), **_tokens(month=(day.year, day.month))} if src.freq != "snapshot" else {}
        if src.freq == "monthly":
            pm = (day.year, day.month - 1) if day.month > 1 else (day.year - 1, 12)
            tok.update(_tokens(month=pm))
        print(f"\n=== {name} (tier {src.tier}{'' if src.verified else ', UNVERIFIED route'}) {src.note}")
        if src.freq in ("monthly", "month_range"):
            print(f"   month requested: {tok.get('roc_y')}/{tok.get('m')} (ROC year/month)")
        try:
            st, payload, i = _try_candidates(client, src, tok)
            method, url, a = src.candidates[i]
            print(f"   OK via candidate #{i}: {method} {url.format(**tok)} {_fill(a, tok) or ''} -> {st}")
            if src.kind == "json" and st == "ok":
                title, fields, rows = pick_table(payload, src.must)
                print(f"   table '{title[:40]}': {len(rows)} rows, {len(fields)} columns"
                      + (f" (expected {src.n_fields})" if src.n_fields else ""))
                print(f"   fields: {fields}")
                print(f"   first row: {rows[0]}")
                cmap = {k: _col_index(fields, alts) for k, alts in src.columns.items()}
                print("   column map: " + ", ".join(f"{k}->{fields[i] if i is not None else '??'}"
                                                 for k, i in cmap.items()))
                miss = [k for k, i in cmap.items() if i is None]
                if miss:
                    print(f"   !! columns not matched: {miss}  -> adjust Source.columns in twcrawl.py")
            elif st == "ok":
                print(f"   text head: {str(payload)[:300]!r}")
            elif src.kind == "text":
                txt = re.sub(r"<[^>]+>|\s+", " ", str(payload or "")).strip()
                print(f"   !! not recognised as data (expected text {src.must}). Page text: {txt[:400]!r}")
            else:
                d = payload_date(payload) if src.kind == "json" else None
                if d is not None and src.freq == "daily" and d != day:
                    print(f"   !! every route answered with data for {d} instead of {day}: the date "
                          f"parameter is not understood (or {day} is a holiday)")
                print("   !! answered, but no table with the expected columns "
                      f"{src.must}. Holiday? Otherwise the route/format differs - rerun with --debug")
            if args.debug and src.kind == "json" and isinstance(payload, (dict, list)):
                _debug_json(payload)
        except Exception as e:
            print(f"   FAILED: {e}")
    client.save_state()


def _norm(x):
    return re.sub(r"<[^>]+>|[\s\-－]", "", str(x))


def _debug_json(js):
    if isinstance(js, dict):
        print(f"   [debug] top-level keys: {list(js)[:20]}")
        for k in ("stat", "status", "message", "date", "reportDate", "totalCount", "iTotalRecords"):
            if k in js:
                print(f"   [debug] {k} = {str(js[k])[:120]!r}")
        if isinstance(js.get("tables"), list):
            for j, t in enumerate(js["tables"]):
                if isinstance(t, dict):
                    print(f"   [debug] tables[{j}] keys={list(t)[:12]} title={str(t.get('title', ''))[:60]!r} "
                          f"rows={len(t.get('data') or [])}")
                    print(f"           fields={t.get('fields')}")
                    if t.get("groups"):
                        print(f"           groups={t.get('groups')}")
                    if t.get("data"):
                        print(f"           first row={t['data'][0]}")
    print(f"   [debug] raw head: {json.dumps(js, ensure_ascii=False)[:600]}")


def _col_index(fields, alts):
    """Exact (normalised) name first, then substring; `occ` picks the n-th match."""
    names = [_norm(f) for f in fields]
    for kw, occ in alts:
        k = _norm(kw)
        exact = [i for i, f in enumerate(names) if f == k]
        if len(exact) > occ:
            return exact[occ]
        sub = [i for i, f in enumerate(names) if k in f]
        if len(sub) > occ:
            return sub[occ]
    return None


def cmd_crawl(args):
    tiers = {int(t) for t in args.tiers.split(",")}
    srcs = [s for s in SOURCES.values() if s.tier in tiers and s.freq != "snapshot" or
            (s.freq == "snapshot" and s.tier in tiers and args.snapshot)]
    if args.sources:
        srcs = [SOURCES[n] for n in args.sources.split(",")]
    if args.skip_unverified:
        srcs = [s for s in srcs if s.verified]
    start = dt.datetime.strptime(args.start, "%Y-%m-%d").date()
    end = dt.datetime.strptime(args.end, "%Y-%m-%d").date() if args.end else dt.date.today()
    cal = professor_calendar(args.data_dir)
    print(f"[crawl] sources: {[s.name for s in srcs]} | {start} ~ {end} | "
          f"professor calendar: {'yes' if cal else 'no (weekdays)'}")
    override = dict(x.split("=", 1) for x in args.override) if args.override else None
    client = PoliteClient(base_delay=args.base_delay, base_override=override, defer=True)
    crawl(srcs, start, end, client, cal)


def cmd_reset(args):
    """Delete one source's cache and forget its working URL (e.g. after bad data)."""
    import shutil
    if args.gap and os.path.exists(STATE):
        st = json.load(open(STATE, encoding="utf-8"))
        for name in args.source.split(","):
            h = SOURCES[name].host
            if st.get("delay", {}).pop(h, None) is not None:
                print(f"[reset] learned gap of {h} cleared (back to the default)")
        json.dump(st, open(STATE, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for name in args.source.split(","):
        d = os.path.join(RAW, name)
        if os.path.isdir(d) and args.keep_files:
            em = [f for f in os.listdir(d) if f.endswith(".empty")]
            for f in em:
                os.remove(os.path.join(d, f))
            print(f"[reset] {name}: removed {len(em)} 'empty' markers, kept the downloaded files")
            continue
        if os.path.isdir(d):
            n = len(os.listdir(d))
            shutil.rmtree(d)
            print(f"[reset] deleted {n} cached files of {name}")
        if os.path.exists(STATE):
            st = json.load(open(STATE, encoding="utf-8"))
            if st.get("working", {}).pop(name, None) is not None:
                json.dump(st, open(STATE, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
                print(f"[reset] forgot the working URL of {name}")
        p = os.path.join(ROOT, "parsed", f"{name}.pkl")
        if os.path.exists(p):
            os.remove(p)
            print(f"[reset] deleted parsed/{name}.pkl")


def cmd_status(args):
    st = json.load(open(STATE, encoding="utf-8")) if os.path.exists(STATE) else {}
    print("learned gaps (s):", st.get("delay", {}))
    print("working candidate per source:", st.get("working", {}))
    for name in SOURCES:
        d = os.path.join(RAW, name)
        if not os.path.isdir(d):
            continue
        files = os.listdir(d)
        ok = sorted(f[:-3] for f in files if f.endswith(".gz"))
        em = sum(f.endswith(".empty") for f in files)
        rng = f"{ok[0]} ~ {ok[-1]}" if ok else "-"
        print(f"  {name:<14} {len(ok):>5} files, {em:>4} empty | {rng}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("universe")
    p = sub.add_parser("probe")
    p.add_argument("--sources")
    p.add_argument("--date", help="YYYY-MM-DD, a known trading day")
    p.add_argument("--debug", action="store_true", help="print the JSON structure (for failing sources)")
    p = sub.add_parser("crawl")
    p.add_argument("--tiers", default="1,2")
    p.add_argument("--sources")
    p.add_argument("--start", default="2017-01-01")
    p.add_argument("--end")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--base_delay", type=float, default=4.0)
    p.add_argument("--skip_unverified", action="store_true")
    p.add_argument("--snapshot", action="store_true", help="also fetch snapshot sources (TDCC)")
    p.add_argument("--override", nargs="*", help="testing only: https://www.twse.com.tw=http://127.0.0.1:8765")
    p = sub.add_parser("yf")
    p.add_argument("--what", choices=["preopen", "pool"], required=True)
    p.add_argument("--max_age", type=float, default=12, help="re-download files older than this (hours); 0 = always")
    p.add_argument("--start", default="2017-01-01")
    sub.add_parser("status")
    p = sub.add_parser("reset")
    p.add_argument("--source", required=True, help="e.g. tpex_daytrade (comma list allowed)")
    p.add_argument("--gap", action="store_true", help="also forget the learned delay of the source's host")
    p.add_argument("--keep_files", action="store_true", help="only delete the .empty markers (retry those)")
    a = ap.parse_args()
    {"universe": cmd_universe, "probe": cmd_probe, "crawl": cmd_crawl, "yf": cmd_yf,
     "status": cmd_status, "reset": cmd_reset}[a.cmd](a)


if __name__ == "__main__":
    main()
