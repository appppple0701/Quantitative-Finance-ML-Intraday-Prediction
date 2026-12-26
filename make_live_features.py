"""補上 12/23、12/24 的 10 個新特徵（M4.2、M5 的 Phase 2 最後兩天要用）。資料都是公開的，公式和蔡子喬 的 v22 程式相同。
python make_live_features.py     抓資料 -> 計算 -> 和 A 的 feat22 比對 12 月的值 -> 存成 live_X_1223.pkl、live_X_1224.pkl
抓過的檔不會重抓，中斷後再執行會接著跑。FinMind 沒有 token 時每小時約 300 次，額度用完會自動等待。
有 token 的話先設定：  $env:FINMIND_TOKEN = "你的 token"     （程式不會印出來）
只寫 實驗重現\\crawl10\\ 和 V19\\v22\\cache\\live_X_MMDD.pkl；已經有的 live_X 檔不會覆蓋。"""
import os, sys, ssl, json, time, pickle, datetime as dt, urllib.error, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
import common as C

X = os.path.join(C.HERE, 'crawl10'); CACHE = os.path.join(C.V19, 'v22', 'cache'); START = '2020-05-01'; DAYS = ['2026-12-23', '2026-12-24']; LAST = pd.Timestamp(DAYS[-1]); PREV = pd.Timestamp('2026-12-23'); CHECK = '2026-12-10'
TOK = os.environ.get('FINMIND_TOKEN', '').strip()
IDS = [str(s) for s in json.load(open(os.path.join(C.V5, 'data', 'fin_pred_data', 'info.json'), encoding='utf-8'))['Top100@Y']]
US = 'NVDA AAPL AMD AVGO MU INTC QCOM MRVL TSLA MSFT GOOGL AMZN META DELL HPQ SMCI AMAT LRCX KLAC ASML TXN ON GLW COHR LITE CSCO ANET NKE LULU XOM CVX DOW LYB NUE CLF FCX CAT GE ETN VRT DAL UAL ZIM MATX FDX UPS JPM GS BAC WMT COST PG KO F GM TSM UMC ASX SPY SOXX XLK XLF XLE XLB XLU IWM EEM EWT TLT UUP GLD USO'.split()
ASIA = [c + '.KS' for c in '005930 000660 066570 373220 005380 005490 051910 011200 009540 105560 042700 009150 034220 011070'.split()] + [c + '.T' for c in '8035 6857 6981 6762 6758 7203 9101 9104 9107 5401 8306 4063 6920 6146 6594 6861 6954 5020 4062 6976 7735 9984 9202 9201'.split()] + ['^N225', '^KS11']
FM = dict(price='TaiwanStockPrice', inst='TaiwanStockInstitutionalInvestorsBuySell', per='TaiwanStockPER')
SIM = dict(sim=['us', 'asia_open', 'asia_prev', 'tw_intra', 'tw_night', 'basis', 'foreign'], sim_us=['us', 'asia_open'], sim_tw=['tw_intra', 'foreign'])


# ---------------------------------------------------------------- 下載
def path(g, k): return os.path.join(X, g, k.replace('^', 'IDX_') + '.parquet')


def put(d, f): os.makedirs(os.path.dirname(f), exist_ok=True); d.to_parquet(f + '.tmp', index=False); os.replace(f + '.tmp', f)


def contexts():
    """憑證照常驗證；只關掉 Python 3.13 起新增的嚴格格式檢查，證交所的憑證過不了那一項"""
    L = [ssl.create_default_context()]
    try: import certifi; L.append(ssl.create_default_context(cafile=certifi.where()))
    except ImportError: pass
    for c in L: c.verify_flags &= ~getattr(ssl, 'VERIFY_X509_STRICT', 0)
    return L


def http(url, timeout=90):
    last = None
    for c in contexts():
        try: return urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36'}), timeout=timeout, context=c).read()
        except urllib.error.HTTPError: raise
        except Exception as e: last = e
    raise last


def finmind(ds, i):
    p = dict(dataset=ds, data_id=i, start_date=START); p.update(token=TOK) if TOK else None; err = 0
    while True:
        try: j = json.loads(http('https://api.finmindtrade.com/api/v4/data?' + urllib.parse.urlencode(p)).decode('utf-8'))
        except urllib.error.HTTPError as e: j = {'status': e.code, 'msg': e.reason}
        except Exception as e: j = {'status': -1, 'msg': type(e).__name__}
        s, m = j.get('status'), str(j.get('msg', ''))
        if s == 200: return pd.DataFrame(j.get('data') or [])
        if s in (402, 429) or 'limit' in m.lower() or 'upper' in m.lower(): print(time.strftime('%H:%M:%S'), 'FinMind 額度用完，等 5 分鐘再繼續', flush=True); time.sleep(300); continue
        err += 1
        if err > 4: raise RuntimeError(f'FinMind {s} {m[:80]}'.replace(TOK or '\0', '***'))
        time.sleep(10 * err)


def yahoo(s):
    a = int(pd.Timestamp(START, tz='UTC').timestamp()); last = None
    for k in range(4):
        try:
            r = json.loads(http(f'https://query{k % 2 + 1}.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(s)}?period1={a}&period2={int(time.time()) + 86400}&interval=1d&includeAdjustedClose=true&events=div%2Csplit').decode('utf-8'))['chart']['result'][0]
            t, q, off = r['timestamp'], r['indicators']['quote'][0], int(r['meta'].get('gmtoffset') or 0); d = pd.DataFrame({'date': [dt.datetime.fromtimestamp(x + off, dt.timezone.utc).date().isoformat() for x in t], 'open': q['open'], 'close': q['close'], 'adjclose': r['indicators']['adjclose'][0]['adjclose']}).dropna(subset=['close']).drop_duplicates('date', keep='last').sort_values('date')
            assert len(d) >= 100; return d
        except Exception as e: last = e; time.sleep(3 * (k + 1))
    raise RuntimeError(f'{type(last).__name__} {str(last)[:60]}')


def num(x):
    try: return float(str(x).replace(',', '').strip())
    except ValueError: return np.nan


def quotes(kind, day):
    """收盤行情裡的最後揭示買價、買量、賣價、賣量。mi = 證交所，otc = 櫃買中心"""
    u = f'https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX?date={day}&type=ALLBUT0999&response=json' if kind == 'mi' else f'https://www.tpex.org.tw/www/zh-tw/afterTrading/dailyQuotes?date={day[:4]}%2F{day[4:6]}%2F{day[6:]}&type=EW&response=json'
    j = json.loads(http(u).decode('utf-8')); assert str(j.get('date', day)).replace('/', '') == day, '日期不符'
    for x in j.get('tables') or [j]:
        f = [str(c).strip() for c in (x.get('fields') or [])]
        if not x.get('data') or not f or f[0] not in ('證券代號', '代號'): continue
        ix = {c: i for i, c in enumerate(f)}; g = lambda r, *n: next((num(r[ix[c]]) for c in n if c in ix), np.nan); R = [r for r in x['data'] if len(r[0].strip()) == 4 and r[0].strip().isdigit()]
        return pd.DataFrame([(day, r[0].strip(), g(r, '成交股數'), g(r, '收盤價', '收盤'), g(r, '最後揭示買價', '最後買價'), g(r, '最後揭示買量', '最後買量(千股)', '最後買量(張數)'), g(r, '最後揭示賣價', '最後賣價'), g(r, '最後揭示賣量', '最後賣量(千股)', '最後賣量(張數)')) for r in R], columns=['date', 'sid', 'vol', 'close', 'bid', 'bidv', 'ask', 'askv'])
    raise RuntimeError('沒有資料')


def fetch(jobs, fn, workers, name, need=None):
    """need：資料至少要到這一天才存檔"""
    todo = [j for j in jobs if not os.path.exists(path(*j[:2]))]; bad = []; t0 = time.time(); print(f'{time.strftime("%H:%M:%S")} {name}：共 {len(jobs)} 個，還要抓 {len(todo)} 個', flush=True)
    def one(j):
        try:
            d = fn(*j[2:]); assert len(d), '沒有資料'
            if need: assert str(d.date.max())[:10] >= need, f'只到 {str(d.date.max())[:10]}'
            put(d, path(*j[:2]))
        except Exception as e: bad.append((j[1], str(e)[:80] or type(e).__name__))
        return j
    with ThreadPoolExecutor(workers) as p:
        for k, _ in enumerate(p.map(one, todo), 1):
            if k % 50 == 0: print(f'{time.strftime("%H:%M:%S")} {name}：{k}/{len(todo)}', flush=True)
    print(f'{time.strftime("%H:%M:%S")} {name} 完成，{time.time() - t0:.0f} 秒，失敗 {len(bad)} 個 {bad[:6]}', flush=True); return bad


def crawl():
    """回傳還沒抓到、而且一定要有的項目"""
    m = pd.read_csv(os.path.join(C.V19, 'v22', 'ext', 'ssf_map.csv'), dtype=str); m = m[m.code.str.endswith('F') & m.stock_id.isin(IDS)].drop_duplicates('stock_id'); slow = lambda k, x: (time.sleep(3), quotes(k, x))[1]
    for k in range(3):                                                    # 失敗的最多再試兩輪
        if k: print('有項目失敗，等 1 分鐘再試', flush=True); time.sleep(60)
        soft = fetch([('us', s, s) for s in US], yahoo, 4, '美股', '2026-12-23') + fetch([('asia', s, s) for s in ASIA], yahoo, 4, '日韓股', '2026-12-24'); bad = []
        for g, n in (('price', '台股股價'), ('inst', '三大法人'), ('per', '本益比與殖利率')): bad += fetch([(g, s, FM[g], s) for s in IDS], finmind, 3, n, '2026-12-23')
        bad += fetch([('ssf', s, 'TaiwanFuturesDaily', c) for c, s in zip(m.code, m.stock_id)], finmind, 3, '個股期貨')
        if os.path.exists(path('price', '2330')):
            d = pd.to_datetime(pd.read_parquet(path('price', '2330')).date); d = sorted(d[(d >= '2026-12-07') & (d <= PREV)].dt.strftime('%Y%m%d').unique())
            for g, n in (('mi', '證交所收盤委託'), ('otc', '櫃買中心收盤委託')): bad += fetch([(g, x, g, x) for x in d], slow, 1, n)
        if not bad and not soft: break
    return bad


# ---------------------------------------------------------------- 計算（row D 只用 D 日 09:00 以前知道的資料）
def group(g):
    d = os.path.join(X, g); L = [pd.read_parquet(os.path.join(d, f)).assign(sid=f[:-8]) if g not in ('mi', 'otc') else pd.read_parquet(os.path.join(d, f)) for f in sorted(os.listdir(d)) if f.endswith('.parquet')]; z = pd.concat(L, ignore_index=True); z['date'] = pd.to_datetime(z.date).astype('datetime64[ns]'); return z


def tables():
    c = lambda g: (lambda z: z[z.date < LAST])(group(g)); p = c('price'); cal = pd.DatetimeIndex(np.sort(p.date.unique())); assert cal[-1] == PREV, f'股價只到 {cal[-1].date()}'
    cal = cal.append(pd.DatetimeIndex([LAST])); piv = lambda z, v: z.pivot_table(index='date', columns='sid', values=v, aggfunc='last').reindex(index=cal, columns=IDS).astype(float); p = p[(p.open > 0) & (p.close > 0)]; R = dict(cal=cal, O=piv(p, 'open'), Cl=piv(p, 'close'), V=piv(p, 'Trading_Volume'))
    a = pd.read_parquet(os.path.join(C.V19, 'data', 'ref', 'corporate_actions.parquet')); a['date'] = pd.to_datetime(a.date).astype('datetime64[ns]'); a = a[a.stock_id.astype(str).isin(IDS) & (a.ref_price > 0) & (a.date < LAST)]; ref = piv(a.assign(sid=a.stock_id.astype(str)), 'ref_price')
    pc = R['Cl'].shift(1).where(ref.isna(), ref); r = R['Cl'] / R['O'] - 1; R['nt'] = R['O'] / pc - 1; R['e'] = r.sub(r.mean(axis=1), axis=0); z = c('inst')
    for n, k in (('Foreign_Investor', 'f'), ('Investment_Trust', 't'), ('Dealer_self', 'd'), ('Dealer_Hedging', 'h')):
        for s in ('buy', 'sell'): R[f'{k}_{s}'] = piv(z[z.name == n], s)
    z = c('per'); R.update({v: piv(z, v) for v in ('PER', 'PBR', 'dividend_yield')})
    z = c('ssf'); z = z[(z.trading_session == 'position') & z.contract_date.astype(str).str.fullmatch(r'\d{6}') & (z.volume > 0)].sort_values(['date', 'sid', 'volume']).groupby(['date', 'sid']).tail(1); R['fpx'] = piv(z.assign(px=z.settlement_price.where(z.settlement_price > 0, z.close)), 'px')
    z = pd.concat([c('mi'), c('otc')]); z = z[z.sid.isin(IDS)]; R.update({'q_' + v: piv(z, v) for v in ('bid', 'bidv', 'ask', 'askv', 'close', 'vol')}); return R


def us_block(cal):
    P = {}
    for s in US:
        if os.path.exists(path('us', s)): d = pd.read_parquet(path('us', s)); d['date'] = pd.to_datetime(d.date).astype('datetime64[ns]'); d = d[d.date < LAST].set_index('date'); P[s] = np.log(d.adjclose.astype(float).fillna(d.close))
    P = pd.DataFrame(P).sort_index().ffill(); i = P.index.searchsorted(cal) - 1; return pd.DataFrame(np.where((i >= 0)[:, None], P.to_numpy()[np.maximum(i, 0)], np.nan), index=cal, columns=P.columns).diff().fillna(0)


def asia_block(cal):
    G, H = {}, {}
    for s in ASIA:
        if not os.path.exists(path('asia', s)): continue
        d = pd.read_parquet(path('asia', s)); d['date'] = pd.to_datetime(d.date).astype('datetime64[ns]'); d = d[d.date <= LAST].copy(); d.loc[d.date == LAST, ['close', 'adjclose']] = np.nan; d = d.drop_duplicates('date').set_index('date').sort_index()
        adj = (d.adjclose / d.close).ffill(); o, c = np.log(d.open.where(d.open > 0) * adj), np.log(d.close.where(d.close > 0) * adj); i = d.index.searchsorted(cal) - 1; last = np.where(i >= 0, c.ffill().to_numpy()[np.maximum(i, 0)], np.nan)
        G[s] = pd.Series(o.reindex(cal).to_numpy() - last, index=cal).clip(-.12, .12).fillna(0); H[s] = pd.Series(last, index=cal).diff().clip(-.2, .2).fillna(0)
    return pd.DataFrame(G), pd.DataFrame(H)


def standard(x, win=500):
    v = x.to_numpy(float); s = x.rolling(win, min_periods=60).std().shift(1).to_numpy(); ok = np.isfinite(s) & (s > 1e-6); return np.clip(np.where(ok, v / np.where(ok, s, 1), 0), -4, 4) / np.sqrt(np.maximum(ok.sum(1, keepdims=True), 1))


def similar(Z, Y, rows, win=1000):
    """過去 win 天裡和當天最像的日子，用相似度加權平均那些日子的相對報酬"""
    z = np.hstack(Z); z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-9); y = np.nan_to_num(Y.to_numpy(float)); out = np.full(y.shape, np.nan)
    for t in rows: a = max(0, t - win); k = z[a:t] @ z[t]; out[t] = k @ y[a:t] / max(np.abs(k).sum(), 1e-9)
    return pd.DataFrame(out, index=Y.index, columns=Y.columns)


def features():
    R = tables(); cal = R['cal']; V, e = R['V'], R['e']; q = lambda z: z.clip(-.05, .05).shift(1).fillna(0); b = R['fpx'] / R['Cl'] - 1; b = b.where(b.abs() < .1); rel = b - b.rolling(20, min_periods=10).mean(); G, H = asia_block(cal); f = (R['f_buy'] - R['f_sell']) / V; f = f.rank(axis=1, pct=True) - .5
    B = dict(us=us_block(cal), asia_open=G, asia_prev=H, tw_intra=q(e), tw_night=q(R['nt'].sub(R['nt'].mean(axis=1), axis=0)), basis=rel.clip(-.03, .03).shift(1).fillna(0), foreign=f.shift(1).fillna(0)); Z = {k: standard(v) for k, v in B.items()}
    first = int(cal.searchsorted(pd.Timestamp(CHECK))); assert first >= 1530, f'歷史資料只有 {first} 天，不夠'
    F = {'basis': b, 'basis_rel': rel}; on = R['f_buy'].notna() | R['h_buy'].notna(); F['inst_part'] = (sum(R[f'{k}_{s}'].fillna(0) for k in 'ftdh' for s in ('buy', 'sell')) / (2 * V)).where(on); F['ep'] = (1 / R['PER'].where(R['PER'] > 0)).fillna(0).where(R['PBR'].notna()); F['dy'] = R['dividend_yield']
    bv, av, c = R['q_bidv'].fillna(0), R['q_askv'].fillna(0), R['q_close']; has = c.notna() & (bv + av > 0); at_b, at_a = c.eq(R['q_bid']).astype(float), c.eq(R['q_ask']).astype(float); F['cl_side'] = (at_b - at_a).where(has); F['cl_left'] = ((bv * at_b - av * at_a) * 1000 / R['q_vol']).where(has)
    F = {k: v.shift(1) for k, v in F.items()}; F.update({n: similar([Z[k] for k in L], e.clip(-.05, .05), range(first, len(cal))) for n, L in SIM.items()})
    st = {d: dict(prev=str(cal[cal.get_loc(pd.Timestamp(d)) - 1].date()), us_moves=int((B['us'].loc[d].abs() > 0).sum()), asia_opens=int((G.loc[d].abs() > 0).sum()), source='make_live_features.py') for d in DAYS}; return {k: F[k].iloc[first:].astype(np.float32) for k in C.NEW10}, st


def compare(F):
    """和 A 的 feat22 比 12/10～12/22：缺值位置、相關、最大差"""
    A = {}; good = True; print('\n和蔡子喬 的數值比對（12/10～12/22）')
    for k in ('feat22', 'feat22b', 'feat22c', 'feat22k'): A.update(pd.read_pickle(os.path.join(CACHE, k + '.pkl')))
    for k in C.NEW10:
        a = A[k].copy(); a.columns = a.columns.astype(str); b = F[k].loc[:'2026-12-22']; x, y = a.reindex(index=b.index, columns=b.columns).to_numpy(float).ravel(), b.to_numpy(float).ravel(); m = np.isfinite(x) & np.isfinite(y); r = np.corrcoef(x[m], y[m])[0, 1] if m.sum() > 100 else np.nan; miss = float((np.isfinite(x) != np.isfinite(y)).mean()); ok = r > .98 and miss < .03; good &= bool(ok)
        print(f'  {"[OK]  " if ok else "[注意]"} {k:10s} 相關 {r:.5f}，最大差 {np.abs(x[m] - y[m]).max() if m.any() else np.nan:.2e}，缺值不同 {miss:.2%}')
    return good


def main():
    bad = [] if '--compute' in sys.argv else crawl()
    if bad: print(f'還有 {len(bad)} 個沒抓到：{bad[:10]}\n已經抓到的都有存，請再執行一次；一直失敗就把訊息貼給 Claude。'); sys.exit(1)
    F, st = features(); good = compare(F); print()
    for d in DAYS:
        D = pd.DataFrame({k: F[k].loc[d] for k in C.NEW10}); s = st[d]; n = {k: int(v) for k, v in D.isna().sum().items() if v}; ok = s['us_moves'] >= 60 and s['asia_opens'] >= 20 and D.isna().sum().max() <= 25; good &= ok; print(f'{d}：資料到 {s["prev"]}，美股 {s["us_moves"]}/72，日韓 {s["asia_opens"]}/40，缺值 {n or "無"} {"" if ok else "[注意]"}'); st[d]['X'] = D
    if not good: print('\n有項目沒通過，先不存檔。請把上面的訊息貼給 Claude。'); sys.exit(1)
    for d in DAYS:
        f = os.path.join(CACHE, f'live_X_{pd.Timestamp(d):%m%d}.pkl')
        if os.path.exists(f): print('已經有', os.path.basename(f), '，不覆蓋'); continue
        D = st[d].pop('X'); pickle.dump((D, st[d], time.time()), open(f + '.tmp', 'wb')); os.replace(f + '.tmp', f); print('存好', f)
    print('完成，可以跑 run_ensemble.py')


if __name__ == '__main__': main()
