"""M4、M5 的 Phase 1、Phase 2：訓練 LightGBM×2、GRU×2、kernel ridge，再組成 M4.0、M4.1、M4.2、M5.0。
做法和蔡子喬 的開發期分數相同（10 個 LightGBM、GRU 種子碼 5～14、kernel ridge 4096 個 features）。
每個種子碼跑完就存檔，中斷後再執行會接著跑。M4.0 需要先跑完 run_lgbm.py。
python run_ensemble.py --quick    試跑：1 個 LightGBM、1 個 GRU（2 個 epoch），看時間，不存檔
python run_ensemble.py            全部
python run_ensemble.py lgb gru krr combine   只跑指定的部分"""
import os, re, sys, copy, math, time
import numpy as np, pandas as pd
from scipy.special import ndtri
import common as C

PART = os.path.join(C.OUT, 'parts'); os.makedirs(PART, exist_ok=True)
TARGETS = [p for p in C.PERIODS if p[0] in ('P1', 'P2')]; KEY = {'P1': 20260601, 'P2': 20261116}
FEATS = {'59': C.SEL59, '69': C.SEL59 + C.NEW10}
L, H, DROP, NOISE, FDROP, INNER, BDAYS = 20, 64, .2, .1, .05, 120, 8


def part(name): return os.path.join(PART, name + '.npy')


def store(name, x): np.save(part(name) + '.tmp.npy', x); os.replace(part(name) + '.tmp.npy', part(name))


def data():
    """特徵表加上 10 個新特徵。feat22 是 12/22 晚上做的，之後的日子用 live_X_MMDD.pkl"""
    P = C.load_panel(C.SEL59); d = os.path.join(C.V19, 'v22', 'cache'); A = {}
    for q in ('feat22', 'feat22b', 'feat22c', 'feat22k'): A.update(pd.read_pickle(os.path.join(d, q + '.pkl')))
    i = pd.DatetimeIndex(P.date); late = (i > '2026-12-22'); z = A[C.NEW10[0]]; r = z.index.astype('datetime64[ns]').get_indexer(i); c = z.columns.astype(str).get_indexer(P.stock_id); assert (r[~late] >= 0).all() and (c >= 0).all()
    N = pd.DataFrame({k: np.where(late, np.nan, A[k].to_numpy(np.float32)[r, c]) for k in C.NEW10}); P['new_ok'] = ~late
    for t in i[late].unique():
        f = os.path.join(d, f'live_X_{t:%m%d}.pkl')
        if not os.path.exists(f): print(f'注意：沒有 {os.path.basename(f)}，{t.date()} 先不算 M4.2、M5.0'); continue
        X = pd.read_pickle(f)[0]; X.index = X.index.astype(str); m = np.flatnonzero(i == t); assert set(C.NEW10) <= set(X.columns) and P.stock_id.iloc[m].isin(X.index).mean() > .9, f
        N.iloc[m] = X[C.NEW10].reindex(P.stock_id.iloc[m]).to_numpy(np.float32); P.loc[m, 'new_ok'] = True
    return pd.concat([P, N.astype('float32')], axis=1)


def split(P, a, b):
    lab = (P.target_r.notna() & P.resid_r.notna()).to_numpy(); tr = np.flatnonzero(lab & (P.date >= C.TRAIN_START).to_numpy() & (P.date < a).to_numpy()); te = np.flatnonzero(((P.date >= a) & (P.date <= b)).to_numpy()); return tr, te


def wait_new(P, fs, a, b, out):
    """用到 10 個新特徵、但該期間還有日子缺值：先跳過，補齊後再執行一次"""
    m = (P.date >= a) & (P.date <= b) & ~P.new_ok
    if fs == '69' and m.any(): print(f'{out}：還缺 {P.date[m].nunique()} 天的新特徵，先跳過', flush=True); return True
    return False


# ---------------------------------------------------------------- LightGBM：以 20 個交易日為單位重抽
def run_lgb(P, quick):
    import lightgbm as lgb
    grid = (25, 50, 75, 100, 150, 200, 300, 400); nb = 1 if quick else 10
    for fs, feats in FEATS.items():
        for name, a, b in TARGETS:
            out = f'LGB{fs}_{name}'
            if os.path.exists(part(out)) and not quick: print(out, '已完成，跳過'); continue
            if wait_new(P, fs, a, b, out): continue
            tr, te = split(P, a, b); T = P.iloc[tr]; t0 = time.time(); X, Xte = T[feats].to_numpy(np.float32), P.iloc[te][feats].to_numpy(np.float32); w = np.minimum(T.resid_r.abs().to_numpy(float), .05); w = w / w.mean()
            prm = dict(objective='binary', learning_rate=.02, num_leaves=63, min_data_in_leaf=200, feature_fraction=.8, bagging_fraction=.8, bagging_freq=1, lambda_l2=1., verbose=-1); full = lgb.Dataset(X, T.y_resid.to_numpy(float), weight=w, free_raw_data=False, params=prm).construct()
            days, di = np.unique(T.date.to_numpy(), return_inverse=True); n = len(days); R, curve = np.empty((nb, len(grid), len(te))), []
            for k in range(nb):
                rng = np.random.default_rng([20, k, KEY[name]]); st = rng.integers(0, n, int(np.ceil(n / 20))); c = np.bincount(((st[:, None] + np.arange(20)) % n).ravel()[:n], minlength=n)[di]; i, o = np.flatnonzero(c > 0), np.flatnonzero(c == 0)
                ds = full.subset(i); ds.construct(); ds.set_weight(w[i] * c[i] / np.mean(w[i] * c[i])); dv = full.subset(o); dv.construct(); dv.set_weight(w[o]); rec = {}
                m = lgb.train(dict(prm, seed=1000 + k), ds, grid[-1], valid_sets=[dv], callbacks=[lgb.record_evaluation(rec)]); curve.append(rec['valid_0']['binary_logloss'])
                for g, x in enumerate(grid): R[k, g] = C.pct(m.predict(Xte, num_iteration=x), P.date.iloc[te])
            best = int(np.mean(curve, 0).argmin()) + 1; g = int(np.argmin([abs(x - best) for x in grid])); sec = time.time() - t0; print(f'{out}：訓練到 {T.date.max().date()}，{nb} 個模型，棵數 {grid[g]}，{sec:.0f} 秒', flush=True)
            if quick: return
            store(out, R[:, g].mean(0)); C.log_run(version='LGB' + fs, period=name, train_start=T.date.min().date(), train_end=T.date.max().date(), rows=len(T), features=len(feats), seeds=nb, trees=grid[g], seconds=round(sec, 1), lightgbm=lgb.__version__)


# ---------------------------------------------------------------- GRU
def make_net(F_in):
    import torch, torch.nn as nn

    class Block(nn.Module):
        def __init__(s): super().__init__(); s.ln = nn.LayerNorm(H); s.cell = nn.GRU(H, H, batch_first=True); s.out = nn.Linear(H, H); s.drop = nn.Dropout(DROP)
        def forward(s, h): return h + s.drop(s.out(s.cell(s.ln(h))[0]))

    class Net(nn.Module):
        def __init__(s):
            super().__init__(); s.inp = nn.Sequential(nn.Linear(F_in, H), nn.LayerNorm(H), nn.GELU(), nn.Dropout(DROP)); s.blocks = nn.ModuleList()
            for _ in range(2):
                b = Block(); nn.init.zeros_(b.out.bias); s.blocks.append(b)
            s.att = nn.Linear(H, 1); s.head = nn.Sequential(nn.LayerNorm(2 * H), nn.Linear(2 * H, H), nn.GELU(), nn.Dropout(DROP), nn.Linear(H, 1))
        def forward(s, x):
            B, S, T, F = x.shape; h = s.inp(x.reshape(B * S, T, F))
            for b in s.blocks: h = b(h)
            a = torch.softmax(s.att(h).squeeze(-1), 1); return s.head(torch.cat([h[:, -1], (a.unsqueeze(-1) * h).sum(1)], -1).reshape(B, S, -1)).squeeze(-1)
    return Net()


class Seq:
    """日期 × 股票 × 特徵；數值特徵用訓練日的經驗分布轉成常態分數，缺值補 0"""
    def __init__(s, P, feats, a):
        num = [f for f in feats if f != 'group']; s.days, di = np.unique(P.date.to_numpy(), return_inverse=True); s.stocks, si = np.unique(P.stock_id.to_numpy(str), return_inverse=True); s.di, s.si = di, si; shape = (len(s.days), len(s.stocks)); s.n_train = int((s.days < np.datetime64(a)).sum())
        X = np.zeros(shape + (len(num) + 4,), np.float32); V = P[num].to_numpy(np.float32); old = di < s.n_train
        for j in range(len(num)):
            v = V[:, j]; ok = ~np.isnan(v); r = np.sort(v[ok & old])
            if len(r) >= 10: u = (np.searchsorted(r, v[ok], 'left') + np.searchsorted(r, v[ok], 'right')) / (2. * len(r)); X[di[ok], si[ok], j] = ndtri(np.clip(u, .5 / len(r), 1 - .5 / len(r)))
        g = P.group.fillna(-1).astype(int).to_numpy()
        for k in range(4): X[di, si, len(num) + k] = g == k
        s.X = X; s.y, r = np.full(shape, np.nan, np.float32), np.full(shape, np.nan, np.float32); s.y[di, si], r[di, si] = P.y_resid, P.resid_r; s.lab = ~np.isnan(s.y) & ~np.isnan(r); w = np.minimum(np.abs(np.nan_to_num(r)), .05); s.w = (w / w[s.lab].mean()).astype(np.float32) * s.lab
    def batch(s, d):
        import torch
        x = np.stack([s.X[t - L + 1:t + 1] if t >= L - 1 else np.concatenate([np.zeros((L - 1 - t,) + s.X.shape[1:], np.float32), s.X[:t + 1]]) for t in d]).transpose(0, 2, 1, 3)
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.nan_to_num(s.y[d])), torch.from_numpy(s.w[d])


def fit_gru(D, te_days, seed, dev, epochs=20, patience=3):
    """最後 120 個交易日選 epoch，再用全部訓練日重訓"""
    import torch, torch.nn.functional as F
    seed = 18 + 100 * seed; days = np.flatnonzero(D.lab.any(1)); days = days[(days >= L - 1) & (days < D.n_train)]; tr, va = days[:-INNER], days[-INNER:]; torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    def loss(net, x, y, w): return (F.binary_cross_entropy_with_logits(net(x), y, reduction='none') * w).sum() / w.sum().clamp_min(1e-9)
    def epoch(net, opt, ds):
        net.train(); o = ds[torch.randperm(len(ds), generator=gen).numpy()]
        for i in range(0, len(o), BDAYS):
            x, y, w = D.batch(o[i:i + BDAYS]); x = x + NOISE * torch.randn(x.shape, generator=gen); x = x * (torch.rand(x.shape[0], x.shape[1], 1, x.shape[3], generator=gen) > FDROP).float(); l = loss(net, x.to(dev), y.to(dev), w.to(dev)); opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
    def check(net):
        net.eval(); s = n = 0.
        with torch.no_grad():
            for i in range(0, len(va), 16): x, y, w = D.batch(va[i:i + 16]); k = float(w.sum()); s += float(loss(net, x.to(dev), y.to(dev), w.to(dev))) * k; n += k
        return s / n
    new = lambda: make_net(D.X.shape[2]).to(dev); adam = lambda net: torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3); net = new(); opt = adam(net); best, ep, bad = math.inf, 0, 0
    for e in range(1, epochs + 1):
        epoch(net, opt, tr); v = check(net)
        if v < best - 1e-6: best, ep, bad = v, e, 0
        else: bad += 1
        if bad >= patience: break
    torch.manual_seed(seed + 1000); net = new(); opt = adam(net)
    for _ in range(max(ep, 1)): epoch(net, opt, days)
    net.eval(); O = {}
    with torch.no_grad():
        for i in range(0, len(te_days), 16):
            d = te_days[i:i + 16]; p = net(D.batch(d)[0].to(dev)).cpu().numpy(); O.update(zip(d, p))
    return O, ep


def run_gru(P, quick):
    import torch
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); print('GRU 使用', torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU（沒有偵測到顯示卡版 PyTorch，會比較慢）', flush=True)
    for fs, feats in FEATS.items():
        for name, a, b in TARGETS:
            todo = [s for s in range(5, 15) if not os.path.exists(part(f'GRU{fs}_{name}_{s}'))]
            if not todo: print(f'GRU{fs}_{name} 已完成，跳過'); continue
            if wait_new(P, fs, a, b, f'GRU{fs}_{name}'): continue
            D = Seq(P, feats, a); tr, te = split(P, a, b); td = np.unique(D.di[te])
            for s in todo:
                t0 = time.time(); O, ep = fit_gru(D, td, s, dev, *((2, 9) if quick else ())); p = np.array([O[i][j] for i, j in zip(D.di[te], D.si[te])]); sec = time.time() - t0; print(f'GRU{fs}_{name} 種子碼 {s}：{ep} 個 epoch，{sec:.0f} 秒', flush=True)
                if quick: return
                store(f'GRU{fs}_{name}_{s}', C.pct(p, P.date.iloc[te])); C.log_run(version='GRU' + fs, period=name, train_start='2020-03-02', train_end=P.date.iloc[tr].max().date(), rows=len(tr), features=len(feats), seeds=s, trees=f'{ep} epochs', seconds=round(sec, 1))


# ---------------------------------------------------------------- kernel ridge
def run_krr(P, quick, M=4096):
    import torch
    if quick: return
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); K = os.path.join(C.V19, 'v24', 'kaggle'); feats = FEATS['69']; days, di = np.unique(P.date.to_numpy(), return_inverse=True); g = P.resid_r.groupby(di); z = ndtri(((g.rank() - .5) / g.transform('count')).to_numpy())
    A = np.load(os.path.join(K, 'data_t', 'tab24.npz')); n = len(A['di']); assert (A['di'] == di[:n]).all(), '日期編號和蔡子喬 的資料對不起來'; ok = A['lab']; print(f'kernel ridge 答案比對：最大差 {np.abs(A["z"][ok] - z[:n][ok]).max():.4f}')
    q = np.load(os.path.join(K, 'out_k', 'scales_2026.npz')); line = [s for s in open(os.path.join(K, 'out_k', 'log_2026.txt'), encoding='utf-8') if ' ardh inside IC, scale, lambda' in s]; assert len(line) == 1
    cfg = [(torch.tensor(np.exp(q['s'][r] - q['l'][r]) / float(f), dtype=torch.float32, device=dev), float(np.exp(q['lin'][r])) * float(f), float(np.logspace(0, 3, 13)[np.abs(np.log(np.logspace(0, 3, 13) / float(l))).argmin()])) for r, (_, f, l) in enumerate(re.findall(r"\(([\d.]+), 'x([\d.]+)', ([\d.]+)\)", line[0]))]; assert len(cfg) == 3
    E = np.load(os.path.join(K, 'data_k', 'tabk.npz')); X = P[feats].to_numpy(np.float32)
    for name, a, b in TARGETS:
        if os.path.exists(part('KRR69_' + name)): print('KRR69_' + name, '已完成，跳過'); continue
        if wait_new(P, '69', a, b, 'KRR69_' + name): continue
        t0 = time.time(); tr, te = split(P, a, b); first = di[te].min(); ref = [np.sort(v[~np.isnan(v)]) for v in X[tr].T]
        def qn(V):
            O = np.zeros(V.shape, np.float32)
            for j, r in enumerate(ref):
                v = V[:, j]; k = ~np.isnan(v)
                if len(r) >= 100: O[k, j] = ndtri(np.clip((np.searchsorted(r, v[k], 'left') + np.searchsorted(r, v[k], 'right')) / 2. / len(r), 1e-3, 1 - 1e-3))
            return O
        k = np.flatnonzero(E['di'] < first); S = [(qn(X[tr]), z[tr], di[tr]), (qn(E['X'][k].astype(np.float32) / E['scale']), E['z'][k], E['di'][k])]; Q = torch.from_numpy(qn(X[te])).to(dev); R = []; assert all((np.diff(s[2]) >= 0).all() for s in S)
        for r, (s0, lin, lam) in enumerate(cfg):
            for s in range(10 * r, 10 * r + 2):
                gen = torch.Generator().manual_seed(1000 + s); W = torch.randn(69, M, generator=gen).to(dev); u = (2 * math.pi * torch.rand(M, generator=gen)).to(dev); phi = lambda N: torch.cat([math.sqrt(2 / M) * torch.cos((N * s0) @ W + u), lin * N * s0], 1); G, h = torch.zeros(M + 69, M + 69, dtype=torch.float64), torch.zeros(M + 69, dtype=torch.float64)
                for N, y, d in S:
                    edge = np.r_[0, np.flatnonzero(np.diff(d)) + 1, len(d)]; cut = np.unique(np.r_[edge[np.searchsorted(edge, np.arange(0, len(d), 15000))], len(d)])      # 同一天不拆開
                    for lo, hi in zip(cut[:-1], cut[1:]):
                        V = phi(torch.from_numpy(N[lo:hi]).to(dev)); _, e = np.unique(d[lo:hi], return_inverse=True); e = torch.as_tensor(e, device=dev); m = int(e.max()) + 1; c = torch.zeros(m, device=dev).index_add_(0, e, torch.ones(len(e), device=dev))[:, None]; t = torch.as_tensor(np.asarray(y[lo:hi], np.float32), device=dev)[:, None]
                        V -= (torch.zeros(m, V.shape[1], device=dev).index_add_(0, e, V) / c)[e]; t = t - (torch.zeros(m, 1, device=dev).index_add_(0, e, t) / c)[e]; G += (V.T @ V).double().cpu(); h += (V.T @ t).double().cpu()[:, 0]
                w = torch.cholesky_solve(h[:, None], torch.linalg.cholesky(G + lam * torch.eye(len(G), dtype=torch.float64)))[:, 0].float().to(dev); R.append(C.pct((phi(Q) @ w).cpu().numpy(), P.date.iloc[te])); print(f'KRR69_{name} 模型 {len(R)}/6，{time.time() - t0:.0f} 秒', flush=True)
        store('KRR69_' + name, np.mean(R, 0)); C.log_run(version='KRR69', period=name, train_start='2015', train_end=P.date.iloc[tr].max().date(), rows=len(tr) + len(k), features=69, seeds=6, seconds=round(time.time() - t0, 1))


# ---------------------------------------------------------------- 組合
def combine(P):
    M31 = C.load_scores('M3.1')
    for name, a, b in TARGETS:
        _, te = split(P, a, b); D = P.iloc[te][['date', 'stock_id', 'new_ok']].reset_index(drop=True); d = D.date; q = lambda x: C.pct(x, d); S = {}
        for k in ('LGB59', 'LGB69', 'KRR69'):
            if os.path.exists(part(f'{k}_{name}')): S[k] = np.load(part(f'{k}_{name}'))
        for k in ('GRU59', 'GRU69'):
            f = [part(f'{k}_{name}_{s}') for s in range(5, 15)]; n = sum(map(os.path.exists, f))
            if n == 10: S[k] = np.mean([np.load(x) for x in f], 0)
            else: print(f'{k}_{name} 只完成 {n}/10')
        if M31 is not None and (M31.period == name).any(): S['M3.1'] = D.merge(M31, on=['date', 'stock_id'], how='left', validate='1:1').score.to_numpy(); assert np.isfinite(S['M3.1']).all()
        for v, need in (('M4.0', ['M3.1', 'GRU59']), ('M4.1', ['LGB59', 'GRU59']), ('M4.2', ['LGB59', 'LGB69', 'GRU59', 'GRU69']), ('M5.0', ['LGB59', 'LGB69', 'GRU59', 'GRU69', 'KRR69'])) + tuple((k, [k]) for k in ('LGB59', 'LGB69', 'GRU59', 'GRU69', 'KRR69')):
            if not all(k in S for k in need): print(f'{v} {name}：還缺 {[k for k in need if k not in S]}'); continue
            x = D.assign(score=np.mean([q(S[k]) for k in need], 0)); x = x[x.new_ok] if any(k.endswith('69') for k in need) else x; C.merge_scores(v, x); print(f'{v} {name}：{x.date.nunique()} 天')


def main():
    quick = '--quick' in sys.argv; want = [x for x in sys.argv[1:] if not x.startswith('-')] or ['lgb', 'gru', 'krr', 'combine']; P = data()
    if 'lgb' in want: run_lgb(P, quick)
    if 'gru' in want: run_gru(P, quick)
    if 'krr' in want: run_krr(P, quick)
    if 'combine' in want and not quick: combine(P)


if __name__ == '__main__': main()
