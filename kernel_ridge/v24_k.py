# v24: kernel ridge on the GPU (random Fourier features) with learned feature scales, more training data and frequent updates. Rules in PREREG_v24.md.
import os, sys, glob, time, json, subprocess
YEARS = os.environ.get('V24_YEARS', '2022,2023,2024,2025,2026').split(','); MINUTES = 150

WORKER = r'''
import sys, os, time, math, json, numpy as np, torch
Y, out, src1, src2 = sys.argv[1:5]; QUICK = os.environ.get('V24_QUICK') == '1'; dev = os.environ.get('V24_DEVICE', 'cuda'); torch.manual_seed(24)
M1, M2, M3 = (256, 256, 256) if QUICK else (1536, 2048, 4096); STEPS, REST, NS, KF = (6, 1, 2, 5) if QUICK else (150, 3, 4, 5); F64 = torch.float64
LS = (4., 6., 8.5, 12., 17., 24.); LAMS = np.logspace(0, 3, 13); t0 = time.time()
Z = np.load(src1, allow_pickle=False); tr, te = Z['tr_' + Y], Z['te_' + Y]; di, lab, X, z = Z['di'], Z['lab'], Z['X'], Z['z']; first = int(di[te].min()); T = lambda a, d=torch.float32: torch.as_tensor(np.asarray(a), dtype=d, device=dev)
def log(*a): print(Y, '%.0fs' % (time.time() - t0), *a, flush=True)


# ---------- inputs: ECDF of the Top100 on the training days -> normal scores, missing = 0
Xtr, Xte = T(X[tr]), T(X[te]); REF = []
for j in range(X.shape[1]):
    a = Xtr[:, j]; a = a[~torch.isnan(a)]; REF.append(torch.sort(a)[0] if len(a) >= 100 else None)


def qn(A):
    O = torch.zeros_like(A)
    for j, a in enumerate(REF):
        if a is None: continue
        v = A[:, j].contiguous(); ok = ~torch.isnan(v); u = v[ok].contiguous(); q = (torch.searchsorted(a, u) + torch.searchsorted(a, u, right=True)).double() / 2 / len(a); O[ok, j] = torch.special.ndtri(q.clamp(1e-3, 1 - 1e-3)).float()
    return O


def groups(d):                                     # rows are sorted by day: day number 0.. for every row and the number of days
    u, g = np.unique(d, return_inverse=True); return u, T(g, torch.long)


Ntr, Nte = qn(Xtr), qn(Xte); utr, gtr = groups(di[tr]); ztr = T(z[tr]); nd = len(utr); V = min(nd // 2, 600); cut = [nd - V + V * k // KF for k in range(KF + 1)]      # fold k: train on days < cut[k], check on [cut[k], cut[k + 1])
seg_of = lambda d: np.searchsorted(np.asarray(cut), d, side='right')                             # 0 = before the first fold, 1..KF = the folds
E_ = None
if src2 != '-':
    K = np.load(src2, allow_pickle=False); dk = K['di']; keep = np.flatnonzero(dk < first); E_ = dict(N=qn(T(K['X'][keep].astype(np.float32)) / T(K['scale'])), z=T(K['z'][keep]), d=dk[keep]); del K
log('training rows', len(tr), 'days', nd, 'test rows', len(te), 'extra rows', 0 if E_ is None else len(E_['d']), 'validation days', V)


def rff(M, seed, F): g = torch.Generator(device=dev).manual_seed(int(seed)); return torch.randn(F, M, generator=g, device=dev), 2 * math.pi * torch.rand(M, generator=g, device=dev)


def phi(N, a, lin, W, b): x = N * a; return torch.cat([math.sqrt(2 / W.shape[1]) * torch.cos(x @ W + b), lin * x], 1)


def demean(P, g, n): c = torch.zeros(n, device=dev).index_add_(0, g, torch.ones(len(g), device=dev)); return P - (torch.zeros(n, P.shape[1], device=dev).index_add(0, g, P) / c[:, None])[g]


def dcorr(p, y, g, n):                             # mean over days of the correlation inside the day
    S = lambda v: torch.zeros(n, device=dev).index_add(0, g, v); c = S(torch.ones_like(y)); p = p - (S(p) / c)[g]; q = y - (S(y) / c)[g]; r = S(p * q) / torch.sqrt((S(p * p) * S(q * q)).clamp_min(1e-20)); return r[c > 5].mean()


def chol(A, b, lam): A = A + lam * torch.eye(len(A), device=dev, dtype=A.dtype); return torch.cholesky_solve(b[:, None], torch.linalg.cholesky(A))[:, 0]


SEG = seg_of(gtr.cpu().numpy()); SI = [torch.as_tensor(np.flatnonzero(SEG == k), device=dev) for k in range(KF + 1)]


def seg_grams(P, y, idx, dtype=F64):               # sums over the days before each fold
    A = torch.zeros(P.shape[1], P.shape[1], device=dev, dtype=dtype); b = torch.zeros(P.shape[1], device=dev, dtype=dtype); O = []
    for i in idx: Q = P[i]; A = A + (Q.T @ Q).to(dtype); b = b + (Q.T @ y[i]).to(dtype); O.append((A, b))
    return O


def folds(a, lin, lams, M, extra, dm=True, seed=7):
    """IC inside the training window for one set of scales and every lambda"""
    W, b = rff(M, seed, len(a)); P0 = phi(Ntr, a, lin, W, b); P = demean(P0, gtr, nd) if dm else P0 - P0.mean(0); G = seg_grams(P, ztr, SI[:-1])
    if extra: G = [(A + Ae, q + qe) for (A, q), (Ae, qe) in zip(G, extra_grams(a, lin, W, b, dm, extra))]
    R = np.zeros((len(lams), KF))
    for k in range(KF):
        i = SI[k + 1]; g = gtr[i] - gtr[i].min()
        for j, lam in enumerate(lams): R[j, k] = float(dcorr(P[i] @ chol(G[k][0], G[k][1], lam).float(), ztr[i], g, int(g.max()) + 1))
    return R


def extra_rows(which, before=None):
    d = E_['d']; m = (d >= 0) if which == 'x' else np.ones(len(d), bool)
    return np.flatnonzero(m if before is None else m & (d < before))


def extra_grams(a, lin, W, b, dm, which, whole=False):
    A = torch.zeros(W.shape[1] + len(a), W.shape[1] + len(a), device=dev, dtype=F64); q = torch.zeros(len(A), device=dev, dtype=F64); O = []; lo = -10 ** 9
    for hi in ([first] if whole else [int(utr[c]) for c in cut[:-1]]):
        ix = np.flatnonzero((E_['d'] >= lo) & (E_['d'] < hi) & ((E_['d'] >= 0) | (which == 'h'))); lo = hi
        for s in np.array_split(ix, max(1, len(ix) // 60000)):
            if len(s) == 0: continue
            i = torch.as_tensor(s, device=dev); u, g = groups(E_['d'][s]); P = phi(E_['N'][i], a, lin, W, b); y = E_['z'][i]
            if dm: P = demean(P, g, len(u)); y = demean(y[:, None], g, len(u))[:, 0]
            A = A + (P.T @ P).double(); q = q + (P.T @ y).double()
        O.append((A, q))
    return O[-1] if whole else O


def final(a, lin, lam, extra, dm, seeds, M=M3):
    R = []
    for s in seeds:
        W, b = rff(M, 1000 + s, len(a)); P0 = phi(Ntr, a, lin, W, b); P = demean(P0, gtr, nd) if dm else P0 - P0.mean(0); A, q = (P.T @ P).double(), (P.T @ ztr).double(); del P, P0
        if extra: Ae, qe = extra_grams(a, lin, W, b, dm, extra, whole=True); A, q = A + Ae, q + qe
        R.append((phi(Nte, a, lin, W, b) @ chol(A, q, lam).float()).cpu().numpy())
    return np.array(R)


def updated(a, lin, lam, dm, seeds, HL=(None, 500., 250., 125.), step=5, M=M2):
    """model refreshed every 5 days with the new answers; older days lose weight with half-life HL"""
    ld = np.flatnonzero(lab[te]); dte = di[te]; days = np.unique(dte); O = {h: np.zeros((len(seeds), len(te)), np.float32) for h in HL}
    for si, s in enumerate(seeds):
        W, b = rff(M, 1000 + s, len(a)); P = phi(Ntr, a, lin, W, b); P = demean(P, gtr, nd); Q0 = phi(Nte, a, lin, W, b); ul, gl = groups(dte[ld]); Q = torch.zeros_like(Q0); Q[T(ld, torch.long)] = demean(Q0[T(ld, torch.long)], gl, len(ul)); zt = T(z[te])
        for h in HL:
            w = torch.ones(len(tr), device=dev) if h is None else .5 ** ((first - T(di[tr])) / h); A, q = ((P * w[:, None]).T @ P).double(), (P.T @ (w * ztr)).double()
            for c in range(0, len(days), step):
                now = np.isin(dte, days[c:c + step]); i = T(np.flatnonzero(now), torch.long); O[h][si, now] = (Q0[i] @ chol(A, q, lam).float()).cpu().numpy(); u = T(np.flatnonzero(now & lab[te]), torch.long)
                f = 1. if h is None else .5 ** (step / h); A, q = f * A + (Q[u].T @ Q[u]).double(), f * q + (Q[u].T @ zt[u]).double()
    return O


REC = {}
def save(kind, P, **kw): np.savez_compressed('%s/%s_%s.npz' % (out, kind, Y), P=P.astype(np.float32), **kw)


F = Ntr.shape[1]; one = torch.ones(F, device=dev)
def pick(cands, extra):                            # cands: (name, scales, lin, demean); the best mean over the folds, inside the training window only
    best = None
    for nm, a, lin, dm in cands:
        R = folds(a, lin, LAMS, M2, extra, dm); m = R.mean(1); j = int(m.argmax())
        if best is None or m[j] > best[0]: best = (float(m[j]), nm, a, lin, dm, float(LAMS[j]), R[j].round(4).tolist())
    return best


iso = [('l%g%s' % (l, '' if dm else ' global'), one / l, 0., dm) for l in LS for dm in (True, False)]
for kind, extra in (('iso', None), ('isox', 'x'), ('isoh', 'h')):
    if extra and E_ is None: continue
    B = pick(iso if kind == 'iso' else [c for c in iso if c[3]], extra); REC[kind] = B[0], B[1], B[5], B[6]; save(kind, final(B[2], B[3], B[5], extra, B[4], range(8 if not QUICK else 2)), val=B[0], lam=B[5]); log(kind, 'inside IC %.4f' % B[0], B[1], 'lambda %.1f' % B[5], B[6])
    if kind == 'iso': I = B
B = I if I[4] else pick([c for c in iso if c[3]], None); U = updated(B[2], B[3], B[5], True, range(3 if not QUICK else 1)); [save('isoup' + ('inf' if h is None else '%d' % h), p) for h, p in U.items()]; log('updated every 5 days')


# ---------- learned scales: gradient of the fold correlation; prior: log scale ~ N(0, 0.5^2)
def learn(seed, base):
    s = torch.zeros(F, device=dev, requires_grad=True); ll = torch.tensor(math.log(float(1 / base[2][0])), device=dev, requires_grad=True); lm = torch.tensor(math.log(base[5]), device=dev, requires_grad=True); li = torch.tensor(math.log(.05), device=dev, requires_grad=True); opt = torch.optim.Adam([dict(params=[s], lr=.05), dict(params=[ll, lm, li], lr=.03)]); H = []
    rng = np.random.default_rng([24, seed]); nv = sum(len(i) for i in SI[1:])
    for it in range(STEPS):
        for g in opt.param_groups: g['lr'] = (.05 if len(g['params']) == 1 else .03) * .5 * (1 + math.cos(math.pi * it / STEPS)) + 1e-4
        W, b = rff(M1, 10 ** 6 * (seed + 1) + it, F); a = torch.exp(s - ll); lin = torch.exp(li); P = demean(phi(Ntr, a, lin, W, b), gtr, nd); G = seg_grams(P, ztr, SI[:-1], torch.float32); L = 0.; bw = rng.dirichlet(np.ones(KF)) * KF
        for k in range(KF): i = SI[k + 1]; g = gtr[i] - gtr[i].min(); L = L + bw[k] * dcorr(P[i] @ chol(G[k][0], G[k][1], torch.exp(lm)), ztr[i], g, int(g.max()) + 1) / KF
        loss = -L + (s ** 2).sum() / (2 * .25) / (.15 * nv); opt.zero_grad(); loss.backward(); opt.step(); H.append(float(L))
    return s.detach(), float(ll), float(lm), float(li), H


ST = []
for r in range(REST):
    s, ll, lm, li, H = learn(r, I); ST.append((s, ll, li)); n = max(1, len(H) // 10); log('learn', r, 'fold IC first %.4f last %.4f' % (np.mean(H[:n]), np.mean(H[-n:])), 'l %.1f lambda %.1f linear %.3f' % (math.exp(ll), math.exp(lm), math.exp(li)), 'scales %.2f to %.2f' % (float(torch.exp(s).min()), float(torch.exp(s).max())))
np.savez('%s/scales_%s.npz' % (out, Y), s=np.stack([s.cpu().numpy() for s, _, _ in ST]), l=[x[1] for x in ST], lin=[x[2] for x in ST])
for kind, extra in (('ard', None), ('ardx', 'x'), ('ardh', 'h')):
    if extra and E_ is None: continue
    P, v = [], []
    for r, (s, ll, li) in enumerate(ST):
        B = pick([('x%g' % f, torch.exp(s - ll) / f, math.exp(li) * f, True) for f in (.7, 1., 1.4)], extra); v.append((round(B[0], 4), B[1], round(B[5], 1))); P.append(final(B[2], B[3], B[5], extra, True, range(10 * r, 10 * r + NS)))
        if kind == 'ard': U = updated(B[2], B[3], B[5], True, [10 * r]); [ST[r] + ()]; UP = {h: np.concatenate([UP[h], p]) for h, p in U.items()} if r else U
    save(kind, np.concatenate(P)); log(kind, 'inside IC, scale, lambda', v)
    if kind == 'ard': [save('ardup' + ('inf' if h is None else '%d' % h), p) for h, p in UP.items()]
print(Y, 'finished %.0fs' % (time.time() - t0), flush=True)
'''


def main():
    t0 = time.time(); f = lambda n: glob.glob('/kaggle/input/**/' + n, recursive=True)[0]; src1, src2 = f('tab24.npz'), f('tabk.npz'); out = '/kaggle/working'; open('/tmp/w.py', 'w').write(WORKER); ng = len(subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout.strip().splitlines()); print('gpus', ng, flush=True)      # noqa: E731
    jobs, run, stat = list(YEARS), [], {}
    while jobs or run:
        while jobs and len(run) < max(ng, 1) and time.time() - t0 < MINUTES * 60:
            Y = jobs.pop(0); slot = [i for i in range(max(ng, 1)) if i not in [r[1] for r in run]][0]; run.append((subprocess.Popen([sys.executable, '/tmp/w.py', Y, out, src1, src2], env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(slot)), stdout=open('%s/log_%s.txt' % (out, Y), 'w'), stderr=subprocess.STDOUT), slot, Y, time.time()))
        if jobs and time.time() - t0 >= MINUTES * 60: stat.update({Y: 'not started' for Y in jobs}); jobs = []
        time.sleep(2)
        for r in [r for r in run if r[0].poll() is not None]:
            run.remove(r); stat[r[2]] = r[0].returncode; print('done', r[2], 'exit', r[0].returncode, '%.0fs' % (time.time() - r[3]), 'total %.0fs' % (time.time() - t0), flush=True)
            if r[0].returncode: print(open('%s/log_%s.txt' % (out, r[2])).read()[-2000:], flush=True); jobs = jobs if sum(1 for v in stat.values() if v) < 2 else []
    json.dump(stat, open(out + '/summary.json', 'w')); print('total %.0fs' % (time.time() - t0), flush=True)


if __name__ == '__main__': main()
