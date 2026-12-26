"""讀 results/scores 的分數，計算主表、改進過程、大盤與選股拆解、單一模型比較。結果都是彙總數字，沒有逐股資料。
python evaluate.py           只看開發期（選最佳方法時用）
python evaluate.py --final   選好以後才用：加上 Phase 1、Phase 2"""
import os, sys
import numpy as np, pandas as pd
import common as C

POS = ('B1', 'B2', 'B3', 'M1')                                       # D2 = 分數大於 0；其他 = 前 25 檔加除權息規則
MAIN = ['B1', 'B2', 'B3', 'M1.6', 'M2.0', 'M3.1', 'M4.0', 'M5.0']
STEPS = [('E22', 'B2', 'B2_demean', 'D1'), ('E10', 'M1.6', 'M1.6_lam025', 'D2'), ('E13', 'M2.0', 'M3.0', 'D1'), ('E14', 'M3.0_s17', 'M3.1', 'D1'),
         ('E15', 'M3.1', 'M4.0', 'D1'), ('E17', 'M4.0', 'M4.1', 'D1'), ('E18', 'M4.1', 'M4.2', 'D1'), ('E18 單一模型', 'LGB59', 'LGB69', 'D1'), ('E19', 'M4.2', 'M5.0', 'D1')]
SINGLE = ['LGB59', 'LGB69', 'GRU59', 'GRU69', 'KRR69']
OUT = []


def say(s=''): print(s); OUT.append(str(s))


def daily(v, B):
    """每天的指標（bp）"""
    S = C.load_scores(v)
    if S is None: return None, 0
    X = B[B.period.isin(S.period.unique())].merge(S[['date', 'stock_id', 'score']], on=['date', 'stock_id'], how='left', validate='1:1')
    gone = X.groupby('date').score.count(); gone = gone[(gone == 0) & (gone.index >= '2026-11-16')].index
    if len(gone): say(f'{v}：Phase 2 有 {len(gone)} 天還沒有分數，先不計，請補齊'); X = X[~X.date.isin(gone)].copy()
    lost = int((X.groupby('date').score.count() == 0).sum()); X['d1'] = C.top25(X); X['d2'] = (X.score > 0).astype(int) if v.startswith(POS) else C.rule_top25_ex(X)
    X['r'] = X.target_r * 1e4; X['a1'] = (2 * X.d1 - 1) * X.r; X['a2'] = (2 * X.d2 - 1) * X.r; X['hit'] = np.where(X.r == 0, np.nan, X.a2 > 0); g = X.groupby('date')
    D = g.agg(period=('period', 'first'), AR_D1=('a1', 'mean'), AR_D2=('a2', 'mean'), hit=('hit', 'mean'), n_ones=('d2', 'sum'), q=('d2', 'mean'), m=('r', 'mean'))
    rk = lambda c: g[c].rank(); a, b = rk('score'), rk('r'); Z = pd.DataFrame({'date': X.date, 'a': a, 'b': b.where(a.notna())}); h = Z.groupby('date'); a, b = Z.a - h.a.transform('mean'), Z.b - h.b.transform('mean')
    s = pd.DataFrame({'date': X.date, 'ab': a * b, 'aa': a * a, 'bb': b * b}).groupby('date').sum(); D['IC'] = s.ab / np.sqrt(s.aa * s.bb).replace(0, np.nan)
    D['all0'] = -D.m; D['timing'] = (2 * D.q - 1) * D.m; D['select'] = D.AR_D2 - D.timing; return D, lost


def stats(D):
    x = D.AR_D2; return {'天數': len(D), 'AR': x.mean(), 'IC': D.IC.mean(), '標準差': x.std(), 'Sharpe': x.mean() / x.std(), '命中率': D.hit.mean(), '贏全0': (x - D.all0).mean(), 't': C.nw_t(x - D.all0), 'AR_D1': D.AR_D1.mean()}


def show(title, T, f): T = pd.DataFrame(T); say('\n=== ' + title); say(T.to_string(index=False, float_format=lambda x: f'{x:.3f}')); T.to_csv(os.path.join(C.OUT, f + '.csv'), index=False, encoding='utf-8-sig')


def main():
    P = C.load_panel(); P['period'] = C.period_of(P.date); use = [x[0] for x in C.PERIODS] if '--final' in sys.argv else C.DEV; B = P[P.top50 & P.target_r.notna() & P.period.isin(use)].reset_index(drop=True); say('有答案的交易日：' + str(B.groupby('period').date.nunique().to_dict()))
    names = list(dict.fromkeys(MAIN + [x for s in STEPS for x in s[1:3]] + SINGLE)); A = {}
    for v in names:
        D, lost = daily(v, B)
        if D is None: say(f'{v}：還沒有分數'); continue
        A[v] = D
        if lost: say(f'{v}：有 {lost} 天沒有分數（D1 依股票代號、D2 依規則補齊）')
    pd.concat([d.assign(version=v) for v, d in A.items()]).to_csv(os.path.join(C.OUT, 'daily.csv'), encoding='utf-8-sig')
    R = []
    for v in MAIN:
        if v not in A: continue
        D = A[v]; R += [dict(方法=v, 期間=p, **stats(D[D.period == p])) for p in [x[0] for x in C.PERIODS] if (D.period == p).any()]
        d = D[D.period.isin(C.DEV)]
        if set(d.period) == set(C.DEV): R.append(dict(方法=v, 期間='開發期', **stats(d)))
    show('主表（AR 使用 D2，單位 bp／天）', R, 'main'); R = []
    for e, a, b, rule in STEPS:
        if a not in A or b not in A: continue
        J = A[a][A[a].period.isin(C.DEV)].join(A[b].add_suffix('_b'), how='inner')
        if set(J.period) != set(C.DEV): continue
        d = J[f'AR_{rule}_b'] - J[f'AR_{rule}']; f = d.groupby(J.period).mean(); w = int((f > 0).sum()); t = C.nw_t(d); ic = J.IC_b - J.IC
        R.append({'實驗': e, '比較': f'{a} → {b}', '決策': rule, 'AR差': d.mean(), 't': t, 'IC差': ic.mean(), 'IC的t': C.nw_t(ic), '贏的Fold': f'{w}/4', '證據': '支持' if t >= 2 and w >= 3 else '方向一致' if w >= 3 and d.mean() > 0 else '不支持'})
    show('改進過程（開發期）', R, 'steps')
    show('大盤與選股拆解（開發期，D2）', [{'方法': v, '大盤': d['timing'].mean(), '大盤標準差': d['timing'].std(), '選股': d['select'].mean(), '選股標準差': d['select'].std()} for v in MAIN if v in A for d in [A[v][A[v].period.isin(C.DEV)]] if len(d)], 'decompose')
    if all(v in A for v in SINGLE + ['M5.0']):
        show('單一模型與平均（開發期）', [{'模型': v, 'IC': d.IC.mean(), 'AR_D1': d.AR_D1.mean()} for v in SINGLE + ['M4.2', 'M5.0'] for d in [A[v][A[v].period.isin(C.DEV)]]], 'single')
        X = B[B.period.isin(C.DEV)][['date', 'stock_id']]
        for v in SINGLE: X = X.merge(C.load_scores(v)[['date', 'stock_id', 'score']].rename(columns={'score': v}), on=['date', 'stock_id'], how='left')
        K = X.groupby('date')[SINGLE].corr(method='spearman').groupby(level=1, sort=False).mean().loc[SINGLE]; show('五個模型的每日排名相關', K.reset_index(names='模型'), 'corr')
    have = [v for v in MAIN if v in A and set(A[v].period) >= set(C.DEV)]
    if have:
        best = max(have, key=lambda v: A[v][A[v].period.isin(C.DEV)].AR_D2.mean()); R = []
        for v in have:
            if v == best: continue
            J = A[best][A[best].period.isin(C.DEV)].join(A[v].add_suffix('_b'), how='inner'); d = J.AR_D2 - J.AR_D2_b; R.append({'AR最高': best, '比較對象': v, 'AR差': d.mean(), 't': C.nw_t(d), '贏的Fold': f'{int((d.groupby(J.period).mean() > 0).sum())}/4'})
        show('開發期 AR 最高的方法與其他方法比較（D2）', R, 'best')
    open(os.path.join(C.OUT, 'summary.txt'), 'w', encoding='utf-8').write('\n'.join(OUT)); print('\n結果存在', C.OUT)


if __name__ == '__main__': main()
