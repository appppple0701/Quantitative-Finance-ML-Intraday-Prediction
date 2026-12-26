"""M1（V5）的 Phase 2：訓練到 11/15 一次，預測 11/16～12/24。直接使用 V5 資料夾的 v5_pipeline.py。
會先重算一次 Phase 1，和之前存的分數比對，確認做法相同。"""
import os, sys, time
sys.dont_write_bytecode = True
from types import SimpleNamespace
import numpy as np, pandas as pd
import common as C
os.chdir(C.V5); sys.path.insert(0, C.V5)
import v5_pipeline as v5                                                 # noqa: E402


def fit(df, target, a, b):
    """和 v6_exp1_market.py 的 stage_p1 相同：選股分數 SEL、大盤分數 MKT"""
    tr = (df.date >= '2020-04-01') & (df.date < a); te = (df.date >= a) & (df.date <= b) & df.r.notna() & df.stock.isin(target); cols = v5.choose_cols(df, tr, True); day = v5.day_level_cols(df[tr], cols)
    sel, _ = v5.train_predict(df[tr], df[te], cols, v5.Cfg(seeds=(0, 1, 2)), methods=('SELONLY',)); m, _ = v5.fit_market(df[tr], df[te], day, target)
    D = df.loc[te, ['date', 'stock']].copy(); D['SEL'] = sel['SEL'].reindex(D.index); D['MKT'] = D.date.map(m); return D.rename(columns={'stock': 'stock_id'}), df[tr].date.max(), int(tr.sum()), len(cols), len(day)


def main():
    a = SimpleNamespace(data_dir='data', pool_dir=None, extra_features='features_extra_daily.pkl,features_crawl.pkl', extra_groups='K_pre,L_macro,M_cal,T1_chip,K_pre_stk', exposure=False, min_coverage=.01)
    _, _, df = v5.prepare(a); v5.VERBOSE = False; target = set(v5._read_sample('sample_submission.csv')['id'].astype(str)); assert len(target) == 50
    print('比賽資料到', df.loc[df.r.notna(), 'date'].max().date()); P = dict((n, (s, e)) for n, s, e in C.PERIODS)
    D, *_ = fit(df, target, *P['P1']); D = C.fix(D); O = C.fix(pd.read_csv(os.path.join('output_v6', 'exp1_p1_scores.csv'), dtype={'stock': str}, encoding='utf-8-sig').rename(columns={'stock': 'stock_id'})); J = D.merge(O[['date', 'stock_id', 'SEL', 'MKT:V5RIDGE']], on=['date', 'stock_id'], suffixes=('', '_old'))
    s, t = .5 * J.MKT + J.SEL, .5 * J['MKT:V5RIDGE'] + J.SEL_old; print(f'Phase 1 重算比對：{len(J):,} 列，分數相關 {np.corrcoef(s, t)[0, 1]:.4f}，0/1 決策相同 {((s > 0) == (t > 0)).mean():.1%}')
    t0 = time.time(); D, end, n, k, m = fit(df, target, *P['P2']); sec = time.time() - t0; D = C.fix(D)
    for v, lam in (('M1.6', .5), ('M1.6_lam025', .25)): C.merge_scores(v, D.assign(score=lam * D.MKT + D.SEL))
    C.log_run(version='M1.6', period='P2', train_start='2020-04-01', train_end=end.date(), rows=n, features=k, seeds=3, seconds=round(sec, 1))
    print(f'M1.6 Phase 2：訓練到 {end.date()}，{n:,} 列，{k} 個特徵（大盤 {m} 個），預測 {D.date.nunique()} 天，到 {D.date.max().date()}，{sec:.0f} 秒')


if __name__ == '__main__': main()
