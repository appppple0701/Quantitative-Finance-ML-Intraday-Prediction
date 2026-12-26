"""把已經有的分數轉成統一格式：M1（自己的 V5）、M4 與 M5（蔡子喬 的樣本外分數）。M4.0 需要先跑完 run_lgbm.py。"""
import os
import numpy as np, pandas as pd
import common as C


def v5():
    D = []
    for f, keep in (('exp1_cv_scores.csv', C.DEV), ('exp1_p1_scores.csv', ['P1'])):
        x = pd.read_csv(os.path.join(C.V5, 'output_v6', f), dtype={'stock': str}, encoding='utf-8-sig', usecols=['stock', 'date', 'SEL', 'MKT:V5RIDGE']).rename(columns={'stock': 'stock_id'}); x = C.fix(x)
        D.append(x[np.isin(C.period_of(x.date), keep)])
    D = pd.concat(D, ignore_index=True)
    for v, lam in (('M1.6', .5), ('M1.6_lam025', .25)): C.merge_scores(v, D.assign(score=lam * D['MKT:V5RIDGE'] + D.SEL))
    print(f'M1.6：{D.date.nunique()} 天，{D.date.min().date()} ~ {D.date.max().date()}')


def a_models():
    O = C.fix(pd.read_parquet(os.path.join(C.V19, 'v19', 'oos_2023_2026', 'v19_oos_2023_2026.parquet'))); O = O[np.isin(C.period_of(O.date), C.DEV)].reset_index(drop=True); d = O.date.to_numpy()
    for v, c in (('M4.2', 'G18'), ('M5.0', 'G19'), ('LGB59', 'r_LGB'), ('LGB69', 'r_LGB22'), ('GRU59', 'r_RNN'), ('GRU69', 'r_RNN22'), ('KRR69', 'r_KRR')): C.merge_scores(v, O.assign(score=O[c]))
    C.merge_scores('M4.1', O.assign(score=(C.pct(O.r_LGB, d) + C.pct(O.r_RNN, d)) / 2)); print(f'M4、M5：{O.date.nunique()} 天')
    L = C.load_scores('M3.1')
    if L is None or not set(C.DEV) <= set(L.period): print('M3.1 還沒跑完開發期，先不做 M4.0'); return
    J = O[['date', 'stock_id', 'r_RNN']].merge(L[['date', 'stock_id', 'score']], on=['date', 'stock_id'], how='left', validate='1:1'); assert J.score.notna().all()
    C.merge_scores('M4.0', J.assign(score=(C.pct(J.score, d) + C.pct(J.r_RNN, d)) / 2)); print('M4.0 完成')


if __name__ == '__main__': v5(); a_models()
