"""訓練 M2.0、M3.0、M3.1（都是 LightGBM）。跑過的期間會跳過，中斷後可以直接再執行。
python run_lgbm.py            全部
python run_lgbm.py --quick    只跑 M3.1 的 2023，用來確認程式能動"""
import os, sys, time
import numpy as np, pandas as pd, lightgbm as lgb
import common as C

SMALL = dict(num_leaves=15, min_data_in_leaf=500); DEEP = dict(num_leaves=63, min_data_in_leaf=200)
# 版本：特徵、參數、種子碼、最少棵數、期間
RUNS = {'M2.0': (C.V5RE169, SMALL, (1, 2, 3), 1, None), 'M3.0': (C.SEL59, SMALL, (1, 2, 3), 20, C.DEV),
        'M3.0_s17': (C.SEL59, SMALL, (17,), 20, C.DEV), 'M3.1': (C.SEL59, DEEP, (17,), 20, None)}


def weight(e):
    w = np.minimum(np.abs(e), .05); return w / w.mean()


def fit_predict(T, te, feats, prm, least):
    """最後 120 個交易日決定棵數，再用全部訓練資料重訓"""
    ds = lambda D: lgb.Dataset(D[feats].to_numpy(np.float32), D.y_resid.astype(int).to_numpy(), weight=weight(D.resid_r.to_numpy()))
    cut = np.sort(T.date.unique())[-120]; tr = ds(T[T.date < cut]); va = lgb.Dataset(T.loc[T.date >= cut, feats].to_numpy(np.float32),
        T.loc[T.date >= cut, 'y_resid'].astype(int).to_numpy(), weight=weight(T.loc[T.date >= cut, 'resid_r'].to_numpy()), reference=tr)
    m = lgb.train(prm, tr, 1000, valid_sets=[va], callbacks=[lgb.early_stopping(100, verbose=False)]); n = max(m.best_iteration, least)
    m = lgb.train(prm, ds(T), n); return m.predict(te[feats].to_numpy(np.float32)), n


def main():
    quick = '--quick' in sys.argv; P = C.load_panel(C.SEL59 + C.V5RE169); L = P[P.target_r.notna() & P.resid_r.notna()]; log = os.path.join(C.OUT, 'train_log.csv')
    for v, (feats, shape, seeds, least, only) in RUNS.items():
        if quick and v != 'M3.1': continue
        for name, a, b in C.PERIODS:
            if (only and name not in only) or (quick and name != '2023'): continue
            old = C.load_scores(v)
            if old is not None and (old.period == name).any(): print(v, name, '已完成，跳過'); continue
            T = L[(L.date >= C.TRAIN_START) & (L.date < a)]; te = P[(P.date >= a) & (P.date <= b)]; t0 = time.time(); S, N = [], []
            assert T.date.max() < te.date.min()
            for s in seeds:
                p, n = fit_predict(T, te, feats, dict(objective='binary', learning_rate=.02, feature_fraction=.8, bagging_fraction=.8, bagging_freq=1, lambda_l2=1., verbose=-1, seed=s, deterministic=True, force_col_wise=True, **shape), least); S.append(p); N.append(n)
            sec = time.time() - t0; D = te[['date', 'stock_id']].assign(score=np.mean(S, 0)); C.save_scores(v, D if old is None else pd.concat([old[D.columns], D], ignore_index=True))
            pd.DataFrame([dict(version=v, period=name, train_start=T.date.min().date(), train_end=T.date.max().date(), rows=len(T), features=len(feats), seeds=len(seeds), trees='/'.join(map(str, N)), seconds=round(sec, 1), lightgbm=lgb.__version__)]).to_csv(log, mode='a', header=not os.path.exists(log), index=False)
            print(f'{v} {name}：訓練到 {T.date.max().date()}，{len(T):,} 列，棵數 {N}，{sec:.0f} 秒', flush=True)


if __name__ == '__main__': main()
