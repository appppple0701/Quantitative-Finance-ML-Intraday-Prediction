"""B1 Logistic、B2 LightGBM、B3 GRU，以及 E22（B2 改用減去當日平均的目標）。
特徵、前處理與模型直接使用 Baseline 資料夾的程式，只改三件事：100 檔訓練、新的時間切分、GRU 5 個種子碼。
python run_baseline.py            全部（跑過的會跳過）
python run_baseline.py --quick    只跑 2023，GRU 只用 1 個種子碼、不存檔"""
import os, sys, time
sys.dont_write_bytecode = True
import numpy as np, pandas as pd
import common as C
BL = os.path.join(C.BASE, 'Baseline'); sys.path.insert(0, BL)
import data_loader as DL, features as FT, preprocess as PP, train as TR   # noqa: E402

START = '2020-04-01'
RUNS = {'B1': ('logit', 'r', 0), 'B2': ('lgbm', 'r', 3), 'B2_demean': ('lgbm', 'demean', 3), 'B3': ('gru', 'r', 5)}


def table():
    """V5 的 data 資料夾有最新的比賽資料；特徵用 100 檔計算"""
    d = os.path.join(C.V5, 'data'); ids = DL.load_universe(d, '100'); assert ids and len(ids) == 100, '找不到 100 檔的股票清單'
    mk, gl = DL.load_market(d, ids), DL.load_global(d); df = PP.add_stateless(FT.build_features(mk, gl)); print(f'特徵表：{df.stock.nunique()} 檔，{df.date.min().date()} ~ {df.date.max().date()}', flush=True); return df


def main():
    quick = '--quick' in sys.argv; df = table(); F = PP.LAYERS['S3']; assert len(F) == 58
    for v, (kind, target, seeds) in RUNS.items():
        for name, a, b in C.PERIODS:
            if quick and name != '2023': continue
            old = C.load_scores(v)
            if not quick and old is not None and (old.period == name).any(): print(v, name, '已完成，跳過'); continue
            tr = df[(df.date >= START) & (df.date < a) & df.r.notna()]; va = df[(df.date >= a) & (df.date <= b) & df.r.notna()]; t0 = time.time(); assert tr.date.max() < va.date.min()
            if kind == 'logit': p, info = TR.fit_logit(tr, va, F, target)
            elif kind == 'lgbm': p, info = TR.fit_lgbm(tr, va, F, target, seeds)
            else: p, info = TR.fit_gru(tr, va, F, target, 1 if quick else seeds, df, 20)
            sec = time.time() - t0; print(f'{v} {name}：訓練到 {tr.date.max().date()}，{len(tr):,} 列，預測 {va.date.nunique()} 天，{info}，{sec:.0f} 秒', flush=True)
            if quick: continue
            C.merge_scores(v, C.fix(va[['date', 'stock']].rename(columns={'stock': 'stock_id'}).assign(score=p)))
            C.log_run(version=v, period=name, train_start=tr.date.min().date(), train_end=tr.date.max().date(), rows=len(tr), features=58, seeds=seeds, trees=str(info), seconds=round(sec, 1))


if __name__ == '__main__': main()
