"""期末報告的補充檢查。只讀取現有資料，結果另存在 results\\extra_check，不會改到原本的分數。
python extra_check.py            除權息四天的平均、套件版本（約 1 分鐘）
python extra_check.py --refit    再加上重新訓練 M5 的 Fold 4（2026/1～5），和沿用的舊分數比較（約 10 多分鐘）
中斷後再執行會接著跑。"""
import os, sys
from importlib.metadata import version, PackageNotFoundError
import numpy as np, pandas as pd
import common as C

HERE = os.path.join(C.OUT, 'extra_check'); os.makedirs(HERE, exist_ok=True); LINES = []


def say(*a):
    s = ' '.join(map(str, a)); print(s, flush=True); LINES.append(s)


def exdiv():
    P = C.load_panel(); P = P[P.target_r.notna()]
    say('== 除權息前後的日內報酬（bp，100 檔）==')
    for name, a, b in (('2020～2022', '2020-01-01', '2022-12-31'), ('2023～2026/5', '2023-01-01', '2026-05-31')):
        D = P[(P.date >= a) & (P.date <= b)]; far = ~(D[C.EX4] == 1).any(axis=1)
        for lab, m in (('前一日', D.ex_next1 == 1), ('當日', D.ex_today == 1), ('後一日', D.ex_prev1 == 1), ('後兩日', D.ex_prev2 == 1), ('其他日子', far)):
            x = D.loc[m, 'target_r']; say(f'{name} {lab}：平均 {x.mean() * 1e4:+.1f} bp，上漲比例 {(x > 0).mean():.2f}，{len(x):,} 筆')


def versions():
    say('\n== 套件版本 ==')
    for k in ('numpy', 'pandas', 'scipy', 'scikit-learn', 'lightgbm', 'torch', 'matplotlib', 'yfinance', 'requests', 'lxml'):
        try: say(k, version(k))
        except PackageNotFoundError: say(k, '沒有安裝在這個環境')


def refit():
    C.OUT = HERE                                     # 訓練紀錄與暫存檔都寫到 extra_check
    import run_ensemble as E
    E.TARGETS = [p for p in C.PERIODS if p[0] == '2026H1']; E.KEY = {'2026H1': 2026}      # 蔡子喬 的抽樣種子碼用年份
    P = E.data(); E.run_lgb(P, False); E.run_gru(P, False); E.run_krr(P, False)
    _, a, b = E.TARGETS[0]; _, te = E.split(P, a, b); D = P.iloc[te].reset_index(drop=True); q = lambda x: C.pct(x, D.date); load = lambda n: np.load(E.part(n))
    S = {k: load(f'{k}_2026H1') for k in ('LGB59', 'LGB69', 'KRR69')}
    for k in ('GRU59', 'GRU69'): S[k] = np.mean([load(f'{k}_2026H1_{s}') for s in range(5, 15)], 0)
    S['M5.0'] = np.mean([q(S[k]) for k in ('LGB59', 'LGB69', 'GRU59', 'GRU69', 'KRR69')], 0)
    say('\n== 重新訓練 Fold 4 與舊分數的比較（50 檔）==')
    for k, v in S.items():
        J = D.assign(new=np.asarray(v)).merge(C.load_scores(k)[['date', 'stock_id', 'score']], on=['date', 'stock_id'], how='inner', validate='1:1'); J = J[J.top50 & J.target_r.notna()].reset_index(drop=True)
        rho = J.groupby('date')[['new', 'score']].apply(lambda g: g.new.corr(g.score, method='spearman')).mean()
        n, o = C.rule_top25_ex(J.assign(score=J.new)).to_numpy(), C.rule_top25_ex(J).to_numpy(); ar = lambda s: ((2 * s - 1) * J.target_r).groupby(J.date).mean().mean() * 1e4
        say(f'{k}：{J.date.nunique()} 天，每日排名相關 {rho:.4f}，0/1 相同 {(n == o).mean():.1%}，AR（D2）新 {ar(n):.2f}、舊 {ar(o):.2f} bp')


if __name__ == '__main__':
    exdiv(); versions()
    if '--refit' in sys.argv: refit()
    with open(os.path.join(HERE, 'extra_check.txt'), 'w', encoding='utf-8') as f: f.write('\n'.join(LINES))
    print('\n已存到', os.path.join(HERE, 'extra_check.txt'))
