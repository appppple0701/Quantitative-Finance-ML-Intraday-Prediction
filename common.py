"""共用設定：路徑、期間、特徵集合、決策規則、讀寫分數檔。其他程式都會用到這個檔。"""
import os, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
# 資料根目錄（底下要有 V5、V19、Baseline）：環境變數 FP_BASE > 本資料夾（有 V5/data 時）> 上一層
BASE = os.environ.get('FP_BASE') or (HERE if os.path.isdir(os.path.join(HERE, 'V5', 'data')) else os.path.dirname(HERE))
V19 = os.path.join(BASE, 'V19')                                      # 蔡子喬 給的資料
V5 = os.path.join(BASE, 'V5')                                        # 自己的 V5
OUT = os.path.join(HERE, 'results'); SCORES = os.path.join(OUT, 'scores')
os.makedirs(SCORES, exist_ok=True)

TRAIN_START = pd.Timestamp('2020-03-02')
# 名稱、開始日、結束日。每一段都只用開始日以前的資料訓練一次
PERIODS = [('2023', '2023-01-01', '2023-12-31'), ('2024', '2024-01-01', '2024-12-31'), ('2025', '2025-01-01', '2025-12-31'),
           ('2026H1', '2026-01-01', '2026-05-31'), ('P1', '2026-06-01', '2026-09-30'), ('P2', '2026-11-16', '2026-12-24')]
DEV = ['2023', '2024', '2025', '2026H1']
EX4 = ['ex_today', 'ex_next1', 'ex_prev1', 'ex_prev2']
SEL59 = ["xr_cx_gb60_d_absr", "xr_cx_ib250_m_gb250", "C__K_adr_prem_chg_1", "C__sector_ret_1", "xr_cx_ib60_m_gb60", "C__margin_util", "absr_60", "kx_adr_prem_chg_x_beta", "kx_sector_x_beta", "trust_net", "xr_trust_net", "cx_ib20_m_gb20", "us_gspc_ret1_lag1", "xr_cx_ib20_m_gb20", "xr_cx_rv_x_night", "C__gap_mean_5", "cx_trust_m_foreign", "xr_cx_trust_m_foreign", "a158_QTLD5", "xr_kx_adr_prem_chg_x_beta", "xr_cx_ib250_d_absr", "gap", "xr_kx_dt_rel_x_ret1", "range", "xr_range", "a158_STD30", "mkt_intra_5", "a158_MIN5", "cx_ib60_d_absr", "xr_intra_bias_60", "C__dself_net", "sector_intra_prev", "xr_dealer_self_net", "kx_dt_rel_x_ret1", "a158_RESI10", "C__intra_sharpe_20", "C__rank_sbl_sell_vol", "group", "xr_dow_bias_e", "kx_sbl_sell_p_short", "C__std_5", "is_fin", "a158_RESI20", "xr_kx_dt_imb_x_intra", "cx_gb20_m_gb60", "xr_cx_foreign_acc", "a158_RESI30", "cx_foreign_acc", "C__sbl_chg_vol", "xr_trust_net_5d", "a158_MAX10", "kx_inst_m_margin", "xr_kx_short_all_chg", "a158_CORD10", "C__dself_net_20", "C__daytrade_imb", "C__margin_chg_vol", "C__short_chg5", "kx_margin_m_short"]
NEW10 = ["basis", "basis_rel", "inst_part", "ep", "dy", "sim", "sim_us", "sim_tw", "cl_side", "cl_left"]
V5RE169 = ["C__kmid", "C__klen", "C__kup", "C__klow", "C__ksft", "C__kmid2", "C__ret1", "C__roc_5", "C__ma_bias_5", "C__rsv_5", "C__roc_10", "C__ma_bias_10", "C__rsv_10", "C__roc_20", "C__ma_bias_20", "C__rsv_20", "C__roc_60", "C__ma_bias_60", "C__rsv_60", "C__std_5", "C__range_5", "C__std_20", "C__range_20", "C__std_60", "C__range_60", "C__std_ratio_5_20", "C__atr_rel", "C__bb_width", "C__vchg_1", "C__vrel_5", "C__vrel_20", "C__vrel_60", "C__amt_rel20", "C__size_rel20", "C__corr_rv_20", "C__f_net", "C__f_net_5", "C__f_net_20", "C__trust_net", "C__trust_net_5", "C__trust_net_20", "C__dself_net", "C__dself_net_5", "C__dself_net_20", "C__dhedge_net", "C__dhedge_net_5", "C__dhedge_net_20", "C__inst", "C__inst_5", "C__f_streak", "C__fhold", "C__fhold_d1", "C__fhold_d5", "C__fhold_d20", "C__rsi", "C__rsi_chg5", "C__macd_rel", "C__sma_bias", "C__bb_pctb", "C__intra_mean_5", "C__intra_mean_20", "C__intra_mean_60", "C__up_rate_20", "C__intra_std_20", "C__intra_sharpe_20", "C__gap", "C__gap_mean_5", "C__gap_mean_20", "C__gap_intra_corr_60", "C__rank_ret1", "C__rank_roc_5", "C__rank_roc_10", "C__rank_roc_20", "C__rank_roc_60", "C__rank_ma_bias_5", "C__rank_ma_bias_10", "C__rank_ma_bias_20", "C__rank_ma_bias_60", "C__rank_rsv_5", "C__rank_rsv_10", "C__rank_rsv_20", "C__rank_rsv_60", "C__kmid_vs_mkt", "C__ret1_vs_mkt", "C__mkt_kmid", "C__mkt_ret1", "C__mkt_up_ratio", "C__mkt_f_net", "C__ixic_ret1", "C__ixic_ret5", "C__ixic_ret20", "C__ixic_ma20_bias", "C__ixic_std20", "C__gspc_ret1", "C__gspc_ret5", "C__gspc_ret20", "C__gspc_ma20_bias", "C__gspc_std20", "C__twii_ret1", "C__twii_ret5", "C__twii_ret20", "C__twii_ma20_bias", "C__twii_std20", "C__ks11_ret1", "C__ks11_ret5", "C__ks11_ret20", "C__ks11_ma20_bias", "C__ks11_std20", "C__vix", "C__vix_chg1", "C__vix_rel20", "C__txoi_chg1", "C__txoi_chg5", "C__txoi_z20", "C__us_minus_tw_ret1", "C__staleness_days", "C__I_dow", "C__I_month", "C__I_dom", "C__I_gap_days", "C__I_is_month_last_bd", "C__is_settle_day", "C__bdays_to_settle", "C__M_is_month_last_bd", "C__is_month_first_bd", "C__is_quarter_last_bd", "C__tx_night_ret", "C__tx_night_absret", "C__tx_night_range", "C__adr_ret_1", "C__adr_prem", "C__adr_prem_chg_1", "C__adr_prem_z20", "C__sector_ret_1", "C__sector_ret_5", "C__sector_rel_1", "C__margin_chg_vol", "C__margin_util", "C__margin_chg5", "C__short_chg_vol", "C__short_margin_ratio", "C__short_chg5", "C__offset_vol", "C__sbl_sell_vol", "C__sbl_bal_v20", "C__sbl_chg_vol", "C__sbl_chg5_v20", "C__daytrade_ratio", "C__daytrade_ratio_rel20", "C__daytrade_imb", "C__rank_margin_chg_vol", "C__rank_sbl_sell_vol", "C__rank_daytrade_ratio", "C__n225_gap", "C__ks11_gap", "C__asia_gap_mean", "C__sox_ret_1", "C__sox_ret_5", "C__sox_rel_ixic_1", "C__tsm_ret_1", "C__K_adr_prem", "C__K_adr_prem_chg_1", "C__K_adr_prem_z20", "C__twd_ret_1", "C__twd_ret_5", "C__tnx_chg_1", "C__tnx_chg_5", "C__dxy_ret_1", "C__dxy_ret_5"]


def fix(D):
    D['date'] = pd.to_datetime(D['date']).astype('datetime64[ns]'); D['stock_id'] = D['stock_id'].astype(str); return D


def period_of(dates):
    d = pd.to_datetime(pd.Series(np.asarray(dates))); o = pd.Series('', index=d.index, dtype=object)
    for n, a, b in PERIODS: o[(d >= a) & (d <= b)] = n
    return o.to_numpy()


def fill_answers(P):
    """特徵表產生時還沒有收盤的日子（12/24），用自己下載的比賽資料補答案：r = 還原收盤 / 還原開盤 - 1"""
    last = P.loc[P.target_r.notna(), 'date'].max(); new = P.date > last; R = []
    if not new.any(): return P
    for s in P.stock_id.unique():
        f = os.path.join(V5, 'data', 'live_data', 'market', s + '.csv')
        if os.path.exists(f):
            x = pd.read_csv(f, encoding='utf-8-sig', usecols=['date', 'etl:adj_open', 'etl:adj_close']); x.columns = [{'etl:adj_open': 'o', 'etl:adj_close': 'c'}.get(c, c) for c in x.columns]; R.append(x[(x.o > 0) & (x.c > 0)].assign(stock_id=s))
    if not R: print(f'注意：找不到比賽資料，{last.date()} 之後沒有答案'); return P
    R = fix(pd.concat(R, ignore_index=True)); R['r_new'] = R.c / R.o - 1; J = P[['date', 'stock_id', 'target_r']].merge(R[['date', 'stock_id', 'r_new']], on=['date', 'stock_id'], how='left', validate='1:1')
    e = (J.target_r - J.r_new).abs().max()
    if not e < 1e-4: print(f'注意：比賽資料和特徵表的答案最大差 {e:.6f}，請先檢查')
    P = P.copy(); got = new.to_numpy() & J.r_new.notna().to_numpy(); P.loc[got, 'target_r'] = J.r_new.to_numpy()[got]; m = P[got].groupby('date').target_r.transform('mean'); P.loc[got, 'resid_r'] = P.loc[got, 'target_r'] - m; P.loc[got, 'y_resid'] = (P.loc[got, 'resid_r'] > 0).astype(float)
    if not got.any(): print(f'注意：比賽資料還沒有 {P.date.max().date()} 的答案')
    return P


def load_panel(feats=()):
    P = fix(pd.read_pickle(os.path.join(V19, 'v17', 'cache', 'live17_panel.pkl')))
    P = P[['date', 'stock_id', 'top50', 'target_r', 'resid_r', 'y_resid'] + EX4 + [f for f in dict.fromkeys(feats)]].copy()
    P['top50'] = P.top50.astype(bool)
    return fill_answers(P.sort_values(['date', 'stock_id']).reset_index(drop=True))


def pct(score, dates):
    """當天的百分位排名"""
    return pd.Series(np.asarray(score, float)).groupby(np.asarray(dates)).rank(pct=True).to_numpy()


def top25(D, col='score'):
    """每天 50 檔中分數最高的 25 檔 = 1；同分依股票代號；沒有分數的排最後。D 只能有 Top50"""
    s = D[['date', 'stock_id']].assign(s=D[col].fillna(-np.inf).to_numpy()).sort_values(['date', 's', 'stock_id'], ascending=[True, False, True])
    return (s.groupby('date').cumcount() < 25).astype(int).reindex(D.index)


def rule_top25_ex(D):
    """M2～M5 的 D2：前 25 檔 = 1，除權息當天、前一天、後一天與後兩天 = 0"""
    return top25(D).where(~(D[EX4] == 1).any(axis=1), 0)


def save_scores(version, D):
    """D：date、stock_id、score（可以有 100 檔）"""
    D = D[['date', 'stock_id', 'score']].copy(); D['period'] = period_of(D.date); D = D[D.period != '']
    f = os.path.join(SCORES, version + '.parquet'); D.to_parquet(f + '.tmp', index=False); os.replace(f + '.tmp', f)


def merge_scores(version, D):
    """只換掉 D 裡有的期間，其他期間的分數保留"""
    old = load_scores(version); D = D[['date', 'stock_id', 'score']]
    if old is not None: D = pd.concat([old.loc[~old.period.isin(set(period_of(D.date))), ['date', 'stock_id', 'score']], D], ignore_index=True)
    save_scores(version, D)


def log_run(**k):
    """訓練紀錄（和 run_lgbm.py 同一個檔、同樣的欄位）"""
    cols = ['version', 'period', 'train_start', 'train_end', 'rows', 'features', 'seeds', 'trees', 'seconds', 'lightgbm']; f = os.path.join(OUT, 'train_log.csv')
    pd.DataFrame([{c: k.get(c, '') for c in cols}]).to_csv(f, mode='a', header=not os.path.exists(f), index=False)


def load_scores(version):
    f = os.path.join(SCORES, version + '.parquet')
    return fix(pd.read_parquet(f)) if os.path.exists(f) else None


def nw_t(x, lags=5):
    """Newey–West t 值"""
    x = np.asarray(x, float); x = x[~np.isnan(x)]; n = len(x)
    if n < 10: return np.nan
    e = x - x.mean(); s = e @ e / n
    for k in range(1, lags + 1): s += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return x.mean() / np.sqrt(s / n) if s > 0 else np.nan
