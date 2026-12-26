"""
preprocess.py — 依《特徵 版本2》把 83 個原始特徵整理成 58 個可以進模型的特徵。

三種處理：
    cs_rank  個股層級：每天 50 檔各自排名，縮放到 −0.5～0.5（不用 fit，沒有洩漏風險）
    fold_z   日層級報酬 / 變化率：用「這個 fold 的訓練段」學 1%/99% 截尾點與平均、標準差
    roll_z   日層級水準值（會漂移）：跟自己過去 60 天比的 z-score（只用過去，不用 fit）
    none     旗標、日曆：不處理

用法（在 walk-forward 迴圈裡）：
    from preprocess import Preprocessor, LAYERS, add_stateless
    df = pd.read_pickle("cache/features_baseline.pkl")
    df = add_stateless(df)                       # cs_rank + roll_z，整份做一次就好
    for train_mask, valid_mask in folds:
        pp = Preprocessor(LAYERS["S3"]).fit(df[train_mask])
        X_tr = pp.transform(df[train_mask]); X_va = pp.transform(df[valid_mask])

    linear=True：缺值補 0（= 中位數 / 平均），加缺值旗標，星期幾改 one-hot（給 Ridge / Logistic 用）
    linear=False：保留 NaN（給 LightGBM 用）

自我檢查：python preprocess.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ROLL_WIN = 60
CLIP_Q = (0.01, 0.99)

# --------------------------------------------------------------------------------------
# 刪除清單（理由見《特徵 版本2》）
# --------------------------------------------------------------------------------------
DROP = {
    # 價格 / 指數水準值：非平穩、各檔尺度不同，只當原料
    "s1_open": "價格水準值", "s1_high": "價格水準值", "s1_low": "價格水準值", "s1_close": "價格水準值",
    "s1_sma": "價格水準值", "s1_macd": "價格水準值", "s1_atr": "價格水準值",
    "s1_bbu": "價格水準值", "s1_bbm": "價格水準值", "s1_bbl": "價格水準值",
    "s1_ixic": "指數水準值", "s1_gspc": "指數水準值", "s1_twii": "指數水準值", "s1_ks11": "指數水準值",
    # 量 / 筆數水準值：相對變化已由 vol_ratio20、trades_ratio20 表達，規模由 s1_amount 代表
    "s1_volume": "量的水準值", "s1_trades": "量的水準值",
    # 原始法人股數：各檔尺度不同（例外規則：保留 ÷ 成交量的版本）
    "s1_f_net": "尺度不可比，改用 s2_f_net_vol", "s1_trust_net": "尺度不可比，改用 s2_trust_net_vol",
    "s1_dself_net": "尺度不可比，改用 s2_dself_net_vol", "s1_dhedge_net": "尺度不可比（避險部位雜訊大）",
    # 高相關 |ρ| > 0.9（依事先定好的保留順序）
    "s2_std_20": "與 s2_atr_rel ρ=0.949", "s2_body": "與 s2_intra_ret ρ=0.947",
    "s2_sma_bias": "與 s1_rsi ρ=0.939", "s2_ixic_ret_1": "與 s2_gspc_ret_1 ρ=0.929",
    "s3_ivol20": "與 s2_atr_rel ρ=0.903",
}

# --------------------------------------------------------------------------------------
# 處理方式
# --------------------------------------------------------------------------------------
METHOD: dict[str, str] = {}
for f in ["s1_amount", "s1_fhold", "s1_rsi",
          "s2_close_pos", "s2_upper_shadow", "s2_lower_shadow", "s2_intra_ret", "s2_intra_ret_ma5", "s2_gap",
          "s2_ret_1", "s2_ret_5", "s2_ret_20", "s2_exret_1", "s2_exret_5", "s2_exret_20",
          "s2_pctb", "s2_dist_high20", "s2_mom_20_120",
          "s2_atr_rel", "s2_parkinson", "s2_bb_width", "s2_std_5", "s2_range_20",
          "s2_vol_ratio20", "s2_trades_ratio20", "s2_close_vwap", "s2_size_per_trade", "s2_amihud20",
          "s2_f_net_vol", "s2_trust_net_vol", "s2_dself_net_vol", "s2_f_streak", "s2_trust_streak",
          "s2_fhold_d1", "s2_fhold_d5", "s2_macd_rel",
          "s3_max20", "s3_high52w", "s3_tug20"]:
    METHOD[f] = "cs_rank"
for f in ["s2_twii_ret_1", "s2_twii_ret_5", "s2_twii_ret_20", "s2_gspc_ret_1", "s2_ks11_ret_1",
          "s2_vix_chg1", "s2_vix_rel20", "s2_txoi_chg1", "s2_txoi_chg5"]:
    METHOD[f] = "fold_z"
for f in ["s1_vix", "s1_tx_oi", "s2_twii_std20"]:
    METHOD[f] = "roll_z"
for f in ["s2_limit_flag", "s2_inst_agree", "s2_dow", "s2_month_last_bd", "s2_quarter_last_bd",
          "s3_hvol_dummy", "s3_hvol_top10"]:
    METHOD[f] = "none"

# --------------------------------------------------------------------------------------
# 特徵集合（巢狀）
# --------------------------------------------------------------------------------------
_S1 = ["s1_amount", "s1_fhold", "s1_rsi", "s1_vix", "s1_tx_oi",                       # Set1 剩下的
       "s2_close_pos", "s2_upper_shadow", "s2_lower_shadow", "s2_intra_ret", "s2_intra_ret_ma5",
       "s2_gap", "s2_limit_flag",                                                       # Set2-A K 線
       "s2_ret_1", "s2_ret_5", "s2_ret_20", "s2_exret_1", "s2_exret_5", "s2_exret_20",
       "s2_pctb", "s2_dist_high20", "s2_mom_20_120"]                                    # Set2-B 動能
_S2_ADD = ["s2_atr_rel", "s2_parkinson", "s2_bb_width", "s2_std_5", "s2_range_20",     # C 波動
           "s2_vol_ratio20", "s2_trades_ratio20", "s2_close_vwap", "s2_size_per_trade", "s2_amihud20",  # D
           "s2_f_net_vol", "s2_trust_net_vol", "s2_dself_net_vol", "s2_f_streak", "s2_trust_streak",
           "s2_fhold_d1", "s2_fhold_d5", "s2_inst_agree",                               # E 籌碼
           "s2_macd_rel",                                                               # F
           "s2_twii_ret_1", "s2_twii_ret_5", "s2_twii_ret_20", "s2_twii_std20", "s2_gspc_ret_1",
           "s2_ks11_ret_1", "s2_vix_chg1", "s2_vix_rel20", "s2_txoi_chg1", "s2_txoi_chg5",  # G 全域
           "s2_dow", "s2_month_last_bd", "s2_quarter_last_bd"]                          # H 日曆
_S3_ADD = ["s3_max20", "s3_high52w", "s3_hvol_dummy", "s3_hvol_top10", "s3_tug20"]
LAYERS = {"S1": _S1, "S2": _S1 + _S2_ADD, "S3": _S1 + _S2_ADD + _S3_ADD}
FINAL = LAYERS["S3"]
MISSING_FLAG = ["s2_exret_1"]          # 缺值 > 5%，線性模型要加缺值旗標


# --------------------------------------------------------------------------------------
def add_stateless(df: pd.DataFrame) -> pd.DataFrame:
    """不需要 fit 的處理：cs_rank（每天自己排）與 roll_z（只用過去 60 天）。整份資料做一次即可。"""
    out = df.copy()
    rank_cols = [f for f in FINAL if METHOD[f] == "cs_rank" and f in out]
    g = out.groupby("date")[rank_cols]
    out[rank_cols] = (g.rank() - 0.5) / g.transform("count") - 0.5      # 置中：平均 0，範圍 (−0.5, 0.5)
    for f in [f for f in FINAL if METHOD[f] == "roll_z" and f in out]:
        s = out.groupby("date")[f].first().sort_index()            # 日層級：一天一個值
        m = s.rolling(ROLL_WIN, min_periods=20).mean()
        sd = s.rolling(ROLL_WIN, min_periods=20).std()
        out[f] = out["date"].map((s - m) / sd.where(sd > 0))
    return out


class Preprocessor:
    """只處理 fold_z 這類要從訓練段學參數的特徵；其他特徵原樣通過（假設已做 add_stateless）。"""

    def __init__(self, features: list[str] | None = None, linear: bool = False):
        self.features = list(features or FINAL)
        self.linear = linear
        self.params: dict[str, tuple[float, float, float, float]] = {}

    def fit(self, train: pd.DataFrame) -> "Preprocessor":
        for f in [f for f in self.features if METHOD.get(f) == "fold_z"]:   # 不在表裡的（例如 lag 特徵）= 不處理
            s = train.groupby("date")[f].first().dropna()           # 每天一筆，避免 50 檔重複加權
            lo, hi = s.quantile(CLIP_Q)
            c = s.clip(lo, hi)
            self.params[f] = (lo, hi, c.mean(), c.std() if c.std() > 0 else 1.0)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[self.features].copy()
        for f, (lo, hi, mu, sd) in self.params.items():
            X[f] = (X[f].clip(lo, hi) - mu) / sd
        if self.linear:
            for f in MISSING_FLAG:
                if f in X:
                    X[f + "_isna"] = X[f].isna().astype(float)
            X = X.fillna(0.0)
            if "s2_dow" in X:
                dow = X.pop("s2_dow").astype(int)
                for k in range(1, 5):                              # 週一為基準
                    X[f"s2_dow_{k}"] = (dow == k).astype(float)
        return X

    def fit_transform(self, train: pd.DataFrame) -> pd.DataFrame:
        return self.fit(train).transform(train)


# --------------------------------------------------------------------------------------
def _selfcheck(path="cache/features_baseline.pkl"):
    from features import FEATURES
    assert set(DROP) | set(METHOD) == set(FEATURES), set(FEATURES) ^ (set(DROP) | set(METHOD))
    assert not set(DROP) & set(METHOD)
    assert len(FINAL) == len(set(FINAL)) == len(METHOD)
    print(f"[check] 原始 {len(FEATURES)} 個 → 刪 {len(DROP)} 個 → 保留 {len(FINAL)} 個；"
          f"S1 {len(LAYERS['S1'])}、S2 {len(LAYERS['S2'])}、S3 {len(LAYERS['S3'])}")
    print("[check] 處理方式：", pd.Series(METHOD).value_counts().to_dict())

    df = add_stateless(pd.read_pickle(path))
    tr = df[(df.date >= "2020-01-01") & (df.date <= "2022-12-31")]
    va = df[(df.date >= "2023-01-01") & (df.date <= "2023-12-31")]
    for lin in (False, True):
        pp = Preprocessor(FINAL, linear=lin).fit(tr)
        Xt, Xv = pp.transform(tr), pp.transform(va)
        print(f"\n[check] linear={lin}：train {Xt.shape}, valid {Xv.shape}, valid 缺值率 {Xv.isna().mean().mean():.2%}")
    pp = Preprocessor(FINAL).fit(tr)
    Xt, Xv = pp.transform(tr), pp.transform(va)
    summ = pd.DataFrame({"method": pd.Series(METHOD), "train_mean": Xt.mean(), "train_std": Xt.std(),
                         "valid_mean": Xv.mean(), "valid_std": Xv.std()}).loc[FINAL]
    with pd.option_context("display.max_rows", 100, "display.width", 140, "display.float_format", "{:.3f}".format):
        print(summ)


if __name__ == "__main__":
    _selfcheck()
