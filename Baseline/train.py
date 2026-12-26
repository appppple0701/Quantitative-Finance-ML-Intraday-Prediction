"""
train.py — Baseline 的 walk-forward 訓練與評估。

切分（事先固定）：
    初始訓練 2020-04-01 ~ 前一年底；驗證 fold = 2023 / 2024 / 2025 / 2026-01-01~2026-11-09
    Test = 2026-11-10 之後（--test 才會跑，只看一次）
    每個 fold 內部：訓練段最後 15% 的日期當內部驗證（選超參數 / early stopping），選完用整個訓練段重訓。

模型（--models，逗號分隔）：
    ridge   Ridge 回歸，預測 r；alpha 用內部驗證的比賽分數挑
    logit   Logistic，預測 r > 0，樣本權重 |r|（跟計分一致）；C 用內部驗證挑
    lgbm    LightGBM 回歸（Huber），參數沿用 V5；3 個 seed 平均
    gru     序列模型：每檔過去 --seq_len 天的特徵 → GRU → 預測 r（需要 torch）

特徵集合（--layers）：S1 / S2 / S3（見《特徵 版本2》）
決策：預測 > 0 就填 1（做多），否則 0。

產出（--out，預設 results/）：
    leaderboard.csv    每個 run 一列：AR、比全 0 多賺多少（ex0）、t 值、大盤 / 選股拆解、各 fold、跟 V5 成對比較
    folds.csv          每個 run × fold 的細節
    scores/<run>.csv.gz   樣本外預測（date, stock, r, pred），之後可以拿來合併
    report.md          一頁總結

範例：
    python train.py                                       # ridge, logit, lgbm × S1, S2, S3
    python train.py --models lgbm --layers S3 --lags s2_intra_ret,s2_gap,s2_f_net_vol --lag_k 4
    python train.py --models gru --layers S2
    python train.py --models lgbm --layers S3 --test      # 最後才跑，只看一次
"""
from __future__ import annotations

import argparse
import os
import time
import warnings

import numpy as np
import pandas as pd

from preprocess import LAYERS, Preprocessor, add_stateless

warnings.filterwarnings("ignore")

FOLDS = [("2023", "2023-01-01", "2023-12-31"),
         ("2024", "2024-01-01", "2024-12-31"),
         ("2025", "2025-01-01", "2025-12-31"),
         ("2026", "2026-01-01", "2026-11-09")]
TEST = ("test", "2026-11-10", "2099-12-31")
TRAIN_START = "2020-04-01"
INNER_FRAC = 0.15

LGB_PARAMS = dict(learning_rate=0.03, num_leaves=15, max_depth=5, min_child_samples=300,
                  reg_alpha=1.0, reg_lambda=10.0, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.8, n_estimators=2000, verbose=-1, n_jobs=-1)


def parse_args():
    ap = argparse.ArgumentParser(description="Baseline walk-forward 訓練")
    ap.add_argument("--features", default="cache/features_baseline.pkl")
    ap.add_argument("--models", default="ridge,logit,lgbm")
    ap.add_argument("--layers", default="S1,S2,S3")
    ap.add_argument("--target", default="r", choices=["r", "demean"],
                    help="r = 直接預測報酬（含大盤方向）；demean = 預測相對當天平均（純選股）")
    ap.add_argument("--seeds", type=int, default=3, help="lgbm / gru 的 seed 數")
    ap.add_argument("--lags", default="", help="要加 lag 的特徵（逗號分隔），用來檢查序列資訊")
    ap.add_argument("--lag_k", type=int, default=4, help="加 lag 1..k")
    ap.add_argument("--seq_len", type=int, default=20)
    ap.add_argument("--gap_days", type=int, default=0, help="訓練段與驗證段之間空幾個交易日")
    ap.add_argument("--ref", default="../V5/output_v6/exp1_cv_scores.csv", help="V5 樣本外分數（成對比較用）")
    ap.add_argument("--tag", default="", help="run 名稱後綴")
    ap.add_argument("--out", default="results")
    ap.add_argument("--test", action="store_true", help="跑 test（2026-11-10 之後），只在最後跑一次")
    return ap.parse_args()


# --------------------------------------------------------------------------------------
# 評估
# --------------------------------------------------------------------------------------
def daily_stats(s: pd.DataFrame, col="pred") -> pd.DataFrame:
    """s: date, r, pred → 每天的 AR、ex0、大盤 timing、選股 select（單位：報酬，非 bp）。"""
    p = (s[col] > 0).astype(float)
    t = pd.DataFrame({"date": s["date"], "ret": (2 * p - 1) * s["r"], "p": p, "r": s["r"]})
    g = t.groupby("date")
    d = pd.DataFrame({"AR": g["ret"].mean(), "q": g["p"].mean(), "m": g["r"].mean()})
    d["ex0"] = d["AR"] + d["m"]                     # 全填 0 的 AR = −m
    d["timing"] = (2 * d["q"] - 1) * d["m"]
    d["select"] = d["AR"] - d["timing"]
    return d


def tstat(x):
    x = pd.Series(x).dropna()
    return x.mean() / (x.std() + 1e-15) * np.sqrt(len(x)) if len(x) > 2 else np.nan


def fold_of(dates: pd.Series) -> pd.Series:
    out = pd.Series("", index=dates.index)
    for name, a, b in FOLDS + [TEST]:
        out[(dates >= a) & (dates <= b)] = name
    return out


def summarize(name: str, d: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    d = d.copy()
    d["fold"] = fold_of(pd.Series(d.index, index=d.index))
    bp = 1e4
    row = dict(run=name, days=len(d), AR_bp=d["AR"].mean() * bp, ex0_bp=d["ex0"].mean() * bp,
               ex0_t=tstat(d["ex0"]), timing_bp=d["timing"].mean() * bp, select_bp=d["select"].mean() * bp,
               select_t=tstat(d["select"]), long_share=d["q"].mean(), sharpe_daily=d["AR"].mean() / d["AR"].std())
    folds = []
    for f, g in d.groupby("fold"):
        folds.append(dict(run=name, fold=f, days=len(g), AR_bp=g["AR"].mean() * bp, ex0_bp=g["ex0"].mean() * bp,
                          ex0_t=tstat(g["ex0"]), timing_bp=g["timing"].mean() * bp,
                          select_bp=g["select"].mean() * bp))
        row[f"AR_{f}"] = g["AR"].mean() * bp
    return row, pd.DataFrame(folds)


def paired(d_a: pd.DataFrame, d_b: pd.DataFrame) -> dict:
    """a − b 的每日 AR 差：平均、t、各 fold 贏幾個（只用兩邊都有的日期）。"""
    j = pd.concat([d_a["AR"].rename("a"), d_b["AR"].rename("b")], axis=1).dropna()
    if len(j) < 20:
        return {}
    diff = j["a"] - j["b"]
    fold = fold_of(pd.Series(j.index, index=j.index))
    wins = sum(g.mean() > 0 for _, g in diff.groupby(fold))
    return dict(diff_bp=diff.mean() * 1e4, diff_t=tstat(diff), fold_wins=f"{wins}/{fold.nunique()}", days=len(j))


# --------------------------------------------------------------------------------------
# 模型
# --------------------------------------------------------------------------------------
def inner_split(dates: pd.Series):
    ud = np.sort(dates.unique())
    cut = ud[int(len(ud) * (1 - INNER_FRAC))]
    return (dates < cut).values, (dates >= cut).values


def _score_ar(pred, r, dates):
    s = pd.DataFrame({"date": dates.values, "r": r.values, "pred": pred})
    return daily_stats(s)["AR"].mean()


def make_target(tr: pd.DataFrame, target: str):
    r = tr["r"]
    if target == "demean":
        r = r - tr.groupby("date")["r"].transform("mean")
    lo, hi = r.quantile([0.01, 0.99])
    return r.clip(lo, hi)


def fit_ridge(tr, va, feats, target, seed=0):
    from sklearn.linear_model import Ridge
    pp = Preprocessor(feats, linear=True).fit(tr)
    Xtr, Xva = pp.transform(tr).values, pp.transform(va).values
    y = make_target(tr, target).values
    a, b = inner_split(tr["date"])
    best = max([10.0 ** k for k in range(-1, 5)],
               key=lambda al: _score_ar(Ridge(alpha=al).fit(Xtr[a], y[a]).predict(Xtr[b]), tr["r"][b], tr["date"][b]))
    m = Ridge(alpha=best).fit(Xtr, y)
    return m.predict(Xva), dict(alpha=best)


def fit_logit(tr, va, feats, target, seed=0):
    from sklearn.linear_model import LogisticRegression
    pp = Preprocessor(feats, linear=True).fit(tr)
    Xtr, Xva = pp.transform(tr).values, pp.transform(va).values
    r = make_target(tr, target)
    y, w = (r > 0).astype(int).values, (r.abs() / r.abs().mean()).values
    a, b = inner_split(tr["date"])

    def fit(C, idx):
        return LogisticRegression(C=C, max_iter=2000).fit(Xtr[idx], y[idx], sample_weight=w[idx])
    best = max([1e-3, 1e-2, 1e-1, 1.0],
               key=lambda C: _score_ar(fit(C, a).predict_proba(Xtr[b])[:, 1] - 0.5, tr["r"][b], tr["date"][b]))
    m = fit(best, np.ones(len(y), bool))
    return m.predict_proba(Xva)[:, 1] - 0.5, dict(C=best)


def fit_lgbm(tr, va, feats, target, seeds=3):
    import lightgbm as lgb
    pp = Preprocessor(feats).fit(tr)
    Xtr, Xva = pp.transform(tr), pp.transform(va)
    y = make_target(tr, target)
    a, b = inner_split(tr["date"])
    preds, iters = [], []
    for s in range(seeds):
        prm = dict(LGB_PARAMS, objective="huber", alpha=float(y.std()), random_state=s)
        m = lgb.LGBMRegressor(**prm).fit(Xtr[a], y[a], eval_set=[(Xtr[b], y[b])],
                                         callbacks=[lgb.early_stopping(100, verbose=False)])
        n = max(50, int((m.best_iteration_ or 200) / (1 - INNER_FRAC)))
        iters.append(n)
        full = lgb.LGBMRegressor(**dict(prm, n_estimators=n)).fit(Xtr, y)
        preds.append(full.predict(Xva))
    return np.mean(preds, axis=0), dict(n_iter=int(np.mean(iters)))


def fit_gru(tr, va, feats, target, seeds=1, all_df=None, seq_len=20):
    """每一列的序列 = 同一檔股票「到這一列為止」的最後 seq_len 列（特徵本身已位移，只含 T−1 以前的資訊）。"""
    import torch
    import torch.nn as nn
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    pp = Preprocessor(feats, linear=True).fit(tr)
    full = all_df.sort_values(["stock", "date"])
    X = pp.transform(full).astype(np.float32)
    Xv = X.values
    pos = pd.Series(np.arange(len(full)), index=full.index)
    stock_start = full.groupby("stock").cumcount().values            # 這一列是該股第幾列

    def windows(idx):
        rows = pos.loc[idx].values
        offs = np.arange(-seq_len + 1, 1)
        w = rows[:, None] + offs[None, :]
        valid = (stock_start[rows][:, None] + offs[None, :]) >= 0    # 不跨到別檔股票
        w = np.where(valid, w, rows[:, None])
        out = Xv[w]
        out[~valid] = 0.0
        return torch.from_numpy(out)

    y_all = make_target(tr, target)
    a, b = inner_split(tr["date"])
    tr_idx, in_idx = tr.index[a], tr.index[b]
    Xa, Xb, Xva = windows(tr_idx), windows(in_idx), windows(va.index)
    ya = torch.tensor(y_all.loc[tr_idx].values, dtype=torch.float32)
    yb = torch.tensor(y_all.loc[in_idx].values, dtype=torch.float32)
    delta = float(y_all.std())

    class Net(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.gru = nn.GRU(d, 32, batch_first=True)
            self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(32, 1))

        def forward(self, x):
            h, _ = self.gru(x)
            return self.head(h[:, -1]).squeeze(-1)

    preds, epochs = [], []
    for s in range(seeds):
        torch.manual_seed(s)
        net = Net(Xa.shape[-1])
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
        lossf = nn.HuberLoss(delta=delta)
        best, best_state, bad, ep_best = np.inf, None, 0, 0
        for ep in range(40):
            net.train()
            perm = torch.randperm(len(Xa))
            for i in range(0, len(perm), 512):
                j = perm[i:i + 512]
                opt.zero_grad()
                lossf(net(Xa[j]), ya[j]).backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                vl = lossf(net(Xb), yb).item()
            if vl < best - 1e-9:
                best, best_state, bad, ep_best = vl, {k: v.clone() for k, v in net.state_dict().items()}, 0, ep + 1
            else:
                bad += 1
                if bad >= 5:
                    break
        net.load_state_dict(best_state)       # 用內部驗證最好的那一版（不重訓）
        net.eval()
        with torch.no_grad():
            preds.append(net(Xva).numpy())
        epochs.append(ep_best)
    return np.mean(preds, axis=0), dict(epochs=int(np.mean(epochs)))


# --------------------------------------------------------------------------------------
def add_lags(df: pd.DataFrame, cols: list[str], k: int) -> tuple[pd.DataFrame, list[str]]:
    df = df.sort_values(["stock", "date"])
    new = []
    for c in cols:
        for j in range(1, k + 1):
            n = f"{c}_lag{j}"
            df[n] = df.groupby("stock")[c].shift(j)
            new.append(n)
    return df.sort_index(), new


def run_cv(df, feats, model, args, periods):
    out, info = [], []
    for name, a, b in periods:
        dates = np.sort(df["date"].unique())
        start_idx = np.searchsorted(dates, np.datetime64(a))
        train_end = dates[max(0, start_idx - 1 - args.gap_days)]
        tr = df[(df.date >= TRAIN_START) & (df.date <= train_end) & df.r.notna()]
        va = df[(df.date >= a) & (df.date <= b) & df.r.notna()]
        if not len(va):
            continue
        t0 = time.time()
        if model == "ridge":
            pred, extra = fit_ridge(tr, va, feats, args.target)
        elif model == "logit":
            pred, extra = fit_logit(tr, va, feats, args.target)
        elif model == "lgbm":
            pred, extra = fit_lgbm(tr, va, feats, args.target, args.seeds)
        elif model == "gru":
            pred, extra = fit_gru(tr, va, feats, args.target, max(1, args.seeds // 3), df, args.seq_len)
        else:
            raise ValueError(model)
        out.append(pd.DataFrame({"date": va["date"].values, "stock": va["stock"].values,
                                 "r": va["r"].values, "pred": pred}))
        info.append(f"{name}: {extra}, {time.time() - t0:.0f}s")
        print(f"    {name}  train {len(tr):,} / valid {len(va):,}  {extra}  ({time.time() - t0:.0f}s)")
    return pd.concat(out, ignore_index=True), "; ".join(info)


def baselines(raw: pd.DataFrame, periods) -> dict[str, pd.DataFrame]:
    m = pd.concat([raw[(raw.date >= a) & (raw.date <= b)] for _, a, b in periods])
    m = m[m.r.notna()]
    mk = m.groupby("date")["s2_intra_ret"].transform("mean")
    base = {"BASE_ALL1": np.ones(len(m)), "BASE_ALL0": -np.ones(len(m)),
            "BASE_PREV_INTRA": m["s2_intra_ret"].fillna(0).values,      # 昨天盤中漲 → 今天做多
            "BASE_PREV_MKT": mk.fillna(0).values}                          # 昨天大盤盤中漲 → 全做多
    return {k: daily_stats(pd.DataFrame({"date": m["date"].values, "r": m["r"].values, "pred": v}))
            for k, v in base.items()}


def load_ref(path: str) -> dict[str, pd.DataFrame]:
    if not os.path.exists(path):
        print(f"[ref] 找不到 {path}，略過跟 V5 的成對比較")
        return {}
    v = pd.read_csv(path, dtype={"stock": str}, parse_dates=["date"])
    out = {"V5_lam0.5": daily_stats(v.rename(columns={"MS50:V5RIDGE": "pred"})[["date", "r", "pred"]])}
    v["pred"] = 0.25 * v["MKT:V5RIDGE"] + v["SEL"]
    out["V5_lam0.25"] = daily_stats(v[["date", "r", "pred"]])
    print(f"[ref] V5 樣本外分數：{v.date.min().date()} ~ {v.date.max().date()}（只在重疊日期上比較）")
    return out


def main():
    args = parse_args()
    os.makedirs(os.path.join(args.out, "scores"), exist_ok=True)
    raw = pd.read_pickle(args.features)
    df = add_stateless(raw)
    lag_cols = [c for c in args.lags.split(",") if c]
    extra_feats = []
    if lag_cols:
        df, extra_feats = add_lags(df, lag_cols, args.lag_k)
        print(f"[lag] 加入 {len(extra_feats)} 個 lag 特徵")
    periods = [TEST] if args.test else FOLDS
    if args.test:
        print("⚠ TEST 模式：用 2026-11-09 以前全部資料訓練，預測 11/10 之後。這個結果只看一次，不要拿來調整。")

    runs: dict[str, pd.DataFrame] = {}
    meta = {}
    for layer in args.layers.split(","):
        feats = LAYERS[layer] + extra_feats
        for model in args.models.split(","):
            name = f"{model}_{layer}" + (f"_lag{args.lag_k}" if lag_cols else "") + \
                   (f"_{args.target}" if args.target != "r" else "") + (f"_{args.tag}" if args.tag else "") + \
                   ("_TEST" if args.test else "")
            print(f"[run] {name}（{len(feats)} 個特徵）")
            sc, info = run_cv(df, feats, model, args, periods)
            sc.to_csv(os.path.join(args.out, "scores", f"{name}.csv.gz"), index=False)
            runs[name] = daily_stats(sc)
            meta[name] = info

    base = baselines(raw, periods)
    if args.test:
        base = {k + "_TEST": v for k, v in base.items()}
    ref = {} if args.test else load_ref(args.ref)

    rows, folds = [], []
    for name, d in {**base, **runs}.items():
        row, f = summarize(name, d)
        for rn, rd in ref.items():
            pr = paired(d, rd)
            if pr:
                row[f"vs_{rn}_bp"] = pr["diff_bp"]
                row[f"vs_{rn}_t"] = pr["diff_t"]
                row[f"vs_{rn}_wins"] = pr["fold_wins"]
        row["info"] = meta.get(name, "")
        rows.append(row)
        folds.append(f)
    for rn, rd in ref.items():
        row, f = summarize(rn + "(重疊期)", rd)
        rows.append(row)
        folds.append(f)
    lb = pd.DataFrame(rows)

    # 累積到 leaderboard（同名 run 覆蓋）
    lb_path = os.path.join(args.out, "leaderboard.csv")
    if os.path.exists(lb_path):
        old = pd.read_csv(lb_path)
        lb = pd.concat([old[~old.run.isin(lb.run)], lb], ignore_index=True)
    lb = lb.sort_values("ex0_bp", ascending=False)
    lb.to_csv(lb_path, index=False, encoding="utf-8-sig")
    fd = pd.concat(folds, ignore_index=True)
    fd_path = os.path.join(args.out, "folds.csv")
    if os.path.exists(fd_path):
        old = pd.read_csv(fd_path)
        fd = pd.concat([old[~old.run.isin(fd.run)], fd], ignore_index=True)
    fd.to_csv(fd_path, index=False, encoding="utf-8-sig")
    write_report(lb, args.out)

    cols = ["run", "AR_bp", "ex0_bp", "ex0_t", "timing_bp", "select_bp"] + \
           [c for c in lb.columns if c.startswith("AR_") and c != "AR_bp"] + \
           [c for c in lb.columns if c.startswith("vs_V5_lam0.5")]
    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.float_format", "{:.2f}".format):
        print("\n" + lb[cols].to_string(index=False))
    print(f"\n[done] → {lb_path}, {os.path.join(args.out, 'report.md')}")


def write_report(lb: pd.DataFrame, out: str):
    L = ["# Baseline 訓練結果", "",
         "- 單位 bp（萬分之一）。AR = 比賽分數；ex0 = 比「全部填 0」多賺多少；timing = 大盤方向；select = 選股。",
         "- 判定（事先寫好，跟 V5 時一樣）：成對 t ≥ 2 且 4 個 fold 至少贏 3 個才算真的比較好；|t| < 2 都是雜訊。",
         "- BASE_* 是不用模型的對照組；V5_* 只在跟 V5 樣本外分數重疊的日期（到 2026-05）比較。", ""]
    cols = ["run", "AR_bp", "ex0_bp", "ex0_t", "timing_bp", "select_bp", "select_t"] + \
           [c for c in lb.columns if c.startswith("AR_") and c != "AR_bp"] + \
           [c for c in lb.columns if c.startswith("vs_")]
    t = lb[cols].copy()
    for c in t.columns:
        if t[c].dtype.kind == "f":
            t[c] = t[c].map(lambda x: "" if pd.isna(x) else f"{x:.2f}")
    L.append("| " + " | ".join(t.columns) + " |")
    L.append("|" + "---|" * len(t.columns))
    for _, r in t.iterrows():
        L.append("| " + " | ".join(str(v) for v in r.values) + " |")
    with open(os.path.join(out, "report.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
