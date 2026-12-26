# A Quantitative Machine Learning Study of Intraday Direction in Taiwan Stocks

Machine Learning, Fall 2026 — Final Project（Financial Prediction）
青黏球王隊：陳聖翰、蔡子喬、林仕洋、呂宥侖

每個交易日 09:00 前，預測 50 檔台灣股票當天的收盤價是否高於開盤價。這個 repo 放的是期末報告的程式與參數。

## 方法

| 方法 | 模型 | 特徵集合 |
|---|---|---|
| B1 | Logistic | base58 |
| B2 | LightGBM | base58 |
| B3 | GRU | base58 |
| M1 | Ridge（大盤）＋LightGBM（選股） | v5_169 |
| M2 | LightGBM | v5re_169 |
| M3 | LightGBM（63 葉） | sel_59 |
| M4 | LightGBM＋GRU | sel_59 |
| **M5（最佳方法）** | LightGBM × 2＋GRU × 2＋Kernel ridge | sel_59、sel_69 |

評估結果與討論見期末報告。

![M5 的架構](docs/figures/fig1_M5.png)

## 檔案

| 位置 | 內容 |
|---|---|
| `common.py` | 期間切分、特徵集合、決策規則 |
| `run_baseline.py` | B1～B3 |
| `run_m1_phase2.py` | M1 的 Phase 2，並重算 Phase 1 核對；開發期由 `V5/v6_exp1_market.py` 產生 |
| `run_lgbm.py` | M2、M3 |
| `run_ensemble.py` | M4、M5 的 Phase 1、Phase 2 |
| `import_scores.py` | 匯入先前以相同切分訓練的分數（M1、M4、M5 的開發期） |
| `make_live_features.py` | 補上 12/23、12/24 的 10 個新特徵 |
| `evaluate.py` | 計算所有指標與檢定 |
| `extra_check.py` | 除權息前後的平均報酬；重新訓練 M5 的 Fold 4 核對 |
| `Baseline/` | B1～B3 的特徵、前處理與模型 |
| `V5/` | M1 的特徵、爬蟲與模型 |
| `kernel_ridge/` | Kernel ridge 的特徵尺度與 λ 的選擇程式 |
| `docs/` | [實驗設定](docs/實驗設定.md)、[特徵的說明與集合](docs/特徵.md) |

M2～M5 的特徵計算程式與比賽期間每天使用的程式，在 [baszo317/ML-competition](https://github.com/baszo317/ML-competition) 的 `V19` 分支。

## 沒有放上來的資料

競賽資料受保密協定限制，因此不包含原始資料、特徵表、任何由資料算出的結果，以及訓練好的模型檔。沒有競賽資料時，可以查看程式與參數，但無法直接執行。

## 重現步驟

1. 安裝套件：`pip install -r requirements.txt`
2. 把競賽資料放到 `V5/data/`，或用環境變數 `FP_BASE` 指定資料根目錄（底下要有 `V5`、`V19`、`Baseline`）。
3. 以 `V5/` 的程式產生 M1 的特徵，並以 ML-competition 的程式產生 M2～M5 的特徵表，放在 `V19/`。
4. 依序執行：

```
python run_baseline.py
python run_lgbm.py
python import_scores.py
python run_m1_phase2.py
python make_live_features.py
python run_ensemble.py
python evaluate.py            # 只看開發期
python evaluate.py --final    # 加上 Phase 1、Phase 2
python extra_check.py --refit # 補充檢查
```

中斷後再執行會接著跑。硬體為一般 CPU 與 NVIDIA GTX 1650（4 GB）。

GRU 與 Kernel ridge 在不同硬體或版本上會有小幅差異。
