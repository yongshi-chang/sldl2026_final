# EBM（Explainable Boosting Machine）

## 環境

```
pip install interpret pandas scikit-learn matplotlib
```

測試環境：Python 3.13、pandas 3.0.2、interpret 0.7.8、scikit-learn 1.8.0（Windows）。
圖上的中文字型使用 Microsoft JhengHei（Windows 內建），其他系統需要自行更換字型。

## 執行（在 repo 根目錄）

```powershell
$env:PYTHONIOENCODING="utf-8"   # 讓終端機正常顯示中文
py ebm/ebm_adult.py              # 約 5–7 分鐘
py ebm/ebm_hotel.py              # 約 15 分鐘（兩個版本）
```

不想重新訓練的話，可以直接讀已經存好的模型：

```python
import pickle
ebm = pickle.load(open("ebm/outputs/adult/ebm_adult.pkl", "rb"))
```

## 檔案

| 路徑 | 內容 |
|---|---|
| `ebm_adult.py` | Adult：訓練、評估、畫圖 |
| `ebm_hotel.py` | Hotel：分成含疑似洩漏欄位（full）和排除疑似洩漏欄位（noleak）兩個版本 |
| `outputs/adult/` | 特徵重要性、形狀函數、兩筆單筆預測拆解的圖，以及訓練好的模型 |
| `outputs/hotel_full/`、`outputs/hotel_noleak/` | 特徵重要性、形狀函數的圖，以及訓練好的模型 |
| `tune_all.py` | 三個資料集的調參（5-fold 交叉驗證），見下方「調參」 |
| `tune_adult.py` | 早期只針對 Adult 的單參數實驗，用來挑出 `tune_all.py` 要試的設定 |
| `outputs/tuning_all/` | 調參結果：每個 fold 的 AUC、平均、最佳參數、測試集成績 |
| `outputs/tuning/` | `tune_adult.py` 的結果 |
| `train_tuned.py` | 用最佳參數重訓三個模型並存檔 |
| `outputs/tuned/` | 調參後的三個模型（`.pkl`）與測試集成績 |

## 結果（測試集，threshold = 0.5）

| 資料 | AUC | F1 | Accuracy |
|---|---|---|---|
| Adult | 0.931 | 0.715 | 0.876 |
| Hotel full | 0.906 | 0.691 | 0.839 |
| Hotel noleak | 0.830 | 0.586 | 0.807 |

以上是預設參數的成績。

## 調參

**結論：調參幾乎沒有幫助，EBM 的預設參數就夠好。** 上面 `outputs/adult` 等資料夾的模型和圖是預設參數；調參後的模型另外存在 `outputs/tuned/`，簡報用的是調參後的版本。

### 做法

- 規則和 XGBoost 組員一致：只用訓練集做 5-fold 交叉驗證、以平均 AUC 挑參數，測試集只在最後評估一次。
- EBM 訓練很慢，所以沒有做大範圍搜尋，只試 8 組設定（先用 `tune_adult.py` 一次改一個參數，挑出可能有影響的）：
  預設、`min_samples_leaf` = 20 / 50、`interactions="5x"`、`max_interaction_bins=32`、`max_leaves=3`、`learning_rate=0.03`、`min_samples_leaf=50` 加 `interactions="5x"`。
- 搜尋時 `outer_bags=4` 以節省時間；最佳設定再用預設的 `outer_bags=14` 在整個訓練集重訓。

### 結果（測試集）

| 資料 | 最佳設定 | 預設 AUC | 調參後 AUC | 預設 F1 | 調參後 F1 |
|---|---|---|---|---|---|
| Adult | `max_leaves=3` | 0.9312 | 0.9313 | 0.715 | 0.717 |
| Hotel full | `interactions="5x"` | 0.9055 | 0.9060 | 0.691 | 0.693 |
| Hotel noleak | `min_samples_leaf=50` + `interactions="5x"` | 0.8298 | 0.8303 | 0.586 | 0.588 |

- 測試集 AUC 只進步 0.0001–0.0005。
- 交叉驗證的進步（0.0004–0.0013）比 5 個 fold 之間的標準差（約 0.003）還小，分不出是真的變好還是運氣。
- 整個調參約 72 分鐘。最佳參數存在 `outputs/tuning_all/best_params.json`。
- `train_tuned.py` 用這組最佳參數重訓三個模型，存成 `outputs/tuned/ebm_*_tuned.pkl`，測試集成績與上表相同。

### 重跑

```powershell
$env:PYTHONIOENCODING="utf-8"
py ebm/tune_all.py      # 約 70 分鐘；中斷後重跑會從已完成的 fold 接著跑
py ebm/train_tuned.py   # 約 10 分鐘；用最佳參數重訓並存檔
```
