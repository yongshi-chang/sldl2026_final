# SHAP（XGBoost）

用 **XGBoost 當作黑箱模型**，再用 **SHAP** 解釋它的預測。三份資料（`adult`、`hotel_full`、`hotel_noleak`）各訓練兩個版本的模型：**default**（XGBoost 預設參數）與 **tuned**（調參後）。報告主要使用 **tuned** 版。

## 環境

```
pip install xgboost shap pandas scikit-learn scipy matplotlib
```

測試環境：Python 3.13.2、xgboost 3.4.1、shap 0.54.1、pandas 3.0.5、scikit-learn 1.9.1（Windows）。

## 執行（在 `shap/` 資料夾）

| 檔案 | 做什麼 | 時間 |
|---|---|---|
| `train_xgb.ipynb` | 訓練 6 個模型並存檔（含調參） | 約 16 分鐘，**不需要重跑** |
| `shap.ipynb` | 讀存好的模型 → 計算 SHAP → 畫所有圖、輸出所有表 | 約 2 分鐘 |

只想看圖或拿數字的話，直接看 `outputs/` 就好。要重新畫圖，只需要跑 `shap.ipynb`，它會讀 `outputs/` 裡存好的模型，所有人跑出來的結果都一樣。

只想讀模型自己用：

```python
import xgboost as xgb
model = xgb.XGBClassifier()
model.load_model("outputs/tuned/adult/xgb_model.json")
```

## 結果（測試集，threshold = 0.5）

| 資料 | 版本 | AUC | F1 | Accuracy |
|---|---|---|---|---|
| Adult | default | 0.928 | 0.718 | 0.876 |
| Adult | **tuned** | **0.930** | 0.714 | 0.875 |
| Hotel full | default | 0.910 | 0.702 | 0.844 |
| Hotel full | **tuned** | **0.914** | 0.709 | 0.848 |
| Hotel noleak | default | 0.836 | 0.601 | 0.810 |
| Hotel noleak | **tuned** | **0.843** | 0.609 | 0.815 |

更多數字（基準值、前 5 名重要特徵、洩漏欄位佔比、最強交互作用）都在 [`outputs/summary.csv`](outputs/summary.csv)。

---

## 資料夾結構

```
shap/
├── common.py                 ← 兩份 notebook 共用的設定與函式（資料路徑、讀資料、評估）
├── train_xgb.ipynb           ← 訓練模型
├── shap.ipynb                ← SHAP 計算與畫圖
└── outputs/
    ├── summary.csv           ← ⭐ 摘要表：每個版本 × 資料集一列
    ├── metrics.csv           ← 模型表現（AUC、F1、Accuracy）
    ├── run_info.json         ← 訓練時的執行環境
    ├── waterfall_cases_{資料}.csv   ← waterfall 圖挑出的 4 個人
    ├── default/
    │   ├── 03_hotel_leakage_shift.png    ← Hotel 拿掉洩漏欄位前後的重要性比較
    │   ├── hotel_leakage_comparison.csv
    │   ├── adult/
    │   ├── hotel_full/
    │   └── hotel_noleak/
    └── tuned/                ← 結構同 default，每個資料夾多一個 best_params.json
```

每個資料集資料夾（例如 `outputs/tuned/adult/`）裡面：

| 檔案 | 內容 |
|---|---|
| `01_importance.png` | 特徵重要性長條圖 |
| `02_beeswarm.png` | Beeswarm 圖 |
| `03_dependence_{序號}_{特徵}.png` | Dependence plot（adult、hotel_noleak 各 8 張；hotel_full 4 張） |
| `04_waterfall_{序號}_{案例}.png` | Waterfall 圖，4 個案例：`highest`、`lowest`、`uncertain`、`wrong` |
| `shap_importance.csv` | 特徵重要性排名 |
| `shap_interactions.csv` | 所有特徵對的交互作用強度，由強到弱 |
| `xgb_model.json` | 訓練好的模型 |
| `best_params.json` | 調參選出的參數與 CV AUC（只有 tuned 版有） |

## 程式中的主要變數

`key` 是資料集（`"adult"`、`"hotel_full"`、`"hotel_noleak"`），`ver` 是版本（`"default"`、`"tuned"`）。

**兩份 notebook 共用**

| 變數 | 怎麼取值 | 內容 |
|---|---|---|
| `data` | `data[key]["X_train"]` | 一份資料集的四個部分：`"X_train"`、`"y_train"`、`"X_test"`、`"y_test"`（pandas DataFrame / Series） |
| `models` | `models[ver][key]` | 訓練好的 XGBoost 模型（`XGBClassifier`） |

**`train_xgb.ipynb`**

| 變數 | 怎麼取值 | 內容 |
|---|---|---|
| `metrics` | `metrics[ver][key]["testing_auc"]` | 4 個指標：`training_auc`、`testing_auc`、`testing_f1`、`testing_accuracy` |
| `search_results` | `search_results[key]` | 調參的完整結果（`RandomizedSearchCV`），例如 `.best_params_`、`.cv_results_` |

**`shap.ipynb`**

| 變數 | 怎麼取值 | 內容 |
|---|---|---|
| `shap_res` | `shap_res[ver][key]["values"]` | SHAP 值矩陣（DataFrame，測試集筆數 × 特徵數） |
|  | `shap_res[ver][key]["base_value"]` | 基準值（一個數字，log-odds） |
| `importance` | `importance[ver][key]` | 重要性排名表：`rank`、`feature`、`mean_abs_shap`、`share`、`is_suspected_leakage` |

---

## 輸出說明

> 所有 SHAP 值的單位都是 **log-odds**：正的把預測往「>50K / 會取消」推，負的往反方向拉。
> 下面的範例圖都是 **tuned** 版。

### 01 特徵重要性長條圖 `01_importance.png`

- **怎麼產生**：每個特徵的 SHAP 值取絕對值、在測試集上平均（mean |SHAP|），由大到小排列。
- **對應程式**：`shap.ipynb` §3.2–3.3
- **用途**：看**哪些特徵最重要**（不分正負方向）。Hotel full 的 4 個疑似洩漏欄位標成橘色。

<table>
  <tr>
    <th>Adult</th>
    <th>Hotel full</th>
  </tr>
  <tr>
    <td valign="top"><img src="outputs/tuned/adult/01_importance.png" width="400"></td>
    <td valign="top"><img src="outputs/tuned/hotel_full/01_importance.png" width="400"></td>
  </tr>
</table>

### 02 Beeswarm 圖 `02_beeswarm.png`

- **怎麼產生**：每個點是測試集中的一個人；橫軸是他在該特徵上的 SHAP 值，顏色是他的特徵值（深藍 = 高、淺藍 = 低、灰 = 類別特徵）。
- **對應程式**：`shap.ipynb` §3.4
- **用途**：看特徵**影響的方向**，以及對不同人的影響差多少。例如 `age` 這一列深藍點在右邊，代表年紀越大越傾向預測高收入。

<table>
  <tr>
    <th>Adult</th>
    <th>Hotel full</th>
  </tr>
  <tr>
    <td valign="top"><img src="outputs/tuned/adult/02_beeswarm.png" width="400"></td>
    <td valign="top"><img src="outputs/tuned/hotel_full/02_beeswarm.png" width="400"></td>
  </tr>
</table>

### 03 Dependence plot `03_dependence_{序號}_{特徵}.png`

- **怎麼產生**：橫軸是特徵值，縱軸是該特徵的 SHAP 值，每個點是一個人；顏色是和它交互作用最強的另一個特徵。下方小圖是每個值的人數。
- **對應程式**：`shap.ipynb` §4.1–4.3
- **用途**：看**特徵值不同時，影響怎麼變化**（角色同 EBM 的形狀函數）。同一個值的點上下散開，代表有交互作用。

範例：各資料集最重要的特徵（Adult 的 `marital_status`、Hotel full 的 `country`）

<table>
  <tr>
    <th>Adult — marital_status</th>
    <th>Hotel full — country</th>
  </tr>
  <tr>
    <td valign="top"><img src="outputs/tuned/adult/03_dependence_01_marital_status.png" width="400"></td>
    <td valign="top"><img src="outputs/tuned/hotel_full/03_dependence_01_country.png" width="400"></td>
  </tr>
</table>

### 04 Waterfall 圖 `04_waterfall_{序號}_{案例}.png`

- **怎麼產生**：從基準值 E[f(X)] 出發，把一個人的每個特徵 SHAP 值依序加上去，得到他的預測 f(x)。紅 = 往正類推、藍 = 往負類拉。
- **對應程式**：`shap.ipynb` §5（挑出的人列在 `waterfall_cases_{資料}.csv`）
- **用途**：解釋**單一個人**為什麼得到這個預測。每個資料集挑 4 個人：

| 序號 | 案例 | 意思 |
|---|---|---|
| 1 | `highest` | 預測機率最高 |
| 2 | `lowest` | 預測機率最低 |
| 3 | `uncertain` | 預測機率最接近 0.5 |
| 4 | `wrong` | 預測錯誤、而且錯得最有把握 |

範例：各資料集預測機率最高的人

<table>
  <tr>
    <th>Adult — highest</th>
    <th>Hotel full — highest</th>
  </tr>
  <tr>
    <td valign="top"><img src="outputs/tuned/adult/04_waterfall_1_highest.png" width="400"></td>
    <td valign="top"><img src="outputs/tuned/hotel_full/04_waterfall_1_highest.png" width="400"></td>
  </tr>
</table>

### Hotel 重要性轉移圖 `hotel_leakage_shift.png`

- **怎麼產生**：同一個特徵在 hotel_full（灰）和 hotel_noleak（藍）的 mean |SHAP| 並排比較。
- **對應程式**：`shap.ipynb` §3.5–3.6（數字在 `hotel_leakage_comparison.csv`）
- **用途**：看拿掉疑似洩漏欄位之後，其他特徵的重要性有沒有接手。

<img src="outputs/tuned/03_hotel_leakage_shift.png" width="400">

### 表格與其他檔案

| 檔案 | 內容 | 對應程式 |
|---|---|---|
| `summary.csv` | ⭐ 每個版本 × 資料集一列：AUC、F1、基準值、前 5 名特徵與佔比、洩漏欄位合計佔比、最強交互作用 | `shap.ipynb` 最後一格 |
| `metrics.csv` | 模型表現（含訓練 AUC） | `train_xgb.ipynb` §1c |
| `{版本}/{資料}/shap_importance.csv` | 特徵重要性排名；`share` = 佔總重要性的比例 | `shap.ipynb` §3.2 |
| `{版本}/{資料}/shap_interactions.csv` | 所有特徵對的交互作用強度 | `shap.ipynb` §4.1 |
| `{版本}/hotel_leakage_comparison.csv` | Hotel full vs. noleak 每個特徵的排名與重要性 | `shap.ipynb` §3.5 |
| `waterfall_cases_{資料}.csv` | Waterfall 的 4 個人：實際答案、兩版預測機率、所有特徵值 | `shap.ipynb` §5 |
| `tuned/{資料}/best_params.json` | 調參選出的參數與 CV AUC | `train_xgb.ipynb` §1b |
| `run_info.json` | 訓練時的 Python、套件版本、作業系統 | `train_xgb.ipynb` 存檔那格 |
