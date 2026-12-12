# KernelSHAP（Adult）

用 **KernelSHAP** 解釋 `../outputs/` 裡同樣的 XGBoost 模型（adult 的 default / tuned 版），作為 TreeSHAP（`../shap.ipynb`）的補充。

## 執行

1. 打開 `kernel_shap.ipynb` → Run All。約 30 分鐘（CPU：default 7 分鐘、tuned 21 分鐘）。

第一格可以調整：`N_EXPLAIN`（解釋幾人，預設 1000；`None` = 整份測試集）、`DEVICE`（有 GPU 時改成 `"cuda"`）。

## 輸出 `outputs/{default,tuned}/`

| 檔案 | 內容 |
|---|---|
| `01_kernel_importance.png` | 特徵重要性長條圖 |
| `02_kernel_beeswarm.png` | Beeswarm 圖 |
| `04_kernel_waterfall_{1~4}_{案例}.png` | Waterfall 圖，和 `shap.ipynb` 是同樣 4 個人（highest / lowest / uncertain / wrong） |
| `kernel_shap_values.csv` | 1,004 人的 SHAP 值與基準值 |

解釋的對象：測試集隨機抽 1,000 人 + 4 個 waterfall 案例。背景資料：訓練集隨機 100 人。

## 圖

**特徵重要性**

<table>
  <tr>
    <th>default</th>
    <th>tuned</th>
  </tr>
  <tr>
    <td valign="top"><img src="outputs/default/01_kernel_importance.png" width="400"></td>
    <td valign="top"><img src="outputs/tuned/01_kernel_importance.png" width="400"></td>
  </tr>
</table>

**Beeswarm**

<table>
  <tr>
    <th>default</th>
    <th>tuned</th>
  </tr>
  <tr>
    <td valign="top"><img src="outputs/default/02_kernel_beeswarm.png" width="400"></td>
    <td valign="top"><img src="outputs/tuned/02_kernel_beeswarm.png" width="400"></td>
  </tr>
</table>

**Waterfall：預測機率最高的人**

<table>
  <tr>
    <th>default</th>
    <th>tuned</th>
  </tr>
  <tr>
    <td valign="top"><img src="outputs/default/04_kernel_waterfall_1_highest.png" width="400"></td>
    <td valign="top"><img src="outputs/tuned/04_kernel_waterfall_1_highest.png" width="400"></td>
  </tr>
</table>

## 和 TreeSHAP 的差別

- **方法**：KernelSHAP 把「未知」的特徵換成背景資料的值，再用加權迴歸估計每個特徵的貢獻，任何模型都能用，但較慢、是近似值。TreeSHAP 則利用樹的結構算出精確值。
- **重要性排名**：第 1、2 名相同（`marital_status`、`age`），但有幾組名次對調，例如 tuned 版的 `relationship` ↔ `capital_gain`（第 3、4 名）、`capital_loss` ↔ `sex`（第 8、9 名）。
- **基準值不同**（tuned）：KernelSHAP 為 −2.22（p = 0.10），TreeSHAP 為 −1.16（p = 0.24）。所以 waterfall 圖的起點不同，但終點 f(x) 一樣（同一個模型的預測）。
