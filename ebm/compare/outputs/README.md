# EBM 在兩個資料集上的結果摘要

> 產生方式：`ebm/compare/ebm_two_datasets.ipynb`。所有模型都用**預設參數、未調參**，使用 README 既定的 train/test 切分。
> 這份摘要是給組員參考，用來決定 **demo** 和**教學**各自要用哪個資料集。
>
> **和其他分支的關係**
> - **`ebm` 分支**（`ebm/ebm_adult.py`、`ebm/ebm_hotel.py`）：EBM 的 AUC 和這裡完全相同（0.931／0.906／0.830），結果可重現。那邊有存好的模型；這裡另外加上 Logistic Regression、GAM、XGBoost 的比較、交互作用熱圖、洩漏證據、局部解釋，以及和 SHAP 的排名對照。
> - **`shap` 分支**：XGBoost **調參後**的 AUC 是 0.930／0.914／0.843。Adult 上仍和 EBM（0.931）打平；Hotel 兩個版本則比 EBM 高 0.009／0.013。

## 一句話結論

- **準確度**：EBM 在兩個資料集上都和 XGBoost 幾乎打平（AUC 差距 ≤ 0.006），而且都明顯比 Logistic Regression 好。
- **Adult**：形狀函數直觀、交互作用幾乎沒有幫助，**適合教學**。
- **Hotel**：EBM 的圖可以直接揪出資料洩漏，交互作用也有實質幫助，**故事性強、適合 demo**。
- **實務限制**：EBM 每次訓練要 3–6 分鐘（XGBoost 不到 1 秒），demo 時**不能現場訓練**，要先存好模型。

![AUC ladder](auc_ladder.png)

## 1. 準確度（test set）

| 資料集 | Logistic Reg. | EBM（GAM，只有主效果） | EBM（GA²M，含交互作用） | XGBoost | XGB − EBM | GA²M − GAM |
|---|---|---|---|---|---|---|
| Adult | 0.905 | 0.930 | **0.931** | 0.928 | −0.003 | +0.002 |
| Hotel（全部特徵） | 0.855 | 0.879 | 0.906 | **0.910** | +0.004 | **+0.026** |
| Hotel（排除疑似洩漏） | 0.788 | 0.812 | 0.830 | **0.836** | +0.006 | +0.018 |

（數字是 AUC；PR-AUC、F1、Accuracy、訓練秒數見 `metrics_all.csv`）

- **Adult**：EBM 甚至比 XGBoost 略高。只有主效果的 GAM 就已經 0.930，交互作用幾乎沒加分。
- **Hotel**：交互作用讓 AUC 多了 0.02–0.03，是「為什麼要 GA²M 而不只是 GAM」的好例子。
- **排除 4 個疑似洩漏欄位**後，所有模型的 AUC 都掉 0.07–0.08，掉幅幾乎一樣。

## 2. Adult Income

**最重要的特徵**：marital_status、age、capital_gain、education_num、occupation。

![Adult shape functions](adult_shapes.png)

可以講的點：

1. **形狀函數符合常識**：年齡上升到 50 歲左右持平；教育程度單調上升；工時超過 40 小時後轉為正向。
2. **EBM 會過度擬合稀疏的區段**：`capital_gain`、`capital_loss` 的曲線鋸齒狀很嚴重。原因是只有 8% 的人有資本利得（121 種不同數值），每個稀疏區段都被各自擬合。這是講 EBM 限制時的好例子。可以搭配 interpret 的 `monotonize` 或調整平滑相關參數來討論。
3. **敏感屬性可以直接審查**：`sex` 的分數是 Female −0.5、Male +0.25（log-odds）。黑箱模型無法這樣直接讀出來，可以帶到公平性的討論。
4. **交互作用很弱**（見 `adult_interactions.png`），所以主效果已經足夠解釋這份資料。
5. **和 XGBoost＋SHAP 的排名一致**：前 3 名完全相同（marital_status、age、capital_gain）。

![Adult local](adult_local.png)

## 3. Hotel Booking

### 3.1 用 EBM 抓資料洩漏（建議 demo 的核心）

用全部特徵訓練時，**最重要的特徵是 `required_car_parking_spaces`**，比第二名高將近一倍。

![Hotel leakage shapes](hotel_leakage_shapes.png)

- **停車位**：只要 > 0，分數直接掉到大約 −10 log-odds，等於「保證不會取消」。對照原始資料，有停車需求的 5,812 筆訂房**取消數是 0**，很可能是到店時才登記。
- **country = PRT**：+1.3 log-odds。資料中 PRT 的取消率是 35.6%，其他國家是 23.8%。
- 這段可以示範：**玻璃箱模型讓洩漏一眼可見**，接著排除這些欄位重新訓練，AUC 從 0.906 掉到 0.830。

![Hotel importance (all features)](hotel_importance_all.png)

### 3.2 排除洩漏後的模型

**最重要的特徵**：agent、total_of_special_requests、lead_time、customer_type、previous_bookings_not_canceled。

![Hotel shape functions (clean)](hotel_shapes_clean.png)

可以講的點：

1. **特殊需求越多越不會取消**、**提前越久訂越容易取消**：方向符合直覺，可以直接看出幅度。
2. **`previous_cancellations` = 1 大約加 +4 log-odds**：原始資料中取消率是 74.7%（無取消紀錄者是 26.8%）。
3. **`deposit_type` = Non Refund 讓取消機率大增**：不退款反而更常取消，乍看違反直覺。不過原始資料中 807 筆不退款訂房的取消率確實是 95%。這是這份資料著名的怪現象，可以用來說明「模型忠實學到資料的特性，不代表因果」。
4. **和 XGBoost＋SHAP 的排名一致**：排除洩漏後，前 4 名完全相同。

![Hotel local (clean)](hotel_local_clean.png)

## 4. 兩個資料集比較（給選擇用）

| | Adult | Hotel |
|---|---|---|
| 規模 | 39k × 12 特徵 | 70k × 26 特徵（排除洩漏後 22） |
| EBM vs XGBoost | EBM 略勝 | 差距 0.004–0.006 |
| 交互作用的價值 | 幾乎沒有 | 明顯（+0.02–0.03 AUC） |
| 形狀函數好不好讀 | 很直觀，人人都懂 | 需要先解釋飯店業術語 |
| 主要故事 | 直觀的效果、敏感屬性、稀疏區段的鋸齒 | 用 EBM 抓洩漏、不退款悖論 |
| 是否為經典範例 | 是（講義和 InterpretML 範例都用它） | 較少人用，新鮮感較高 |
| 訓練時間（EBM GA²M） | 約 5 分鐘 | 約 4–6 分鐘 |

**初步建議（待組內討論）**：**Hotel 用來 demo，Adult 用來教學**。

- Hotel 的洩漏故事能在 3 分鐘內清楚呈現「為什麼需要可解釋的模型」。
- Adult 的形狀函數最容易拿來講解 EBM 的原理。

不過要跟 SHAP 組協調，看兩邊要用同一份資料當 demo 方便對照，還是各用一份。

## 5. 注意事項

- 所有模型都是預設參數、沒有調參，分數是「開箱即用」的比較。
- F1、Accuracy 用 0.5 當門檻。
- Hotel 是隨機切分，分數可能偏樂觀（README 5.5）。
- 「EBM imp」和「mean|SHAP|」單位都是 log-odds，但計算方式不同，主要看排名（`rank_ebm_vs_shap.csv`）。

## 6. 執行環境

`.pkl` 需要 pandas 3.x。這次使用的環境：

- Python 3.12
- pandas 3.1.2
- scikit-learn 1.10.0
- interpret 0.7.8
- xgboost 3.4.1

在 Apple M2 上，整份 notebook 跑完大約 25 分鐘。

```bash
conda create -n sldl2026 python=3.12
conda activate sldl2026
pip install "pandas>=3" scikit-learn interpret xgboost matplotlib jupyterlab
jupyter lab ebm/compare/ebm_two_datasets.ipynb
```

notebook 會自動往上找 repo 根目錄，所以在根目錄或 `ebm/compare/` 開啟都可以；輸出會寫到 `ebm/compare/outputs/`。

## 檔案

| 檔案 | 內容 |
|---|---|
| `auc_ladder.png` | 四種模型在三個設定下的 AUC |
| `adult_*.png` | Adult：重要性、形狀函數、交互作用、局部解釋、敏感屬性 |
| `hotel_importance_all.png`、`hotel_leakage_shapes.png` | Hotel 全部特徵版本、洩漏欄位 |
| `hotel_*_clean.png` | Hotel 排除洩漏後的版本 |
| `metrics_all.csv` | 所有模型的 AUC、PR-AUC、F1、Accuracy、訓練時間 |
| `summary.csv` | 兩個資料集的總表 |
| `rank_ebm_vs_shap.csv` | EBM 重要性 vs XGBoost mean\|SHAP\| 排名對照 |
| `index.html` | 這份摘要的網頁版（用瀏覽器直接開） |
