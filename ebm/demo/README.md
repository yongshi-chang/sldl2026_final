# EBM Demo（Hotel）

課堂報告 EBM demo 用的 notebook：從讀資料、訓練四個調參後的模型，一路到 EBM 的全域與局部解釋。

## 怎麼跑

在 `ebm/demo/` 開啟 `ebm_demo_hotel.ipynb`，kernel 選 **Python (sldl2026)**，然後 Run All。

需要的套件：pandas 3.x、scikit-learn ≥ 1.10、interpret 0.7.8、xgboost 3.4.1。資料的 `.pkl` 要用 pandas 3.x 才讀得進來。

| 設定 | 效果 | 時間 |
|---|---|---|
| `USE_CACHE = True`（預設） | EBM 讀 `models/` 裡存好的模型，其他三個模型當場訓練 | 約 1 分鐘 |
| `USE_CACHE = False` | 四個模型全部當場訓練 | 約 13 分鐘（兩個 EBM 各 4–8 分鐘） |

存檔會連同參數一起存。`tuned_params.json` 裡的參數改了，notebook 會自動重新訓練 EBM。

## Notebook 流程

| 節 | 內容 | 重點 |
|---|---|---|
| 1 | 讀資料 | 69,780／17,446 筆，取消率 27.5%，4 個疑似洩漏欄位 |
| 2 | 四個模型與參數 | Logistic Regression、Decision Tree、XGBoost、EBM |
| 3 | 全部特徵訓練 | EBM 0.906 vs XGBoost 0.915 |
| 4 | EBM 全域解釋 | 停車位排第 1，形狀函數 −9.7 log-odds，原始資料 0% 取消 |
| 5 | 四個模型的 permutation importance | 每個模型都用到洩漏欄位，只有 EBM 直接看得到 |
| 6 | 拿掉洩漏欄位重訓 | 四個模型的 AUC 都掉 0.07–0.08 |
| 7 | 乾淨模型的 EBM 解釋 | 特殊需求、代理、lead_time、客戶類型；交互作用熱圖 |
| 8 | 局部解釋 | 和 SHAP 組 waterfall 同樣的兩筆訂房（#52779、#53521） |
| 9 | 總結 | 準確度與可讀性對照表 |

## 結果（test AUC）

| 模型 | 全部特徵 | 拿掉洩漏欄位 |
|---|---|---|
| Logistic Regression | 0.855 | 0.787 |
| Decision Tree | 0.885 | 0.809 |
| XGBoost | 0.915 | 0.844 |
| EBM | 0.906 | 0.831 |

XGBoost 用的是 SHAP 組調好的參數。在這台電腦上重訓後的 AUC（0.9146／0.8436）和 SHAP 組報告的（0.9142／0.8428）有千分位差異，原因是執行環境不同。

## 調參

`tune_hotel.py` 負責調參，結果寫進 `tuned_params.json`，大約要跑 1 小時，log 存在 `tune_log.txt`。

- **Logistic Regression、Decision Tree**：`RandomizedSearchCV`，5 折分層 CV，以 AUC 挑參數，做法和 SHAP 組相同。
- **XGBoost**：直接沿用 SHAP 組的參數（`shap/outputs/tuned/*/best_params.json`）。
- **EBM**：一次訓練要好幾分鐘，所以不跑 5 折 CV，改從訓練集切 20% 當驗證集。候選共 10 組：預設值加 9 組隨機參數。每組的驗證 AUC 記在 `ebm_search_*.csv`。調參和預設值只差約 0.001 AUC。

## 檔案

| 檔案 | 內容 |
|---|---|
| `ebm_demo_hotel.ipynb` | demo notebook，已執行並保留輸出 |
| `demo_utils.py` | 讀資料、四個模型、評估與畫圖函式，notebook 和調參腳本共用 |
| `tune_hotel.py`、`tuned_params.json` | 調參腳本與結果 |
| `models/` | 兩個 EBM 的存檔（合計約 10 MB） |
| `figures/` | notebook 產生的圖，可以直接放進投影片 |

## 錄影小提醒

- 錄影前先 Run All 一次，確認 `models/` 有存檔，正式錄時就不會卡在 EBM 訓練。
- 想示範「當場訓練」的話，可以只把兩個 EBM 的訓練錄進去，剪掉等待的那幾分鐘。
- 每段 markdown 的「觀察」就是講稿重點，照著講約 5–6 分鐘。時間不夠可以跳過第 5 節（permutation）和第 7 節的交互作用熱圖。
