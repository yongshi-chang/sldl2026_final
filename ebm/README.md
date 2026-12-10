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

## 結果（測試集，threshold = 0.5）

| 資料 | AUC | F1 | Accuracy |
|---|---|---|---|
| Adult | 0.931 | 0.715 | 0.876 |
| Hotel full | 0.906 | 0.691 | 0.839 |
| Hotel noleak | 0.830 | 0.586 | 0.807 |
