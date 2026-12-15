"""
Hotel 四個模型的調參，結果寫進 tuned_params.json，demo notebook 直接讀。

- Logistic Regression、Decision Tree：RandomizedSearchCV，5 折分層 CV，以 AUC 選參數
  （和 SHAP 組 train_xgb.ipynb 的做法一樣）。
- XGBoost：直接沿用 SHAP 組調好的參數（shap/outputs/tuned/*/best_params.json），
  兩組 demo 用的是同一個 XGBoost。
- EBM：一次訓練要好幾分鐘，5 折 CV 太慢，改從訓練集切 20% 當驗證集，
  隨機抽參數組合（含預設值）比較驗證 AUC。

執行（約 1 小時，大部分時間花在 EBM）：
    python tune_hotel.py
"""
import json
import time

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (ParameterSampler, RandomizedSearchCV,
                                     StratifiedKFold, train_test_split)

from demo_utils import (HERE, PARAMS_PATH, RANDOM_STATE, load_data,
                        make_ebm, make_logreg, make_tree)

SETTINGS = {"hotel_full": False, "hotel_noleak": True}

# SHAP 組 tuned 版的 XGBoost 參數（hotel_full 和 hotel_noleak 相同）
XGB_PARAMS = {
    "colsample_bytree": 0.6579579488364892,
    "learning_rate": 0.052842222499425995,
    "max_depth": 10,
    "min_child_weight": 5.239990423505207,
    "n_estimators": 346,
    "reg_lambda": 2.2093834415066285,
    "subsample": 0.9046478461314871,
}
XGB_CV_AUC = {"hotel_full": 0.9092883476193785, "hotel_noleak": 0.836398609162571}

LOGREG_SPACE = {"clf__alpha": loguniform(1e-2, 1e3)}   # sklearn 1.10 起用 alpha = 1/C
TREE_SPACE = {
    "clf__max_depth": randint(3, 21),
    "clf__min_samples_leaf": randint(1, 201),
    "clf__criterion": ["gini", "entropy"],
}
EBM_SPACE = {
    "learning_rate": [0.005, 0.01, 0.015, 0.03, 0.05],
    "max_leaves": [2, 3],
    "min_samples_leaf": [2, 4, 10, 20],
    "smoothing_rounds": [75, 200, 500],
    "interactions": ["3x", "5x"],
    "max_bins": [256, 1024],
}
EBM_DEFAULT = {"learning_rate": 0.015, "max_leaves": 2, "min_samples_leaf": 4,
               "smoothing_rounds": 75, "interactions": "3x", "max_bins": 1024}
EBM_N_RANDOM = 9          # 加上預設值，共 10 組
EBM_SEARCH_BAGS = 7       # 搜尋時用 7 個 outer bag 加速；最後的模型用預設的 14 個


def search_cv(maker, space, n_iter, X, y):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    s = RandomizedSearchCV(maker(X), space, n_iter=n_iter, scoring="roc_auc", cv=cv,
                           n_jobs=-1, random_state=RANDOM_STATE, refit=False)
    s.fit(X, y)
    params = {k.replace("clf__", ""): (v.item() if hasattr(v, "item") else v)
              for k, v in s.best_params_.items()}
    return params, float(s.best_score_), pd.DataFrame(s.cv_results_)


def search_ebm(X, y, log_path):
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    candidates = [EBM_DEFAULT] + list(ParameterSampler(
        EBM_SPACE, n_iter=EBM_N_RANDOM, random_state=RANDOM_STATE))
    rows = []
    for i, p in enumerate(candidates):
        t0 = time.time()
        m = make_ebm(outer_bags=EBM_SEARCH_BAGS, **p).fit(X_tr, y_tr)
        auc = roc_auc_score(y_val, m.predict_proba(X_val)[:, 1])
        rows.append({**p, "val_auc": auc, "seconds": round(time.time() - t0)})
        print(f"    EBM {i + 1:2d}/{len(candidates)}  val AUC {auc:.4f}  "
              f"({rows[-1]['seconds']} s)  {p}", flush=True)
        pd.DataFrame(rows).to_csv(log_path, index=False)
    best = max(rows, key=lambda r: r["val_auc"])
    params = {k: best[k] for k in EBM_SPACE}
    return params, best["val_auc"], pd.DataFrame(rows)


def main():
    result = {}
    for setting, exclude in SETTINGS.items():
        print(f"===== {setting} =====", flush=True)
        X, y, _, _ = load_data(exclude_leakage=exclude)
        result[setting] = {}

        t0 = time.time()
        p, score, _ = search_cv(make_logreg, LOGREG_SPACE, 20, X, y)
        result[setting]["logreg"] = {"params": p, "score": score, "method": "5-fold CV AUC, 20 draws"}
        print(f"  Logistic Regression  CV AUC {score:.4f}  {p}  ({time.time() - t0:.0f} s)", flush=True)

        t0 = time.time()
        p, score, _ = search_cv(make_tree, TREE_SPACE, 40, X, y)
        result[setting]["tree"] = {"params": p, "score": score, "method": "5-fold CV AUC, 40 draws"}
        print(f"  Decision Tree        CV AUC {score:.4f}  {p}  ({time.time() - t0:.0f} s)", flush=True)

        result[setting]["xgb"] = {"params": XGB_PARAMS, "score": XGB_CV_AUC[setting],
                                  "method": "SHAP team: 5-fold CV AUC, 30 draws"}

        p, score, _ = search_ebm(X, y, HERE / f"ebm_search_{setting}.csv")
        result[setting]["ebm"] = {"params": p, "score": score,
                                  "method": "20% holdout AUC, default + 9 random draws"}
        print(f"  EBM                  val AUC {score:.4f}  {p}", flush=True)

        with open(PARAMS_PATH, "w", encoding="utf-8") as f:   # 每跑完一個設定就先存
            json.dump(result, f, indent=2, ensure_ascii=False)
    print("已寫入", PARAMS_PATH)


if __name__ == "__main__":
    main()
