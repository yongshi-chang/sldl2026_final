"""
train_xgb.ipynb 和 shap.ipynb 共用的設定與函式。

兩個 notebook 都用 `from common import ...` 讀這裡的東西，包括資料怎麼讀、有哪些設定、模型存在哪裡。
"""
import json

import pandas as pd
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score

# ---- 全域設定 ----
RANDOM_STATE = 42
DATA_DIR = "../data/processed"
OUT_DIR = "outputs"

# 三個資料設定：名稱 → load_data() 要用的參數
DATASETS = {
    "adult":        {"name": "adult", "exclude_leakage": False},
    "hotel_full":   {"name": "hotel", "exclude_leakage": False},
    "hotel_noleak": {"name": "hotel", "exclude_leakage": True},
}

# 兩個模型版本
VERSIONS = ["default", "tuned"]


def load_data(name, exclude_leakage=False):
    """
    讀取前處理後的資料（與 README 的 load_data 相同）。
    name: "adult" 或 "hotel"
    exclude_leakage: 只對 hotel 有效；True → 排除 hotel_meta.json 裡的疑似洩漏欄位
    回傳 X_train, y_train, X_test, y_test
    """
    train = pd.read_pickle(f"{DATA_DIR}/{name}_train.pkl")
    test = pd.read_pickle(f"{DATA_DIR}/{name}_test.pkl")

    target = "target" if name == "adult" else "is_canceled"
    drop = [target]

    if name == "hotel" and exclude_leakage:
        with open(f"{DATA_DIR}/hotel_meta.json", encoding="utf-8") as f:
            drop += json.load(f)["suspected_leakage"]

    features = [c for c in train.columns if c not in drop]
    return train[features], train[target], test[features], test[target]


def load_all():
    """一次讀入 DATASETS 裡的三個設定，回傳 {設定名稱: {"X_train", "y_train", "X_test", "y_test"}}"""
    data = {}
    for key, cfg in DATASETS.items():
        X_train, y_train, X_test, y_test = load_data(**cfg)   # **cfg：把 dict 展開成參數
        data[key] = {"X_train": X_train, "y_train": y_train,
                     "X_test": X_test, "y_test": y_test}
    return data


def evaluate(model, d):
    """
    算訓練 / 測試 AUC，以及門檻 0.5 下的測試 F1、Accuracy。
    d：load_all() 回傳的其中一個設定，例如 data["adult"]
    """
    p_train = model.predict_proba(d["X_train"])[:, 1]   # [:, 1] = 正類的機率
    p_test = model.predict_proba(d["X_test"])[:, 1]
    y_pred = (p_test >= 0.5).astype(int)
    return {
        "training_auc": roc_auc_score(d["y_train"], p_train),
        "testing_auc": roc_auc_score(d["y_test"], p_test),
        "testing_f1": f1_score(d["y_test"], y_pred),
        "testing_accuracy": accuracy_score(d["y_test"], y_pred),
    }


def out_folder(ver, key):
    """某個版本、某個設定的輸出資料夾，例如 shap/outputs/tuned/adult"""
    return f"{OUT_DIR}/{ver}/{key}"


def model_path(ver, key):
    """模型檔的路徑，例如 outputs/tuned/adult/xgb_model.json"""
    return f"{out_folder(ver, key)}/xgb_model.json"
