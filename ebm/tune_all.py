"""
EBM 調參：Adult、Hotel（全部特徵）、Hotel（排除疑似洩漏）三個資料集。
規則和 XGBoost 組員一致：只用訓練集做 5-fold 交叉驗證、以 AUC 挑參數，測試集最後只用一次。
EBM 訓練慢，所以只試 8 組最可能有影響的設定（依 ebm/tune_adult.py 的單參數實驗挑選）。

執行方式（在 repo 根目錄）：$env:PYTHONIOENCODING="utf-8"; py ebm/tune_all.py
輸出（不覆蓋 ebm_adult.py / ebm_hotel.py 的模型和圖）：
  ebm/outputs/tuning_all/cv_results.csv   每個（資料集, 設定, fold）的驗證 AUC，可中斷後續跑
  ebm/outputs/tuning_all/cv_summary.csv   每個（資料集, 設定）的平均 AUC
  ebm/outputs/tuning_all/final_results.csv 每個資料集最佳設定在測試集的結果
  ebm/outputs/tuning_all/best_params.json
"""
import json
import os
import time
from pathlib import Path

import pandas as pd
from interpret.glassbox import ExplainableBoostingClassifier
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "ebm" / "outputs" / "tuning_all"
os.makedirs(OUT_DIR, exist_ok=True)
CV_FILE = OUT_DIR / "cv_results.csv"

SEED = 42
N_FOLDS = 5
SEARCH_BAGS = 4      # 搜尋時的 bagging 次數（最後重訓用預設 14）
JOBS_PER_FIT = 4
PARALLEL_FITS = 4

CONFIGS = {
    "default": {},
    "min_samples_leaf=20": {"min_samples_leaf": 20},
    "min_samples_leaf=50": {"min_samples_leaf": 50},
    "interactions=5x": {"interactions": "5x"},
    "max_interaction_bins=32": {"max_interaction_bins": 32},
    "max_leaves=3": {"max_leaves": 3},
    "learning_rate=0.03": {"learning_rate": 0.03},
    "msl=50 + interactions=5x": {"min_samples_leaf": 50, "interactions": "5x"},
}

# 預設版在測試集的結果（ebm_adult.py / ebm_hotel.py 已跑過，見 README）
DEFAULT_TEST = {"adult": (0.9312, 0.7145), "hotel_full": (0.9055, 0.6907), "hotel_noleak": (0.8298, 0.5856)}


def load(name):
    if name == "adult":
        tr, te, target, drop = (pd.read_pickle(DATA_DIR / "adult_train.pkl"),
                                pd.read_pickle(DATA_DIR / "adult_test.pkl"), "target", [])
    else:
        tr, te, target = (pd.read_pickle(DATA_DIR / "hotel_train.pkl"),
                          pd.read_pickle(DATA_DIR / "hotel_test.pkl"), "is_canceled")
        with open(DATA_DIR / "hotel_meta.json", encoding="utf-8") as f:
            drop = json.load(f)["suspected_leakage"] if name == "hotel_noleak" else []
    feats = [c for c in tr.columns if c != target and c not in drop]
    return tr[feats], tr[target], te[feats], te[target]


def cv_fit(dataset, cfg, fold, X, y, tr_idx, va_idx):
    t0 = time.time()
    ebm = ExplainableBoostingClassifier(random_state=SEED, outer_bags=SEARCH_BAGS,
                                        n_jobs=JOBS_PER_FIT, **CONFIGS[cfg])
    ebm.fit(X.iloc[tr_idx], y.iloc[tr_idx])
    auc = roc_auc_score(y.iloc[va_idx], ebm.predict_proba(X.iloc[va_idx])[:, 1])
    row = {"dataset": dataset, "config": cfg, "fold": fold, "val_auc": auc, "fit_sec": time.time() - t0}
    print(f"[cv] {dataset:13s} {cfg:26s} fold {fold}  AUC {auc:.4f}  ({row['fit_sec']:.0f}s)", flush=True)
    return row


def main():
    t_all = time.time()
    done = pd.read_csv(CV_FILE) if CV_FILE.exists() else pd.DataFrame(
        columns=["dataset", "config", "fold", "val_auc", "fit_sec"])
    finals, best_params = [], {}

    for dataset in ["adult", "hotel_full", "hotel_noleak"]:
        t_ds = time.time()
        X, y, X_test, y_test = load(dataset)
        folds = list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(X, y))
        todo = [(c, k) for c in CONFIGS for k in range(N_FOLDS)
                if not ((done.dataset == dataset) & (done.config == c) & (done.fold == k)).any()]
        print(f"\n===== {dataset}: {len(X)} rows, {X.shape[1]} features, {len(todo)} CV fits to run =====", flush=True)
        rows = Parallel(n_jobs=PARALLEL_FITS)(
            delayed(cv_fit)(dataset, c, k, X, y, *folds[k]) for c, k in todo)
        if rows:
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
            done.to_csv(CV_FILE, index=False)

        summ = (done[done.dataset == dataset].groupby("config")
                .agg(mean_auc=("val_auc", "mean"), std_auc=("val_auc", "std"), mean_fit_sec=("fit_sec", "mean"))
                .sort_values("mean_auc", ascending=False))
        base = summ.loc["default", "mean_auc"]
        summ["gain_vs_default"] = summ.mean_auc - base
        print(summ.round(4).to_string(), flush=True)
        best = summ.index[0]
        best_params[dataset] = {"config": best, "params": CONFIGS[best],
                                "cv_auc": float(summ.loc[best, "mean_auc"]),
                                "cv_gain_vs_default": float(summ.loc[best, "gain_vs_default"])}

        # 最佳設定用完整設定（outer_bags=14）在整個訓練集重訓，測試集評估一次
        t0 = time.time()
        if best == "default":
            auc, f1 = DEFAULT_TEST[dataset]
            acc, fit_sec = float("nan"), float("nan")
            print(f"[final] {dataset}: best is default -> test AUC {auc:.4f} (from earlier run)", flush=True)
        else:
            ebm = ExplainableBoostingClassifier(random_state=SEED, **CONFIGS[best])
            ebm.fit(X, y)
            fit_sec = time.time() - t0
            prob = ebm.predict_proba(X_test)[:, 1]
            pred = (prob >= 0.5).astype(int)
            auc, f1, acc = roc_auc_score(y_test, prob), f1_score(y_test, pred), accuracy_score(y_test, pred)
            print(f"[final] {dataset}: {best}  test AUC {auc:.4f}  F1 {f1:.4f}  ({fit_sec:.0f}s)", flush=True)
        d_auc, d_f1 = DEFAULT_TEST[dataset]
        finals.append({"dataset": dataset, "best_config": best, "cv_auc_best": best_params[dataset]["cv_auc"],
                       "cv_auc_default": float(base), "test_auc_tuned": auc, "test_f1_tuned": f1,
                       "test_acc_tuned": acc, "test_auc_default": d_auc, "test_f1_default": d_f1,
                       "test_auc_gain": auc - d_auc, "final_fit_sec": fit_sec,
                       "dataset_minutes": (time.time() - t_ds) / 60})
        pd.DataFrame(finals).to_csv(OUT_DIR / "final_results.csv", index=False)
        with open(OUT_DIR / "best_params.json", "w", encoding="utf-8") as f:
            json.dump(best_params, f, indent=2, ensure_ascii=False)

    summary = (done.groupby(["dataset", "config"]).val_auc.agg(["mean", "std"]).reset_index())
    summary.to_csv(OUT_DIR / "cv_summary.csv", index=False)
    print("\n" + pd.DataFrame(finals).round(4).to_string(index=False), flush=True)
    print(f"\nTotal time: {(time.time() - t_all) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
