"""
EBM 在 Adult 上的調參實驗（不覆蓋 ebm_adult.py 的模型和圖）。
執行方式（在 repo 根目錄）：$env:PYTHONIOENCODING="utf-8"; py ebm/tune_adult.py
輸出：ebm/outputs/tuning/ 裡的 search_results.csv、final_results.csv

做法
1. 只用訓練集：再切成 80% 訓練 / 20% 驗證（分層抽樣），用驗證集 AUC 挑參數。
   測試集只在最後用一次，避免把測試集拿來調參（那也是一種洩漏）。
2. 一次只改一個參數（其他維持預設），看出哪個參數真的有影響。
   搜尋階段 outer_bags=4 以節省時間，多組設定平行訓練。
3. 把驗證 AUC 比預設好的改動組合起來，用完整設定（outer_bags=14）在整個訓練集重訓，
   在測試集上和預設版比較。
"""
import json
import os
import time
from pathlib import Path

import pandas as pd
from interpret.glassbox import ExplainableBoostingClassifier
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "ebm" / "outputs" / "tuning"
os.makedirs(OUT_DIR, exist_ok=True)

SEED = 42
SEARCH_BAGS = 4        # 搜尋時的 bagging 次數（預設 14）
JOBS_PER_FIT = 4       # 每個模型用幾個核心
PARALLEL_FITS = 4      # 同時跑幾個模型

train = pd.read_pickle(DATA_DIR / "adult_train.pkl")
test = pd.read_pickle(DATA_DIR / "adult_test.pkl")
features = [c for c in train.columns if c != "target"]
X, y = train[features], train["target"]
X_test, y_test = test[features], test["target"]
X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

# 一次只改一個參數；第一組是預設值（基準）
CANDIDATES = {
    "default": {},
    "learning_rate=0.005": {"learning_rate": 0.005},
    "learning_rate=0.03": {"learning_rate": 0.03},
    "interactions=0 (GAM)": {"interactions": 0},
    "interactions=5x": {"interactions": "5x"},
    "max_leaves=3": {"max_leaves": 3},
    "min_samples_leaf=20": {"min_samples_leaf": 20},
    "min_samples_leaf=50": {"min_samples_leaf": 50},
    "max_bins=256": {"max_bins": 256},
    "smoothing_rounds=200": {"smoothing_rounds": 200},
    "max_interaction_bins=32": {"max_interaction_bins": 32},
    "greedy_ratio=0 (pure cyclic)": {"greedy_ratio": 0.0},
}


def fit_eval(name, params):
    t0 = time.time()
    ebm = ExplainableBoostingClassifier(random_state=SEED, outer_bags=SEARCH_BAGS,
                                        n_jobs=JOBS_PER_FIT, **params)
    ebm.fit(X_tr, y_tr)
    auc = roc_auc_score(y_val, ebm.predict_proba(X_val)[:, 1])
    secs = time.time() - t0
    print(f"[search] {name:32s} val AUC = {auc:.4f}  ({secs:.0f}s)", flush=True)
    return {"config": name, "params": json.dumps(params), "val_auc": auc, "fit_sec": secs}


def test_eval(name, params):
    t0 = time.time()
    ebm = ExplainableBoostingClassifier(random_state=SEED, n_jobs=6, **params)  # 完整設定：outer_bags=14
    ebm.fit(X, y)
    secs = time.time() - t0
    prob = ebm.predict_proba(X_test)[:, 1]
    pred = (prob >= 0.5).astype(int)
    row = {"config": name, "params": json.dumps(params),
           "test_auc": roc_auc_score(y_test, prob), "test_f1": f1_score(y_test, pred),
           "test_accuracy": accuracy_score(y_test, pred), "fit_sec": secs,
           "n_terms": len(ebm.term_names_)}
    print(f"[final]  {name:32s} test AUC = {row['test_auc']:.4f}  F1 = {row['test_f1']:.4f}  ({secs:.0f}s)", flush=True)
    return row


if __name__ == "__main__":
    t_all = time.time()
    print(f"Stage 1: {len(CANDIDATES)} configs, outer_bags={SEARCH_BAGS}, "
          f"{PARALLEL_FITS} in parallel", flush=True)
    rows = Parallel(n_jobs=PARALLEL_FITS)(delayed(fit_eval)(n, p) for n, p in CANDIDATES.items())
    search = pd.DataFrame(rows)
    base = search.loc[search.config == "default", "val_auc"].item()
    search["gain_vs_default"] = search.val_auc - base
    search = search.sort_values("val_auc", ascending=False)
    search.to_csv(OUT_DIR / "search_results.csv", index=False)
    print(search[["config", "val_auc", "gain_vs_default", "fit_sec"]].to_string(index=False), flush=True)

    # Stage 2: 把有幫助的改動合併（同一個參數只取最好的那個值）
    combo = {}
    for _, r in search.iterrows():
        if r.config == "default" or r.gain_vs_default <= 0.0005:
            continue
        for k, v in json.loads(r.params).items():
            combo.setdefault(k, v)
    print(f"\nCombined params: {combo}", flush=True)

    finals = [("default", {})]
    if combo:
        finals.append(("tuned (combined)", combo))
        best_single = search[search.config != "default"].iloc[0]
        if json.loads(best_single.params) != combo:
            finals.append((f"best single: {best_single.config}", json.loads(best_single.params)))
    print(f"\nStage 2: {len(finals)} final fits with outer_bags=14", flush=True)
    final = pd.DataFrame(Parallel(n_jobs=len(finals))(delayed(test_eval)(n, p) for n, p in finals))
    final.to_csv(OUT_DIR / "final_results.csv", index=False)
    print(final.to_string(index=False), flush=True)
    print(f"\nTotal time: {(time.time() - t_all) / 60:.1f} min", flush=True)
