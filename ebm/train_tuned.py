"""
用調參結果（outputs/tuning_all/best_params.json）重訓三個 EBM，存檔並在測試集評估。
執行（repo 根目錄）：py ebm/train_tuned.py
輸出：ebm/outputs/tuned/ebm_<dataset>_tuned.pkl、tuned_results.csv
"""
import json
import pickle
import time
from pathlib import Path

import pandas as pd
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "ebm" / "outputs" / "tuned"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42

with open(ROOT / "ebm" / "outputs" / "tuning_all" / "best_params.json", encoding="utf-8") as f:
    BEST = json.load(f)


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


rows = []
for name in ["adult", "hotel_full", "hotel_noleak"]:
    X, y, Xt, yt = load(name)
    params = BEST[name]["params"]
    t0 = time.time()
    ebm = ExplainableBoostingClassifier(random_state=SEED, **params).fit(X, y)
    sec = time.time() - t0
    p = ebm.predict_proba(Xt)[:, 1]
    row = {"dataset": name, "config": BEST[name]["config"], "train_sec": round(sec, 1),
           "test_auc": round(roc_auc_score(yt, p), 4),
           "test_f1": round(f1_score(yt, p >= 0.5), 4),
           "test_acc": round(accuracy_score(yt, p >= 0.5), 4)}
    rows.append(row)
    print(row, flush=True)
    with open(OUT_DIR / f"ebm_{name}_tuned.pkl", "wb") as f:
        pickle.dump(ebm, f)

pd.DataFrame(rows).to_csv(OUT_DIR / "tuned_results.csv", index=False)
print("saved to", OUT_DIR)
