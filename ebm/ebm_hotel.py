"""
用 EBM 訓練 Hotel 資料，跑兩個版本：
  full    ：包含疑似洩漏欄位
  noleak  ：排除 hotel_meta.json 裡的 suspected_leakage 欄位
執行方式（在 repo 根目錄）：$env:PYTHONIOENCODING="utf-8"; py ebm/ebm_hotel.py
輸出：ebm/outputs/hotel_full/、ebm/outputs/hotel_noleak/
"""
import json
import os
import pickle
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

plt.rcParams["font.family"] = "Microsoft JhengHei"
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent.parent  # repo 根目錄
DATA_DIR = ROOT / "data" / "processed"
TARGET = "is_canceled"

train = pd.read_pickle(f"{DATA_DIR}/hotel_train.pkl")
test = pd.read_pickle(f"{DATA_DIR}/hotel_test.pkl")
with open(f"{DATA_DIR}/hotel_meta.json", encoding="utf-8") as f:
    LEAK = json.load(f)["suspected_leakage"]

SHAPE_TERMS = ["lead_time", "deposit_type", "total_of_special_requests",
               "market_segment", "previous_cancellations", "adr", "agent",
               "customer_type", "required_car_parking_spaces", "country",
               "booking_changes"]


def plot_importance(ebm, out_dir, tag):
    names, imp = ebm.term_names_, ebm.term_importances()
    top = np.argsort(imp)[-20:]
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh([names[i] for i in top], imp[top],
            color=["#C44E52" if any(l in names[i] for l in LEAK) else "#4C72B0" for i in top])
    ax.set_xlabel("平均影響力（平均絕對分數）")
    ax.set_title(f"Hotel（{tag}）：EBM 特徵重要性前 20 名\n紅色＝含疑似洩漏欄位；& 是交互作用項")
    fig.tight_layout()
    fig.savefig(f"{out_dir}/01_importance.png", dpi=130)
    plt.close(fig)


def plot_shape(ebm, glob, term, path):
    names = ebm.term_names_
    i = names.index(term)
    d = glob.data(i)
    scores = np.asarray(d["scores"])
    lo, hi = np.asarray(d["lower_bounds"]), np.asarray(d["upper_bounds"])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if ebm.feature_types_in_[ebm.term_features_[i][0]] == "continuous":
        edges = np.asarray(d["names"], dtype=float)
        ax.step(edges[:-1], scores, where="post", color="#4C72B0")
        ax.fill_between(edges[:-1], lo, hi, step="post", alpha=0.25, color="#4C72B0")
        ax.axhline(0, color="gray", lw=0.8)
        ax.set_xlabel(term)
        ax.set_ylabel("分數")
    else:
        cats = [str(c) for c in d["names"]]
        o = np.argsort(scores)
        ax.barh(np.array(cats)[o], scores[o],
                color=["#C44E52" if s < 0 else "#55A868" for s in scores[o]])
        ax.axvline(0, color="gray", lw=0.8)
        ax.set_xlabel("分數")
    ax.set_title(f"形狀函數：{term}（> 0 加分＝更可能取消；< 0 扣分）")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


results = {}
for tag, drop in [("full", []), ("noleak", LEAK)]:
    out_dir = ROOT / "ebm" / "outputs" / f"hotel_{tag}"
    os.makedirs(out_dir, exist_ok=True)
    features = [c for c in train.columns if c != TARGET and c not in drop]
    X_train, y_train = train[features], train[TARGET]
    X_test, y_test = test[features], test[TARGET]

    ebm = ExplainableBoostingClassifier(random_state=42)
    t0 = time.time()
    ebm.fit(X_train, y_train)
    print(f"\n===== Hotel {tag}（{len(features)} 個特徵）訓練時間 {time.time() - t0:.0f} 秒 =====")
    with open(f"{out_dir}/ebm_hotel_{tag}.pkl", "wb") as f:
        pickle.dump(ebm, f)

    prob = ebm.predict_proba(X_test)[:, 1]
    pred = (prob >= 0.5).astype(int)
    results[tag] = (roc_auc_score(y_test, prob), f1_score(y_test, pred),
                    accuracy_score(y_test, pred))
    print("AUC = %.4f   F1 = %.4f   Accuracy = %.4f" % results[tag])

    names, imp = ebm.term_names_, ebm.term_importances()
    print("特徵重要性前 15 名：")
    for i in np.argsort(imp)[::-1][:15]:
        print(f"  {names[i]:45s} {imp[i]:.3f}")

    plot_importance(ebm, out_dir, tag)
    glob = ebm.explain_global()
    for k, term in enumerate([t for t in SHAPE_TERMS if t in names], start=2):
        plot_shape(ebm, glob, term, f"{out_dir}/{k:02d}_shape_{term}.png")

print("\n===== 比較 =====")
for tag, (auc, f1, acc) in results.items():
    print(f"{tag:7s} AUC={auc:.4f}  F1={f1:.4f}  Acc={acc:.4f}")
