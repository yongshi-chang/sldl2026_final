"""
用 EBM 訓練 Adult 資料，並畫出解釋圖。
執行方式（在 repo 根目錄）：$env:PYTHONIOENCODING="utf-8"; py ebm/ebm_adult.py
輸出：ebm/outputs/adult/ 資料夾裡的圖檔和模型
"""
import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

plt.rcParams["font.family"] = "Microsoft JhengHei"  # 讓圖上可以顯示中文
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent.parent  # repo 根目錄
DATA_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "ebm" / "outputs" / "adult"
os.makedirs(OUT_DIR, exist_ok=True)

# ---------- 1. 讀資料 ----------
train = pd.read_pickle(f"{DATA_DIR}/adult_train.pkl")
test = pd.read_pickle(f"{DATA_DIR}/adult_test.pkl")
features = [c for c in train.columns if c != "target"]
X_train, y_train = train[features], train["target"]
X_test, y_test = test[features], test["target"]

# ---------- 2. 訓練 EBM ----------
ebm = ExplainableBoostingClassifier(random_state=42)
t0 = time.time()
ebm.fit(X_train, y_train)
print(f"訓練時間：{time.time() - t0:.0f} 秒")

# 存下模型，之後要畫圖可直接讀回來，不用重新訓練：
#   import pickle; ebm = pickle.load(open("ebm/outputs/adult/ebm_adult.pkl", "rb"))
import pickle
with open(f"{OUT_DIR}/ebm_adult.pkl", "wb") as f:
    pickle.dump(ebm, f)

# ---------- 3. 評估 ----------
prob = ebm.predict_proba(X_test)[:, 1]
pred = (prob >= 0.5).astype(int)
print(f"AUC      = {roc_auc_score(y_test, prob):.4f}")
print(f"F1       = {f1_score(y_test, pred):.4f}")
print(f"Accuracy = {accuracy_score(y_test, pred):.4f}")

# ---------- 4. 整體重要性 ----------
names = ebm.term_names_
imp = ebm.term_importances()
order = np.argsort(imp)
top = order[-20:]  # 只畫前 20 名，完整清單印在終端機
fig, ax = plt.subplots(figsize=(8, 7))
ax.barh([names[i] for i in top], imp[top], color="#4C72B0")
ax.set_xlabel("平均影響力（平均絕對分數）")
ax.set_title("Adult：EBM 特徵重要性前 20 名（名稱有 & 的是交互作用項）")
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/01_importance.png", dpi=130)
plt.close(fig)

print("\n特徵重要性（由大到小）：")
for i in order[::-1]:
    print(f"  {names[i]:40s} {imp[i]:.3f}")

# ---------- 5. 每個特徵的形狀函數 ----------
glob = ebm.explain_global()


def plot_shape(term, fname):
    i = names.index(term)
    d = glob.data(i)
    scores = np.asarray(d["scores"])
    lo, hi = np.asarray(d["lower_bounds"]), np.asarray(d["upper_bounds"])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if ebm.feature_types_in_[ebm.term_features_[i][0]] == "continuous":
        edges = np.asarray(d["names"], dtype=float)  # 連續變數：names 是切點
        ax.step(edges[:-1], scores, where="post", color="#4C72B0")
        ax.fill_between(edges[:-1], lo, hi, step="post", alpha=0.25, color="#4C72B0")
        ax.axhline(0, color="gray", lw=0.8)
        ax.set_xlabel(term)
        ax.set_ylabel("分數")
    else:  # 類別變數：每個類別一根柱子
        cats = [str(c) for c in d["names"]]
        o = np.argsort(scores)
        ax.barh(np.array(cats)[o], scores[o],
                color=["#C44E52" if s < 0 else "#55A868" for s in scores[o]])
        ax.axvline(0, color="gray", lw=0.8)
        ax.set_xlabel("分數")
    ax.set_title(f"形狀函數：{term}（> 0 加分＝更可能 >50K；< 0 扣分）")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/{fname}", dpi=130)
    plt.close(fig)


for k, term in enumerate(["age", "education_num", "hours_per_week",
                          "capital_gain", "marital_status", "relationship",
                          "occupation", "sex"], start=2):
    plot_shape(term, f"{k:02d}_shape_{term}.png")

# ---------- 6. 單筆預測拆解 ----------
contrib = ebm.eval_terms(X_test)          # 每筆 × 每個 term 的分數
intercept = float(ebm.intercept_[0])


def plot_local(idx, fname, title):
    c = contrib[idx]
    o = np.argsort(np.abs(c))[-12:]       # 影響最大的 12 項
    labels = []
    for j in o:
        feats = ebm.term_features_[j]
        val = " , ".join(str(X_test.iloc[idx, f]) for f in feats)
        labels.append(f"{names[j]} = {val}")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(labels, c[o], color=["#C44E52" if v < 0 else "#55A868" for v in c[o]])
    ax.axvline(0, color="gray", lw=0.8)
    total = intercept + c.sum()
    ax.set_title(f"{title}\n起始分 {intercept:.2f} + 各項加總 {c.sum():.2f} = "
                 f"{total:.2f} → 機率 {1/(1+np.exp(-total)):.0%}（實際答案：{y_test.iloc[idx]}）")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/{fname}", dpi=130)
    plt.close(fig)


hi_idx = int(np.where((prob > 0.85) & (y_test.values == 1))[0][0])
lo_idx = int(np.where((prob < 0.05) & (y_test.values == 0))[0][0])
plot_local(hi_idx, "10_local_high.png", f"測試集第 {hi_idx} 筆：模型認為很可能 >50K")
plot_local(lo_idx, "11_local_low.png", f"測試集第 {lo_idx} 筆：模型認為很不可能 >50K")

print(f"\n圖已存到 {OUT_DIR}/")
