"""
EBM demo（Hotel）共用的設定、模型與畫圖函式。

ebm_demo_hotel.ipynb 和 tune_hotel.py 都從這裡 import，
所以調參時用的模型和 demo 時用的模型一定是同一個。
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from interpret.glassbox import ExplainableBoostingClassifier

# ---- 路徑與全域設定 ----
RANDOM_STATE = 42
HERE = Path(__file__).resolve().parent
ROOT = next(p for p in [HERE, *HERE.parents] if (p / "data" / "processed").is_dir())
DATA_DIR = ROOT / "data" / "processed"
PARAMS_PATH = HERE / "tuned_params.json"
MODEL_DIR = HERE / "models"
FIG_DIR = HERE / "figures"

with open(DATA_DIR / "hotel_meta.json", encoding="utf-8") as f:
    META = json.load(f)
CAT_COLS = META["categorical_cols"]
LEAKAGE_COLS = META["suspected_leakage"]

MODEL_NAMES = {
    "logreg": "Logistic Regression",
    "tree": "Decision Tree",
    "xgb": "XGBoost",
    "ebm": "EBM",
}
MODEL_COLORS = {
    "logreg": "#8C8C8C",
    "tree": "#C9A227",
    "xgb": "#4C72B0",
    "ebm": "#DD5143",
}


# ---- 資料 ----
def load_data(exclude_leakage=False):
    """讀前處理後的 Hotel 資料（沿用 repo 的切分）。回傳 X_train, y_train, X_test, y_test"""
    train = pd.read_pickle(DATA_DIR / "hotel_train.pkl")
    test = pd.read_pickle(DATA_DIR / "hotel_test.pkl")
    drop = [META["target"]] + (LEAKAGE_COLS if exclude_leakage else [])
    features = [c for c in train.columns if c not in drop]
    return (train[features], train[META["target"]],
            test[features], test[META["target"]])


def _split_cols(X):
    cat = [c for c in X.columns if c in CAT_COLS]
    num = [c for c in X.columns if c not in CAT_COLS]
    return cat, num


# ---- 四個模型 ----
def make_logreg(X, **params):
    """類別特徵 one-hot、數值特徵標準化，再接 Logistic Regression"""
    cat, num = _split_cols(X)
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
        ("num", StandardScaler(), num),
    ])
    return Pipeline([("pre", pre),
                     ("clf", LogisticRegression(max_iter=3000, **params))])


def make_tree(X, **params):
    """類別特徵 one-hot，數值特徵原樣，再接單棵決策樹"""
    cat, num = _split_cols(X)
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
        ("num", "passthrough", num),
    ])
    return Pipeline([("pre", pre),
                     ("clf", DecisionTreeClassifier(random_state=RANDOM_STATE, **params))])


def make_xgb(X=None, **params):
    """XGBoost 直接吃 pandas 的 category 欄位"""
    return XGBClassifier(tree_method="hist", enable_categorical=True,
                         random_state=RANDOM_STATE, n_jobs=-1, **params)


def make_ebm(X=None, **params):
    return ExplainableBoostingClassifier(random_state=RANDOM_STATE, **params)


MAKERS = {"logreg": make_logreg, "tree": make_tree, "xgb": make_xgb, "ebm": make_ebm}


def load_tuned_params(setting):
    """setting: "hotel_full" 或 "hotel_noleak"。回傳 {模型: 參數}"""
    with open(PARAMS_PATH, encoding="utf-8") as f:
        all_params = json.load(f)
    return {m: all_params[setting][m]["params"] for m in MAKERS}


# ---- 評估 ----
def evaluate(model, X_train, y_train, X_test, y_test):
    p_train = model.predict_proba(X_train)[:, 1]
    p_test = model.predict_proba(X_test)[:, 1]
    y_pred = (p_test >= 0.5).astype(int)
    return {
        "Train AUC": roc_auc_score(y_train, p_train),
        "Test AUC": roc_auc_score(y_test, p_test),
        "Test F1": f1_score(y_test, y_pred),
        "Test Accuracy": accuracy_score(y_test, y_pred),
    }


def metrics_table(models, X_train, y_train, X_test, y_test):
    rows = {MODEL_NAMES[k]: evaluate(m, X_train, y_train, X_test, y_test)
            for k, m in models.items()}
    return pd.DataFrame(rows).T.round(4)


# ---- 畫圖：模型比較 ----
def plot_roc(models, X_test, y_test, title, ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(5.2, 5))
    for k, m in models.items():
        p = m.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, p)
        auc = roc_auc_score(y_test, p)
        ax.plot(fpr, tpr, color=MODEL_COLORS[k], lw=2.4 if k == "ebm" else 1.6,
                label=f"{MODEL_NAMES[k]}  (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], ls=":", color="grey", lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title=title)
    ax.legend(loc="lower right", fontsize=9, frameon=False)
    return ax


def plot_auc_comparison(full_table, clean_table):
    """兩種資料設定下，四個模型的 test AUC 並排"""
    names = list(full_table.index)
    keys = [k for k in MODEL_NAMES if MODEL_NAMES[k] in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, (tab, label, alpha) in enumerate([(full_table, "All features", 1.0),
                                             (clean_table, "Leakage removed", 0.45)]):
        vals = tab.loc[names, "Test AUC"].values
        bars = ax.bar(x + (i - 0.5) * 0.38, vals, width=0.36, label=label,
                      color=[MODEL_COLORS[k] for k in keys], alpha=alpha,
                      edgecolor="black", linewidth=0.6)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x, names)
    ax.set_ylim(0.7, 0.95)
    ax.set_ylabel("Test AUC")
    ax.set_title("Test AUC: all features (solid) vs leakage removed (faded)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def permutation_ranking(models, X_test, y_test, n_rows=4000, n_repeats=3):
    """
    用同一把尺比較四個模型「靠哪些特徵」：把某個特徵打亂後，test AUC 掉多少。
    回傳 DataFrame：列 = 特徵，欄 = 模型，值 = AUC 下降量
    """
    from sklearn.inspection import permutation_importance
    Xs = X_test.sample(n_rows, random_state=RANDOM_STATE)
    ys = y_test.loc[Xs.index]
    out = {}
    for k, m in models.items():
        r = permutation_importance(m, Xs, ys, scoring="roc_auc", n_repeats=n_repeats,
                                   random_state=RANDOM_STATE, n_jobs=1)
        out[MODEL_NAMES[k]] = pd.Series(r.importances_mean, index=Xs.columns)
    return pd.DataFrame(out)


def plot_permutation(perm, top=8, highlight=()):
    """每個模型各畫一張，顯示最依賴的前 top 個特徵；highlight 的特徵塗紅"""
    fig, axes = plt.subplots(1, perm.shape[1], figsize=(4.0 * perm.shape[1], 3.6))
    for ax, col in zip(axes, perm.columns):
        s = perm[col].sort_values(ascending=False).head(top)[::-1]
        colors = ["#DD5143" if f in highlight else "#9BB0C9" for f in s.index]
        ax.barh(s.index, s.values, color=colors)
        ax.set_title(col, fontsize=11)
        ax.tick_params(axis="y", labelsize=8.5)
        ax.set_xlabel("AUC drop when shuffled", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


# ---- 畫圖：EBM ----
def _shape_data(ebm, name):
    i = ebm.term_names_.index(name)
    return ebm.explain_global().data(i)


def plot_ebm_importance(ebm, top=12, highlight=(), title="EBM term importance"):
    imp = pd.Series(ebm.term_importances(), index=ebm.term_names_)
    s = imp.sort_values(ascending=False).head(top)[::-1]
    colors = ["#DD5143" if t in highlight else ("#E8A33D" if " & " in t else "#4C72B0")
              for t in s.index]
    fig, ax = plt.subplots(figsize=(7, 0.36 * len(s) + 1))
    ax.barh(s.index, s.values, color=colors)
    ax.set_xlabel("Mean |score| (log-odds)")
    ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def draw_shape(ebm, name, ax, X=None):
    """畫一個主效果的形狀函數；連續特徵畫階梯線，類別特徵畫長條"""
    d = _shape_data(ebm, name)
    scores = np.asarray(d["scores"])
    lo, hi = d.get("lower_bounds"), d.get("upper_bounds")
    names = d["names"]
    if len(names) == len(scores) + 1:                      # 連續：names 是切點
        edges = np.asarray(names, dtype=float)
        if X is not None:                                  # 只畫資料實際涵蓋的範圍
            q = np.quantile(X[name], [0.0, 0.995])
            keep = (edges[1:] >= q[0]) & (edges[:-1] <= q[1])
            edges = np.r_[edges[:-1][keep], edges[1:][keep][-1]]
            scores = scores[keep]
            if lo is not None:
                lo, hi = np.asarray(lo)[keep], np.asarray(hi)[keep]
        ax.step(edges, np.r_[scores, scores[-1]], where="post", color="#4C72B0", lw=2)
        if lo is not None:
            ax.fill_between(edges, np.r_[lo, lo[-1]], np.r_[hi, hi[-1]],
                            step="post", color="#4C72B0", alpha=0.18, lw=0)
    else:                                                  # 類別
        order = np.argsort(scores)
        labels = [str(names[j]) for j in order]
        vals = scores[order]
        ax.barh(labels, vals, color=["#DD5143" if v > 0 else "#4C72B0" for v in vals])
        ax.tick_params(axis="y", labelsize=8)
    ax.axhline(0, color="grey", lw=0.8) if len(names) == len(scores) + 1 else ax.axvline(0, color="grey", lw=0.8)
    ax.set_title(name, fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)


def plot_shapes(ebm, names, X=None, ncols=None):
    ncols = ncols or len(names)
    nrows = int(np.ceil(len(names) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.3 * ncols, 3.3 * nrows), squeeze=False)
    for ax, n in zip(axes.ravel(), names):
        draw_shape(ebm, n, ax, X)
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    fig.supylabel("Score (log-odds)", fontsize=10)
    fig.tight_layout()
    return fig


def plot_interaction(ebm, pair, X=None):
    """畫一個交互作用項的 2D 熱圖"""
    d = _shape_data(ebm, pair)
    scores = np.asarray(d["scores"]).T                     # 列 = 第二個特徵
    left, right = list(d["left_names"]), list(d["right_names"])

    def _labels(names, n):
        if len(names) == n + 1:                            # 連續 → 區間中點
            e = np.asarray(names, dtype=float)
            return [f"{v:.0f}" for v in (e[:-1] + e[1:]) / 2]
        return [str(v) for v in names]

    xl, yl = _labels(left, scores.shape[1]), _labels(right, scores.shape[0])
    lim = np.abs(scores).max()
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    im = ax.imshow(scores, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto", origin="lower")
    def _thin(labels, max_n=16):                           # 刻度太多時只標一部分
        step = max(1, int(np.ceil(len(labels) / max_n)))
        idx = list(range(0, len(labels), step))
        return idx, [labels[i] for i in idx]

    ax.set_xticks(*_thin(xl), rotation=45, fontsize=8)
    ax.set_yticks(*_thin(yl, 25), fontsize=8)
    f1, f2 = pair.split(" & ")
    ax.set(xlabel=f1, ylabel=f2, title=f"Interaction: {pair}")
    fig.colorbar(im, ax=ax, label="Score (log-odds)")
    fig.tight_layout()
    return fig


def plot_local(ebm, x_row, title="", top=10):
    """
    一筆資料的局部解釋：intercept + 各項分數 = 預測的 log-odds。
    回傳 (fig, 預測機率)
    """
    contrib = pd.Series(ebm.eval_terms(x_row)[0], index=ebm.term_names_)
    intercept = float(np.ravel(ebm.intercept_)[0])
    logit = intercept + contrib.sum()
    prob = 1 / (1 + np.exp(-logit))
    assert np.isclose(prob, ebm.predict_proba(x_row)[0, 1]), "分數加總應等於模型預測"

    order = contrib.abs().sort_values(ascending=False).index
    shown, rest = contrib[order[:top]], contrib[order[top:]].sum()
    labels = []
    for t in shown.index:
        if " & " in t:
            labels.append(t)
        else:
            labels.append(f"{t} = {x_row.iloc[0][t]}")
    if len(order) > top:
        shown = pd.concat([shown, pd.Series({"others": rest})])
        labels.append(f"{len(order) - top} other terms")
    fig, ax = plt.subplots(figsize=(7.5, 0.38 * len(shown) + 1.2))
    vals = shown.values[::-1]
    ax.barh(labels[::-1], vals, color=["#DD5143" if v > 0 else "#4C72B0" for v in vals])
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlabel("Contribution (log-odds)   red = pushes towards cancel")
    ax.set_title(f"{title}\nintercept {intercept:+.2f} + terms {contrib.sum():+.2f} "
                 f"= {logit:+.2f} log-odds → P(cancel) = {prob:.2f}", fontsize=10)
    ax.tick_params(axis="y", labelsize=8.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig, prob
