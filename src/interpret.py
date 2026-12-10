"""可解释性：特征重要性 + SHAP。

为什么两个都要？
----------------
- **分裂增益重要性**（gain）：训练过程的内生指标，回答"模型用哪些特征切分得最多"，
  但它对高基数特征有偏好，且不区分正负方向。
- **SHAP**：基于 Shapley 值，回答"这笔订单的预测概率，被每个特征向上/向下推了多少"，
  有方向、可加、可到单条样本——运营能看懂"这单为什么被判高风险"。
  对卖家/客服来说，这是从"模型说危险"到"我该提醒他什么"的关键。

实现说明
--------
LightGBM 的 `Booster.predict(pred_contrib=True)` 直接输出 TreeSHAP 值（log-odds 空间），
比通用 TreeExplainer 更稳、更快，也不会因为 pandas category dtype 与内部校验冲突而报错。
最后一列是基准值（base value），这里只取特征贡献。

业务使用方式：
1. 全局：找出可干预的抓手（如"积压单量"→ 提示卖家错峰发货）；
2. 单条：在待处理列表里给出风险原因（"你还有 5 单未发，且历史取消率偏高"）。
"""
from __future__ import annotations

from typing import Dict, List

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from .config import get_path
from .features import CATEGORICAL_FEATURES
from .utils import dump_json, save_fig, setup_plot_style, tr

setup_plot_style()


def _load():
    bundle = joblib.load(get_path("models") / "final_models.joblib")
    matrix = joblib.load(get_path("models") / "test_matrix.joblib")
    return bundle, matrix


def _numeric_frame(X: pd.DataFrame) -> pd.DataFrame:
    """把类别列转成整型 code，仅用于绘图的颜色映射。"""
    out = X.copy()
    for c in CATEGORICAL_FEATURES:
        if c in out.columns:
            out[c] = out[c].cat.codes.astype(float) if hasattr(out[c], "cat") else \
                pd.factorize(out[c])[0].astype(float)
    return out


def _contrib(model, X: pd.DataFrame) -> np.ndarray:
    """LightGBM 原生 TreeSHAP：返回 (n, n_features)，去掉最后的 base value 列。"""
    c = model.booster_.predict(X, pred_contrib=True)
    return np.asarray(c)[:, :-1]


def compute_shap(model, X: pd.DataFrame, n_sample: int = 3000, seed: int = 42):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(n_sample, len(X)), replace=False)
    Xs = X.iloc[idx].copy()
    sv = _contrib(model, Xs)
    return Xs, sv, idx


def run(n_sample: int = 3000) -> Dict[str, object]:
    bundle, matrix = _load()
    model = bundle["models"]["LightGBM"]     # 树模型做解释（最终模型通常是它）
    X_test, y_test = matrix["X_test"], matrix["y_test"]

    print(f"对 test 抽样 {n_sample} 条做 SHAP 解释……")
    Xs, sv, idx = compute_shap(model, X_test, n_sample=n_sample)
    Xn = _numeric_frame(Xs)                  # 绘图用（类别显示为 code）

    # ---- 1. 重要性表 ----
    booster = model.booster_
    gain = pd.DataFrame({
        "feature": booster.feature_name(),
        "gain": booster.feature_importance(importance_type="gain"),
        "split": booster.feature_importance(importance_type="split"),
    })
    mean_abs = np.abs(sv).mean(axis=0)
    shap_imp = pd.DataFrame({"feature": Xs.columns, "mean_abs_shap": mean_abs})
    imp = gain.merge(shap_imp, on="feature").sort_values("gain", ascending=False)
    imp["gain_share"] = imp["gain"] / imp["gain"].sum()
    imp.to_csv(get_path("reports") / "feature_importance.csv", index=False)
    print("\n=== 特征重要性 Top15（gain）===")
    print(imp.head(15)[["feature", "gain_share", "mean_abs_shap"]].to_string(index=False))

    # ---- 2. 全局图 ----
    _plot_bar(shap_imp)
    _plot_beeswarm(sv, Xn)

    # ---- 3. 依赖图：Top3 特征的边际效应 ----
    top3 = shap_imp.sort_values("mean_abs_shap", ascending=False)["feature"].head(3).tolist()
    _plot_dependence(sv, Xn, top3)

    # ---- 4. 单条解释：最高风险 & 最低风险各一单 ----
    scores = model.predict_proba(X_test)[:, 1]
    high_i = int(np.argmax(scores))
    low_i = int(np.argmin(scores))
    local = {}
    for tag, i in [("高风险", high_i), ("低风险", low_i)]:
        Xi = X_test.iloc[[i]]
        svi = _contrib(model, Xi)[0]
        Xi_disp = Xi.copy()
        for c in CATEGORICAL_FEATURES:
            if c in Xi_disp.columns:
                Xi_disp[c] = Xi_disp[c].astype(str)
        local[tag] = _local_explanation(Xi_disp.iloc[0], svi, float(scores[i]), tag)

    # ---- 5. 汇总 ----
    out = {
        "top_features_gain": imp.head(10)[["feature", "gain_share"]].to_dict(orient="records"),
        "top_features_shap": shap_imp.sort_values("mean_abs_shap", ascending=False)
                             .head(10).to_dict(orient="records"),
        "top3_for_action": top3,
        "local_examples": local,
        "shap_sample_size": int(len(Xs)),
        "mean_pred": float(scores.mean()),
        "observed_rate": float(np.mean(y_test)),
    }
    dump_json(out, "interpretability")
    return out


# --------------------------------------------------------------------------- #
# 图
# --------------------------------------------------------------------------- #
def _plot_bar(shap_imp: pd.DataFrame) -> None:
    top = shap_imp.sort_values("mean_abs_shap", ascending=False).head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.barh(top["feature"], top["mean_abs_shap"], color="#4C72B0")
    ax.set_xlabel(tr("平均 |SHAP|（对预测 log-odds 的平均影响）", "mean |SHAP|"))
    ax.set_title(tr("SHAP 全局重要性 Top20", "Global SHAP importance"))
    plt.tight_layout()
    save_fig(fig, "10_shap_bar")


def _plot_beeswarm(sv: np.ndarray, Xn: pd.DataFrame) -> None:
    plt.figure(figsize=(8.5, 6))
    shap.summary_plot(sv, Xn, max_display=15, show=False, plot_size=None)
    fig = plt.gcf()
    fig.suptitle(tr("SHAP 蜂群图：特征取值高低对风险的方向性影响（类别特征显示为 code）",
                    "SHAP beeswarm"), fontsize=12)
    plt.tight_layout()
    save_fig(fig, "11_shap_beeswarm")


def _plot_dependence(sv: np.ndarray, Xn: pd.DataFrame, features: List[str], n: int = 1200) -> None:
    fig, axes = plt.subplots(1, len(features), figsize=(5 * len(features), 3.8))
    if len(features) == 1:
        axes = [axes]
    for ax, f in zip(axes, features):
        j = list(Xn.columns).index(f)
        ax.scatter(Xn[f].to_numpy()[:n], sv[:n, j], s=6, alpha=0.35, color="#DD8452")
        ax.axhline(0, color="grey", lw=1, ls="--")
        ax.set_xlabel(f)
        ax.set_ylabel(tr("SHAP 值", "SHAP"))
        ax.set_title(tr(f"{f} 的边际效应", f"SHAP dependence: {f}"))
    plt.tight_layout()
    save_fig(fig, "12_shap_dependence")


def _local_explanation(row: pd.Series, sv: np.ndarray, score: float, tag: str) -> Dict[str, object]:
    s = pd.DataFrame({"feature": row.index, "value": row.values, "shap": sv})
    s["abs"] = s["shap"].abs()
    s = s.sort_values("abs", ascending=False).head(8).sort_values("shap")

    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    colors = ["#C44E52" if v > 0 else "#4C72B0" for v in s["shap"]]
    ax.barh(s["feature"] + " = " + s["value"].astype(str), s["shap"], color=colors)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel(tr("SHAP 值（>0 推高取消风险）", "SHAP (>0 raises risk)"))
    ax.set_title(tr(f"{tag}订单的单条解释（预测概率 {score:.1%}）",
                    f"Local explanation ({tag}, p={score:.1%})"))
    plt.tight_layout()
    save_fig(fig, f"13_local_{'high' if tag == '高风险' else 'low'}")

    return {
        "predicted_probability": score,
        "top_drivers": s.sort_values("abs", ascending=False)
                       .head(5)[["feature", "value", "shap"]].to_dict(orient="records"),
    }


if __name__ == "__main__":
    run()
