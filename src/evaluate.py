"""模型评估：统计指标 + 业务指标（top-K 的 lift / 捕获率）。

为什么同时看 ROC-AUC 和 PR-AUC？
--------------------------------
- ROC-AUC 衡量"排序能力"，对类别不平衡不敏感；正类只占 8% 时，它容易显得乐观；
- PR-AUC 只关心正类的精度与召回，能真实反映"高风险名单里到底有多少真风险"；
- 业务实际只运营 top 10%/20% 的订单，所以最终决策指标是 **precision@K / lift@K**，
  AUC 只是模型迭代期的快速筛子。

三个指标对应的业务语言：
    ROC-AUC  → "随机抽一单超时、一单正常，模型给超时单打高分的概率"
    PR-AUC   → "模型认为危险的单里，真正危险的比例（不设 K 时的整体水平）"
    lift@10% → "只处理最危险的 10% 订单，命中率是随机抽 10% 的几倍"
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
    log_loss, precision_recall_curve, precision_score, recall_score,
    roc_auc_score, roc_curve,
)

from .config import CFG
from .utils import save_fig, tr


# --------------------------------------------------------------------------- #
# 核心指标
# --------------------------------------------------------------------------- #
def ks_statistic(y_true: np.ndarray, y_score: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.max(tpr - fpr))


def topk_table(
    y_true: np.ndarray, y_score: np.ndarray, ratios: Iterable[float]
) -> pd.DataFrame:
    """按分数从高到低取 top-K%，计算命中率、召回率与 lift。

    lift = precision@K / 基准正样本率。lift=3 表示"名单里的风险密度是随机抽样的 3 倍"。
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    order = np.argsort(-y_score)
    y_sorted = y_true[order]
    cum_pos = np.cumsum(y_sorted)
    n = len(y_true)
    base = y_true.mean()
    rows = []
    for r in ratios:
        k = max(int(np.ceil(n * r)), 1)
        captured = int(cum_pos[k - 1])
        precision = captured / k
        recall = captured / max(int(y_true.sum()), 1)
        rows.append({
            "capacity": r,
            "k": k,
            "captured": captured,
            "precision": precision,
            "recall": recall,
            "lift": precision / base if base > 0 else np.nan,
            "threshold": float(y_score[order][k - 1]),
        })
    return pd.DataFrame(rows)


def calibration_table(y_true: np.ndarray, y_score: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    bins = pd.qcut(pd.Series(y_score).rank(method="first"), n_bins, labels=False)
    d = pd.DataFrame({"y": y_true, "p": y_score, "bin": bins})
    t = d.groupby("bin").agg(mean_pred=("p", "mean"), frac_pos=("y", "mean"),
                             n=("y", "size")).reset_index()
    return t


def compute_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    ratios: Iterable[float] | None = None,
    threshold: float = 0.5,
) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    ratios = list(ratios or CFG["business"]["capacity_ratios"])

    y_pred = (y_score >= threshold).astype(int)
    out: Dict[str, float] = {
        "n": int(len(y_true)),
        "n_pos": int(y_true.sum()),
        "base_rate": float(y_true.mean()),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "ks": ks_statistic(y_true, y_score),
        "brier": float(brier_score_loss(y_true, y_score)),
        "log_loss": float(log_loss(y_true, np.clip(y_score, 1e-6, 1 - 1e-6))),
        "acc@0.5": float(accuracy_score(y_true, y_pred)),
        "precision@0.5": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall@0.5": float(recall_score(y_true, y_pred, zero_division=0)),
    }
    for _, row in topk_table(y_true, y_score, ratios).iterrows():
        tag = f"{row['capacity']:.0%}"
        out[f"precision@{tag}"] = float(row["precision"])
        out[f"recall@{tag}"] = float(row["recall"])
        out[f"lift@{tag}"] = float(row["lift"])
    return out


# --------------------------------------------------------------------------- #
# 图表
# --------------------------------------------------------------------------- #
def plot_roc_pr(y_true, y_score, name: str = "model", tag: str = "") -> plt.Figure:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    prec, rec, _ = precision_recall_curve(y_true, y_score)
    auc = roc_auc_score(y_true, y_score)
    ap = average_precision_score(y_true, y_score)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(fpr, tpr, color="#C44E52", lw=2, label=f"AUC = {auc:.4f}")
    axes[0].plot([0, 1], [0, 1], "--", color="grey", lw=1, label=tr("随机猜", "Random"))
    axes[0].set_xlabel(tr("假正率 FPR", "FPR"))
    axes[0].set_ylabel(tr("真正率 TPR", "TPR"))
    axes[0].set_title(tr(f"ROC 曲线 · {name}", f"ROC · {name}"))
    axes[0].legend(loc="lower right")

    axes[1].plot(rec, prec, color="#4C72B0", lw=2, label=f"PR-AUC = {ap:.4f}")
    axes[1].axhline(y_true.mean(), ls="--", color="grey", lw=1,
                    label=tr(f"基准={y_true.mean():.2%}", f"base={y_true.mean():.2%}"))
    axes[1].set_xlabel(tr("召回率 Recall", "Recall"))
    axes[1].set_ylabel(tr("精确率 Precision", "Precision"))
    axes[1].set_title(tr(f"PR 曲线 · {name}", f"PR · {name}"))
    axes[1].legend(loc="upper right")
    plt.tight_layout()
    save_fig(fig, f"roc_pr_{tag or name}")
    return fig


def plot_lift(y_true, y_score, name: str = "model", tag: str = "") -> pd.DataFrame:
    """累计捕获曲线 + lift 柱状图（业务方最关心的一张图）。"""
    y_true = np.asarray(y_true)
    order = np.argsort(-np.asarray(y_score))
    y_sorted = y_true[order]
    n = len(y_true)
    frac = np.arange(1, n + 1) / n
    capture = np.cumsum(y_sorted) / y_true.sum()
    lift = capture / frac

    tab = topk_table(y_true, y_score, CFG["business"]["capacity_ratios"])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(frac * 100, capture * 100, color="#55A868", lw=2,
                 label=tr("模型", "Model"))
    axes[0].plot([0, 100], [0, 100], "--", color="grey", lw=1,
                 label=tr("随机", "Random"))
    axes[0].set_xlabel(tr("按分数从高到低处理的订单占比 %", "Population targeted %"))
    axes[0].set_ylabel(tr("捕获的超时取消占比 %", "Captured cancels %"))
    axes[0].set_title(tr(f"累计捕获曲线 · {name}", f"Cumulative gains · {name}"))
    axes[0].legend(loc="lower right")

    labels = [f"top {r:.0%}" for r in tab["capacity"]]
    axes[1].bar(labels, tab["lift"], color="#DD8452")
    for i, v in enumerate(tab["lift"]):
        axes[1].text(i, v + 0.05, f"{v:.2f}x", ha="center", fontsize=9)
    axes[1].axhline(1, ls="--", color="grey", lw=1)
    axes[1].set_ylabel(tr("lift（相对随机）", "Lift"))
    axes[1].set_title(tr("不同运营容量下的 lift", "Lift at capacity"))
    plt.tight_layout()
    save_fig(fig, f"lift_{tag or name}")
    return tab


def plot_calibration(y_true, y_score, name: str = "model", tag: str = "") -> plt.Figure:
    t = calibration_table(y_true, y_score)
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, t["mean_pred"].max()], [0, t["mean_pred"].max()], "--", color="grey")
    ax.plot(t["mean_pred"], t["frac_pos"], "o-", color="#8172B3")
    ax.set_xlabel(tr("预测取消概率", "Predicted"))
    ax.set_ylabel(tr("实际取消率", "Observed"))
    ax.set_title(tr(f"校准曲线 · {name}", f"Calibration · {name}"))
    save_fig(fig, f"calibration_{tag or name}")
    return fig


def plot_model_comparison(
    curves: Dict[str, Tuple[np.ndarray, np.ndarray]]
) -> plt.Figure:
    """多模型 ROC / PR 叠加，用于模型选型。"""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860", "#333333"]
    for (name, (y, p)), c in zip(curves.items(), colors):
        fpr, tpr, _ = roc_curve(y, p)
        prec, rec, _ = precision_recall_curve(y, p)
        axes[0].plot(fpr, tpr, lw=1.8, color=c,
                     label=f"{name} ({roc_auc_score(y, p):.3f})")
        axes[1].plot(rec, prec, lw=1.8, color=c,
                     label=f"{name} ({average_precision_score(y, p):.3f})")
    axes[0].plot([0, 1], [0, 1], "--", color="grey", lw=1)
    axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR")
    axes[0].set_title(tr("ROC 曲线对比（括号内 AUC）", "ROC comparison"))
    axes[0].legend(fontsize=8, loc="lower right")
    axes[1].set_xlabel(tr("召回率", "Recall")); axes[1].set_ylabel(tr("精确率", "Precision"))
    axes[1].set_title(tr("PR 曲线对比（括号内 PR-AUC）", "PR comparison"))
    axes[1].legend(fontsize=8, loc="upper right")
    plt.tight_layout()
    save_fig(fig, "model_comparison_curves")
    return fig


def confusion_summary(y_true, y_score, threshold: float) -> pd.DataFrame:
    y_pred = (np.asarray(y_score) >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    return pd.DataFrame(cm, index=["实际:按时", "实际:超时"], columns=["预测:按时", "预测:超时"])


def metrics_table(metrics_by_model: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    cols = ["roc_auc", "pr_auc", "ks", "brier", "precision@10%", "recall@10%", "lift@10%"]
    rows = []
    for name, m in metrics_by_model.items():
        rows.append({"model": name, **{c: m.get(c, np.nan) for c in cols}})
    return pd.DataFrame(rows).sort_values("pr_auc", ascending=False)
