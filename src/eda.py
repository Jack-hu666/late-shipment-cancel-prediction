"""探索性数据分析：先建立"业务直觉"，再决定特征与模型。

EDA 在这里不是画图交差，而是回答四个具体问题：
    1. 目标变量长什么样？正样本比例、时间上是否稳定？（决定评估指标与切分方式）
    2. 哪些字段缺失/脏？缺失本身是否携带信息？（决定填充策略）
    3. 哪些变量与"超时取消"有明显的单调关系？（验证特征假设，指导特征构造）
    4. 业务规则（大促、时限）在数据中是否可见？（确认数据与口径一致）

所有图保存到 reports/figures/，关键数字落盘到 reports/eda_summary.json。
"""
from __future__ import annotations

import json
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import get_path
from .data import load_raw, load_splits, load_summary
from .target import LABEL_COL
from .utils import save_fig, setup_plot_style, timer, tr

setup_plot_style()


def _monthly_table(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["month"] = d["paid_at"].dt.to_period("M").astype(str)
    t = d.groupby("month").agg(orders=("order_id", "count"),
                               cancels=(LABEL_COL, "sum"),
                               cancel_rate=(LABEL_COL, "mean"),
                               gmv=("gmv", "sum"))
    return t.reset_index()


def _fig_monthly(df: pd.DataFrame) -> pd.DataFrame:
    t = _monthly_table(df)
    fig, ax1 = plt.subplots(figsize=(10, 4.2))
    ax1.bar(t["month"], t["orders"], color="#B9CFE4", label=tr("订单量", "Orders"))
    ax1.set_ylabel(tr("订单量（单）", "Orders"))
    ax1.tick_params(axis="x", rotation=45)
    ax2 = ax1.twinx()
    ax2.plot(t["month"], t["cancel_rate"] * 100, color="#C44E52", marker="o",
             lw=2, label=tr("超时取消率", "Timeout cancel rate"))
    ax2.set_ylabel(tr("超时取消率（%）", "Cancel rate (%)"))
    ax2.grid(False)
    ax1.set_title(tr("月度订单量与超时取消率：订单量随大促波动，取消率相对稳定",
                     "Monthly volume and timeout-cancel rate"))
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left")
    save_fig(fig, "01_monthly_volume_rate")
    return t


def _fig_status_funnel(raw: pd.DataFrame) -> pd.DataFrame:
    order = ["shipped", "canceled_by_timeout", "canceled_by_buyer",
             "canceled_by_seller", "payment_failed", "awaiting_resolution"]
    label_map = {
        "shipped": "按时发货 / 全量",
        "canceled_by_timeout": "超时未发货取消（正样本）",
        "canceled_by_buyer": "买家主动取消（剔除）",
        "canceled_by_seller": "卖家主动取消（剔除）",
        "payment_failed": "支付失败（剔除）",
        "awaiting_resolution": "结果未落定（删失，剔除）",
    }
    cnt = raw["order_status"].value_counts().reindex(order).fillna(0)
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    colors = ["#55A868", "#C44E52", "#B0B0B0", "#B0B0B0", "#B0B0B0", "#B0B0B0"]
    bars = ax.barh([label_map.get(i, i) for i in cnt.index][::-1], cnt.values[::-1],
                   color=colors[::-1])
    for b, v in zip(bars, cnt.values[::-1]):
        ax.text(v + cnt.max() * 0.01, b.get_y() + b.get_height() / 2,
                f"{int(v):,} ({v / len(raw):.2%})", va="center", fontsize=9)
    ax.set_xlabel(tr("订单数", "Orders"))
    ax.set_title(tr("样本构成与剔除逻辑：只有红色是我们要预测的", "Sample composition"))
    save_fig(fig, "02_status_funnel")
    return cnt.reset_index().rename(columns={"index": "status", "order_status": "n"})


def _fig_hour_weekday(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["hour"] = d["paid_at"].dt.hour
    d["weekday"] = d["paid_at"].dt.dayofweek
    pivot = d.pivot_table(index="weekday", columns="hour", values=LABEL_COL, aggfunc="mean")
    fig, axes = plt.subplots(1, 2, figsize=(14, 3.8), gridspec_kw={"width_ratios": [1.15, 1]})
    sns.heatmap(pivot * 100, cmap="Reds", ax=axes[0], cbar_kws={"label": tr("取消率 %", "rate %")})
    axes[0].set_yticklabels(["周一", "周二", "周三", "周四", "周五", "周六", "周日"], rotation=0)
    axes[0].set_xlabel(tr("下单小时", "Hour"))
    axes[0].set_ylabel("")
    axes[0].set_title(tr("取消率热力图：深夜下单明显更危险", "Cancel rate by hour/weekday"))

    by_hour = d.groupby("hour")[LABEL_COL].agg(["mean", "count"])
    axes[1].bar(by_hour.index, by_hour["mean"] * 100, color="#4C72B0")
    axes[1].set_xlabel(tr("下单小时", "Hour"))
    axes[1].set_ylabel(tr("超时取消率 %", "rate %"))
    axes[1].set_title(tr("按小时汇总：22 点后下单风险翻倍", "Cancel rate by hour"))
    plt.tight_layout()
    save_fig(fig, "03_hour_weekday_rate")
    return by_hour.reset_index()


def _fig_backlog(df: pd.DataFrame) -> pd.DataFrame:
    """积压量与取消率的关系——本项目的核心业务假设。"""
    d = df.copy()
    # 本数据单量较分散，积压大多为 0/1，按 0/1/2/3+ 分箱比细粒度分箱更稳定
    d["backlog_bin"] = pd.cut(d["seller_open_backlog"], [-1, 0, 1, 2, 1e9],
                              labels=["0", "1", "2", "3+"])
    t = d.groupby("backlog_bin", observed=True)[LABEL_COL].agg(["mean", "count"]).reset_index()

    d["hist_rate_bin"] = pd.qcut(d["seller_cancel_rate_90d"], 10, duplicates="drop")
    t2 = d.groupby("hist_rate_bin", observed=True)[LABEL_COL].mean().reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(t["backlog_bin"].astype(str), t["mean"] * 100, color="#DD8452")
    for i, (m, c) in enumerate(zip(t["mean"], t["count"])):
        axes[0].text(i, m * 100 + 0.2, f"n={int(c)}", ha="center", fontsize=8)
    axes[0].set_xlabel(tr("t0 时卖家在手积压单量", "Open backlog at t0"))
    axes[0].set_ylabel(tr("超时取消率 %", "rate %"))
    axes[0].set_title(tr("积压越多，超时取消率越高（单调）", "Backlog vs cancel rate"))

    axes[1].plot(range(1, len(t2) + 1), t2[LABEL_COL].to_numpy() * 100, marker="o", color="#C44E52")
    axes[1].set_xlabel(tr("卖家近 90 天取消率分位（1=最低）", "Seller hist. cancel-rate decile"))
    axes[1].set_ylabel(tr("本单超时取消率 %", "rate %"))
    axes[1].set_title(tr("历史取消率具备强延续性（最高分位约为最低的 4-6 倍）",
                         "Seller history vs current risk"))
    plt.tight_layout()
    save_fig(fig, "04_backlog_history")
    return t


def _fig_category(df: pd.DataFrame) -> pd.DataFrame:
    t = df.groupby("product_category")[LABEL_COL].agg(["mean", "count"]).reset_index()
    t = t[t["count"] >= 30].sort_values("mean", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    bars = ax.barh(t["product_category"][::-1], t["mean"][::-1] * 100, color="#8172B3")
    for b, (m, c) in zip(bars, zip(t["mean"][::-1], t["count"][::-1])):
        ax.text(m * 100 + 0.1, b.get_y() + b.get_height() / 2, f"n={int(c)}",
                va="center", fontsize=8)
    ax.set_xlabel(tr("超时取消率 %", "rate %"))
    ax.set_title(tr("品类差异：鉴定流程越复杂，超时风险越高", "Cancel rate by category"))
    save_fig(fig, "05_category_rate")
    return t


def _fig_missing(df: pd.DataFrame) -> pd.DataFrame:
    miss = df.isna().mean().sort_values(ascending=False)
    miss = miss[miss > 0].head(15)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.barh(miss.index[::-1], miss.values[::-1] * 100, color="#937860")
    ax.set_xlabel(tr("缺失率 %", "missing %"))
    ax.set_title(tr("缺失值 Top15：历史特征对新卖家天然缺失（信息本身有意义）",
                    "Missing rate"))
    save_fig(fig, "06_missing")
    return miss.reset_index().rename(columns={"index": "feature", 0: "missing_rate"})


def _fig_corr(df: pd.DataFrame) -> pd.DataFrame:
    from .features import NUMERIC_FEATURES
    cols = [c for c in NUMERIC_FEATURES if c in df.columns]
    corr = df[cols + [LABEL_COL]].corr()[LABEL_COL].drop(LABEL_COL)
    top = corr.abs().sort_values(ascending=False).head(18).index
    mat = df[list(top) + [LABEL_COL]].corr()
    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    sns.heatmap(mat, cmap="RdBu_r", center=0, annot=True, fmt=".2f",
                annot_kws={"size": 7}, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title(tr("数值特征相关性（含标签）", "Feature correlation"))
    save_fig(fig, "07_correlation")
    return corr.sort_values(key=lambda s: s.abs(), ascending=False).reset_index().rename(
        columns={"index": "feature", LABEL_COL: "corr_with_label"})


def run() -> Dict[str, object]:
    setup_plot_style()
    raw = load_raw()
    splits = load_splits()
    all_df = pd.concat(splits.values(), ignore_index=True)

    with timer("EDA 绘图"):
        monthly = _fig_monthly(all_df)
        status = _fig_status_funnel(raw)
        by_hour = _fig_hour_weekday(all_df)
        backlog = _fig_backlog(all_df)
        category = _fig_category(all_df)
        missing = _fig_missing(all_df)
        corr = _fig_corr(all_df)

    summary = {
        "n_orders_modeled": int(len(all_df)),
        "positive_rate": float(all_df[LABEL_COL].mean()),
        "avg_gmv": float(all_df["gmv"].mean()),
        "median_gmv": float(all_df["gmv"].median()),
        "positive_rate_by_split": {
            k: float(v[LABEL_COL].mean()) for k, v in splits.items()
        },
        "night_cancel_rate": float(all_df.loc[all_df["is_night"] == 1, LABEL_COL].mean()),
        "day_cancel_rate": float(all_df.loc[all_df["is_night"] == 0, LABEL_COL].mean()),
        "promo_cancel_rate": float(all_df.loc[all_df["is_promo"] == 1, LABEL_COL].mean()),
        "nonpromo_cancel_rate": float(all_df.loc[all_df["is_promo"] == 0, LABEL_COL].mean()),
        "backlog_zero_rate": float(all_df.loc[all_df["seller_open_backlog"] == 0, LABEL_COL].mean()),
        "backlog_high_rate": float(all_df.loc[all_df["seller_open_backlog"] >= 2, LABEL_COL].mean()),
        "backlog_high_n": int((all_df["seller_open_backlog"] >= 2).sum()),
        "backlog_one_rate": float(all_df.loc[all_df["seller_open_backlog"] == 1, LABEL_COL].mean()),
        "backlog_one_n": int((all_df["seller_open_backlog"] == 1).sum()),
        "monthly": monthly.to_dict(orient="records"),
        "by_category": category.to_dict(orient="records"),
        "missing_top": missing.to_dict(orient="records"),
        "corr_top": corr.head(20).to_dict(orient="records"),
    }
    with open(get_path("reports") / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)

    print(f"\n建模样本 {len(all_df):,} 单，超时取消率 {summary['positive_rate']:.2%}")
    print(f"夜间下单取消率 {summary['night_cancel_rate']:.2%} vs 白天 "
          f"{summary['day_cancel_rate']:.2%}")
    print(f"积压为 0 时取消率 {summary['backlog_zero_rate']:.2%} vs 积压≥2 时 "
          f"{summary['backlog_high_rate']:.2%}")
    print(f"平均客单价 ¥{summary['avg_gmv']:.0f}，中位数 ¥{summary['median_gmv']:.0f}")
    return summary


if __name__ == "__main__":
    run()
