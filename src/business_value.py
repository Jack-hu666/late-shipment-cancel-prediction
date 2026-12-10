"""业务价值测算：把"模型分数"翻译成"少取消多少单、挽回多少 GMV"。

口径说明（业务方必问，先写清楚）
------------------------------
运营约束：人工/触达资源有限，每月只能重点处理 top K% 的待发货订单。
基线：现状的固定规则模块没有风险排序能力，等价于在待处理池里随机挑（或按下单时间先后），
      命中率 = 全站平均超时取消率。
模型：同样处理 top K%，但名单按预测概率排序。

收益公式（逐层可追溯）：
    名单内订单数        = 月订单量 × K
    名单内超时取消数    = 名单内订单数 × precision@K
    被提醒后挽回的取消  = 名单内超时取消数 × 提醒有效率（默认 30%，做敏感性分析）
    挽回 GMV           = 挽回取消数 × 单均 GMV
    平台佣金增量        = 挽回 GMV × 佣金率
    触达成本           = 名单内订单数 × 单次提醒成本
    净收益             = 佣金增量 − 触达成本

保守起见：
- 只把"平台佣金"算作收益，卖家保证金减免单列（它不是平台收入）；
- 提醒有效率取 30%，并在 10%~50% 区间做敏感性分析；
- 用 test 集（含 618 大促）实际观测的 precision@K，而不是用模型预测值反推。
"""
from __future__ import annotations

import json
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .config import CFG, get_path
from .evaluate import topk_table
from .utils import dump_json, save_fig, setup_plot_style, tr

setup_plot_style()


def load_predictions() -> pd.DataFrame:
    return pd.read_csv(get_path("processed") / "test_predictions.csv", parse_dates=["paid_at"])


def strategy_scores(df: pd.DataFrame, score_col: str = "y_score") -> Dict[str, np.ndarray]:
    """策略集合：模型 vs 三种"固定规则"。

    必须有规则基线，否则无法证明"上模型"比"拍脑袋规则"更好——这是业务方最关心的问题。
    """
    rate = df["seller_cancel_rate_90d"].fillna(df["seller_cancel_rate_90d"].median()).to_numpy()
    backlog = df["seller_open_backlog"].fillna(0).to_numpy()
    return {
        "模型（LightGBM）": df[score_col].to_numpy(),
        "规则：卖家历史取消率": rate,
        "规则：在手积压单量": backlog,
        "规则：两者排名平均": 0.5 * rankdata(rate) + 0.5 * rankdata(backlog),
        "随机（现状）": np.random.default_rng(CFG["project"]["seed"]).random(len(df)),
    }


def compare_strategies(df: pd.DataFrame) -> pd.DataFrame:
    ratios = CFG["business"]["capacity_ratios"]
    rows = []
    for name, score in strategy_scores(df).items():
        t = topk_table(df["y_true"].to_numpy(), np.asarray(score), ratios)
        t.insert(0, "strategy", name)
        rows.append(t)
    return pd.concat(rows, ignore_index=True)


def compute_value(
    precisions: Dict[float, float],
    base_rate: float,
    avg_gmv: float,
    monthly_orders: float,
) -> pd.DataFrame:
    b = CFG["business"]
    effect = b["intervention_effectiveness"]
    rows: List[dict] = []
    for ratio, prec in precisions.items():
        targeted = monthly_orders * ratio
        hits_model = targeted * prec
        hits_random = targeted * base_rate
        avoided = hits_model * effect                     # 绝对收益（现状=随机提醒）
        avoided_incremental = (hits_model - hits_random) * effect   # 相对现状的增量
        gmv_saved = avoided * avg_gmv
        gmv_incremental = avoided_incremental * avg_gmv
        commission = gmv_saved * b["take_rate"]
        cost = targeted * b["reminder_cost"]
        rows.append({
            "capacity": ratio,
            "targeted_per_month": targeted,
            "precision": prec,
            "lift": prec / base_rate if base_rate else np.nan,
            "cancels_hit_per_month": hits_model,
            "cancels_avoided_per_month": avoided,
            "gmv_saved_per_month": gmv_saved,
            "gmv_saved_per_year": gmv_saved * 12,
            "gmv_incremental_vs_random_per_year": gmv_incremental * 12,
            "commission_saved_per_year": commission * 12,
            "reminder_cost_per_year": cost * 12,
            "net_contribution_per_year": (commission - cost) * 12,
            "seller_deposit_waived_per_year": avoided * b["deposit_penalty"] * 12,
            "roi_multiple": (commission * 12) / max(cost * 12, 1e-9),
        })
    return pd.DataFrame(rows)


def sensitivity(
    precisions: Dict[float, float], base_rate: float, avg_gmv: float, monthly_orders: float
) -> pd.DataFrame:
    rows = []
    for eff in CFG["business"]["sensitivity_effectiveness"]:
        for ratio, prec in precisions.items():
            avoided = monthly_orders * ratio * prec * eff
            rows.append({
                "effectiveness": eff,
                "capacity": ratio,
                "cancels_avoided_per_month": avoided,
                "gmv_saved_per_year": avoided * avg_gmv * 12,
            })
    return pd.DataFrame(rows)


def main() -> Dict[str, object]:
    df = load_predictions()
    b = CFG["business"]
    base_rate = float(df["y_true"].mean())
    avg_gmv = b.get("avg_gmv") or float(df["gmv"].mean())
    monthly_orders = float(b["monthly_orders"])
    test_months = (df["paid_at"].max() - df["paid_at"].min()).days / 30.44

    print(f"test 样本 {len(df):,} 单 / 约 {test_months:.1f} 个月，"
          f"月均 {len(df) / test_months:,.0f} 单（业务基数 {monthly_orders:,.0f}）")
    print(f"实际超时取消率 {base_rate:.2%}，单均 GMV ¥{avg_gmv:.0f}")

    # ---- 1. 策略对比 ----
    comp = compare_strategies(df)
    comp.to_csv(get_path("reports") / "strategy_comparison.csv", index=False)

    model_top = comp[comp["strategy"] == "模型（LightGBM）"].set_index("capacity")
    precisions = model_top["precision"].to_dict()

    print("\n=== 不同运营容量下的策略对比（precision / lift）===")
    pivot = comp.pivot_table(index="strategy", columns="capacity",
                             values=["precision", "lift"])
    print(pivot.round(4).to_string())

    # ---- 2. 业务价值 ----
    value = compute_value(precisions, base_rate, avg_gmv, monthly_orders)
    value.to_csv(get_path("reports") / "business_value.csv", index=False)
    print("\n=== 模型价值测算（提醒有效率 "
          f"{b['intervention_effectiveness']:.0%}）===")
    show = value[["capacity", "targeted_per_month", "precision", "lift",
                  "cancels_avoided_per_month", "gmv_saved_per_month",
                  "gmv_saved_per_year", "commission_saved_per_year",
                  "net_contribution_per_year", "roi_multiple"]]
    print(show.round(2).to_string(index=False))

    # ---- 3. 敏感性 ----
    sens = sensitivity(precisions, base_rate, avg_gmv, monthly_orders)
    sens.to_csv(get_path("reports") / "sensitivity.csv", index=False)

    # 盈亏平衡的有效率：佣金 = 成本
    k = 0.10
    targeted = monthly_orders * k
    be_eff = (targeted * b["reminder_cost"]) / max(
        targeted * precisions[k] * avg_gmv * b["take_rate"], 1e-9)
    print(f"\ntop10% 策略的盈亏平衡有效率：{be_eff:.4%}（远低于假设的 "
          f"{b['intervention_effectiveness']:.0%}）")

    # ---- 4. 图 ----
    _plot_value(value)
    _plot_sensitivity(sens)

    out = {
        "test_months": test_months,
        "test_monthly_orders": len(df) / test_months,
        "base_rate": base_rate,
        "avg_gmv": avg_gmv,
        "monthly_orders_assumption": monthly_orders,
        "intervention_effectiveness": b["intervention_effectiveness"],
        "breakeven_effectiveness": float(be_eff),
        "value_table": value.to_dict(orient="records"),
        "strategy_comparison": comp.to_dict(orient="records"),
        "sensitivity": sens.to_dict(orient="records"),
    }
    dump_json(out, "business_value")
    return out


def _plot_value(value: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    labels = [f"top {r:.0%}" for r in value["capacity"]]
    x = np.arange(len(labels))

    axes[0].bar(x - 0.2, value["cancels_avoided_per_month"], width=0.4,
                color="#4C72B0", label=tr("挽回取消（单/月）", "Cancels avoided/mo"))
    axes[0].bar(x + 0.2, value["cancels_hit_per_month"], width=0.4,
                color="#B9CFE4", label=tr("名单内取消（单/月）", "Cancels in list/mo"))
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels)
    axes[0].set_ylabel(tr("订单数", "orders"))
    axes[0].set_title(tr("每月可挽回的超时取消", "Cancels avoided per month"))
    axes[0].legend(fontsize=8)

    axes[1].bar(x, value["gmv_saved_per_year"] / 10000, color="#55A868")
    for i, v in enumerate(value["gmv_saved_per_year"] / 10000):
        axes[1].text(i, v + 0.1, f"¥{v:.1f}万", ha="center", fontsize=9)
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels)
    axes[1].set_ylabel(tr("年化挽回 GMV（万元）", "GMV saved / year (10k CNY)"))
    axes[1].set_title(tr("不同运营容量下的年化 GMV 挽回", "Annual GMV saved"))
    plt.tight_layout()
    save_fig(fig, "08_business_value")


def _plot_sensitivity(sens: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 4))
    for ratio, g in sens.groupby("capacity"):
        ax.plot(g["effectiveness"] * 100, g["gmv_saved_per_year"] / 10000,
                marker="o", label=f"top {ratio:.0%}")
    ax.set_xlabel(tr("提醒有效率（相对降低取消率）%", "Effectiveness %"))
    ax.set_ylabel(tr("年化挽回 GMV（万元）", "GMV saved/year (10k CNY)"))
    ax.set_title(tr("敏感性：结论对'提醒有效率'是否脆弱？",
                    "Sensitivity to intervention effectiveness"))
    ax.legend()
    plt.tight_layout()
    save_fig(fig, "09_sensitivity")


if __name__ == "__main__":
    main()
