"""目标变量构造、样本剔除与防泄漏审计。

这一步解决什么问题？
--------------------
"超时未发货取消" 不是数据里现成的一列，必须用业务规则从订单状态 + 时间戳推导出来。
推导过程中有三件事必须做对，否则模型指标会漂亮得毫无意义：

1. **正负样本定义**：只把"卖家在时限内没有交手给物流"的取消算作正样本；
   买家反悔取消、支付失败、卖家主动取消都不是卖家的履约问题，必须剔除。
2. **右删失**：数据集最后几天支付的订单，72h 窗口还没走完，结果未定。
   这类样本若被当成负样本，会系统性地低估风险（也等于偷看了未来）。
3. **防泄漏**：任何在 t0（支付时刻）之后才产生的字段，都不能进模型。
   这里用"禁入清单 + 自动化断言"把这条规则固化进代码，而不是靠人记住。
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .config import CFG

# 结果变量/未来信息：任何情况下都不能作为特征
FORBIDDEN_PATTERNS: List[str] = [
    "ship_confirmed", "order_status", "cancel_reason", "deadline_at",
    "_label", "_resolved_at", "_latency", "_ship_time",
]

LABEL_COL = "is_timeout_cancel"


def build_target(
    df: pd.DataFrame,
    observation_end: pd.Timestamp | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """构造二分类标签，并返回"样本剔除审计表"。

    Parameters
    ----------
    df : 原始订单表（一行一单）
    observation_end : 观测截止时间（数据快照日）。用于右删失判断。

    Returns
    -------
    df_labeled : 只保留可建模样本，附带 is_timeout_cancel / _resolved_at / _latency_h
    audit      : 每一步剔除多少单、为什么剔除
    """
    df = df.copy()
    if observation_end is None:
        observation_end = pd.Timestamp(CFG["project"]["end_date"]) + pd.Timedelta(days=1)

    grace = pd.Timedelta(hours=CFG["target"]["resolution_grace_hours"])
    # 结果"落定"的时间点：卖家最晚可发货的时刻 + 平台处理缓冲
    df["_resolved_at"] = df["deadline_at"] + grace

    # 实际发货时长（仅用于构造"历史卖家时效"这类 as-of 特征，绝不直接入模）
    df["_latency_h"] = (
        (df["ship_confirmed_at"] - df["paid_at"]).dt.total_seconds() / 3600.0
    )
    # 该订单"占用卖家精力"到何时：按时发出→揽收时刻；超时弃单→截止时刻（被平台取消）
    # 注意：这是历史订单的既成事实，在 t0 时刻已经发生，可合法用于计算"当前积压"；
    # 但它绝不能作为当前订单自身的特征（会被 assert_no_leakage 拦截）。
    df["_ship_t"] = df["ship_confirmed_at"].fillna(df["deadline_at"])

    n0 = len(df)
    audit_rows = []

    def _log(step: str, n: int, note: str):
        audit_rows.append({"步骤": step, "订单数": int(n), "占比": n / n0, "说明": note})

    _log("原始订单", n0, "全部支付成功的订单")

    # ---- 1. 剔除"非卖家履约问题"的取消 ----
    mask_buyer = df["order_status"] == "canceled_by_buyer"
    mask_seller = df["order_status"] == "canceled_by_seller"
    mask_pay = df["order_status"] == "payment_failed"
    df = df[~(mask_buyer | mask_seller | mask_pay)].copy()
    _log("剔除买家取消/卖家主动取消/支付失败", len(df),
         f"买家取消 {int(mask_buyer.sum())} 单、卖家主动取消 {int(mask_seller.sum())} 单、"
         f"支付失败 {int(mask_pay.sum())} 单——均非'超时未发货'口径")

    # ---- 2. 剔除右删失（最容易被忽略的一步）----
    censored = (df["order_status"] == "awaiting_resolution") | (
        (df["_resolved_at"] > observation_end) & (df["ship_confirmed_at"].isna())
    )
    df = df[~censored].copy()
    _log("剔除右删失样本", len(df),
         f"{int(censored.sum())} 单在观测截止前结果未落定（deadline+缓冲 > 快照日），不可标注")

    # ---- 3. 打标签 ----
    df[LABEL_COL] = (df["order_status"] == "canceled_by_timeout").astype(int)
    _log("建模样本", len(df), f"正样本 {int(df[LABEL_COL].sum())} 单，"
                               f"超时取消率 {df[LABEL_COL].mean():.2%}")

    # ---- 4. 一致性断言（把业务口径写死成校验）----
    assert df.loc[df[LABEL_COL] == 1, "ship_confirmed_at"].isna().all(), \
        "正样本不应有揽收记录"
    shipped = df.loc[df[LABEL_COL] == 0]
    assert shipped["ship_confirmed_at"].notna().all(), "负样本必须有揽收记录"
    assert (shipped["ship_confirmed_at"] <= shipped["deadline_at"]).all(), \
        "负样本必须是时限内发出"

    audit = pd.DataFrame(audit_rows)
    return df, audit


def assert_no_leakage(feature_cols: List[str]) -> None:
    """特征白名单审计：命中禁入名单直接报错，避免'手滑把结果列喂进模型'。"""
    bad = [
        c for c in feature_cols
        if any(p in c for p in FORBIDDEN_PATTERNS) or c.startswith("_")
    ]
    if bad:
        raise ValueError(
            "检测到疑似泄漏特征（结果变量或未来信息）：\n  "
            + "\n  ".join(bad)
            + "\n请确认这些字段在 t0 时刻是否可得。"
        )


def leakage_demo(df: pd.DataFrame) -> Dict[str, float]:
    """演示"泄漏长什么样"：把真实发货时长喂给逻辑回归，AUC 会飙到 0.99+。

    这不是模型厉害，而是作弊。放在报告里用于说明：AUC 异常高时第一反应应该是查泄漏，
    而不是庆祝。
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    sub = df[df["_latency_h"].notna() | (df[LABEL_COL] == 1)].copy()
    sub["_leaked_latency"] = sub["_latency_h"].fillna(24 * 30)  # 弃单视为极慢
    X = sub[["_leaked_latency"]].to_numpy()
    y = sub[LABEL_COL].to_numpy()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression().fit(sc.transform(Xtr), ytr)
    return {
        "leaky_auc": float(roc_auc_score(yte, clf.predict_proba(sc.transform(Xte))[:, 1])),
        "note": "仅用'真实发货时长'一个泄漏特征即可达到的 AUC",
    }
