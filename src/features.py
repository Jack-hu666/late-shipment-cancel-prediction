"""特征工程：所有特征都在 t0（支付时刻）可得。

三条设计原则
------------
1. **Point-in-Time（PIT）**：卖家/买家的历史统计，只使用"在该订单支付前已经出了结果"的
   历史单。普通 groupby().mean() 会把未来订单的标签平均进来，是这类项目最隐蔽的泄漏。
   实现方式：按卖家分组 → 对每笔订单用 searchsorted / 时间掩码取"之前"的子集。
2. **特征自带说明书**：每个特征登记在 FEATURE_DOC（组别、构造原因、预期作用），
   文档由此自动生成，保证"代码改了、文档跟着变"。
3. **冷启动有兜底**：新卖家/新买家没有历史，用贝叶斯平滑后的全局先验填充，
   同时保留 is_new 标记，让树模型自己决定信不信这个先验。

结果变量（ship_confirmed_at / _latency_h / order_status）只允许出现在"历史聚合"的分子分母里，
永远不允许作为当前行的特征——这一点由 target.assert_no_leakage() 强制校验。
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

DAY_NS = 86_400_000_000_000

# --------------------------------------------------------------------------- #
# 特征字典：name -> (组别, 为什么构造, 预期怎么起作用, 类型)
# --------------------------------------------------------------------------- #
FEATURE_DOC: "OrderedDict[str, Dict[str, str]]" = OrderedDict([
    # ---------------- 时间 ----------------
    ("order_hour", ("时间", "下单小时（0-23）",
                    "夜间下单卖家次日才处理，超时概率显著上升；同时刻画用户活跃时段", "num")),
    ("order_weekday", ("时间", "星期几（0=周一）",
                       "周末物流揽收少、卖家外出，发货更慢", "num")),
    ("is_weekend", ("时间", "是否周末下单", "周末下单的订单跨过两个非工作日，履约窗口被压缩", "num")),
    ("is_night", ("时间", "是否 22:00-06:59 下单", "夜间订单实际可操作时间少，是强风险信号", "num")),
    ("is_promo", ("时间", "是否处于大促活动期（618/双11 等）",
                  "大促单量暴涨导致卖家爆仓、物流拥堵；平台同时放宽时限，方向不确定，交给模型学", "num")),
    ("order_month", ("时间", "下单月份", "捕捉季节性（春节、毕业季、年末清仓）与整体风险漂移", "num")),
    ("deadline_hours", ("时间", "该单的发货时限（72/96/120 小时）",
                        "时限越长越宽松；也用于让模型区分大促/春节的特殊规则", "num")),
    ("deadline_is_weekend", ("时间", "发货截止日是否落在周末",
                             "截止日是周末意味着揽收点休息，最后时刻发货容易失败", "num")),
    ("seller_tenure_days", ("时间", "卖家入驻至今天数",
                            "新卖家不熟悉流程、打包慢；老卖家流程化程度高", "num")),
    ("listing_age_days", ("时间", "商品挂牌至成交天数",
                          "久挂未售的商品成交后卖家可能已不关注，响应更慢", "num")),

    # ---------------- 订单 ----------------
    ("log_gmv", ("订单", "订单金额取对数",
                 "高客单商品需要更仔细的鉴定与保价打包，处理更慢；对数化压缩长尾", "num")),
    ("quantity", ("订单", "订单件数", "多件订单打包耗时更长，超时风险上升", "num")),
    ("freight_ratio", ("订单", "运费 / 商品价格",
                       "低价商品运费占比高，卖家利润薄、履约意愿低", "num")),
    ("installments", ("订单", "分期期数（1 表示不分期）",
                      "分期订单买家决策更谨慎，卖家也可能更重视，弱信号", "num")),
    ("is_installment", ("订单", "是否使用分期",
                        "分期用户客单价高、退款成本高，卖家更愿意优先处理", "num")),
    ("same_state", ("订单", "买卖双方是否同省",
                    "同省物流时效快、揽收更频繁，间接反映履约难度", "num")),
    ("price_band", ("订单", "价格带分箱（<200 / 200-500 / 500-1500 / 1500-3000 / >3000）",
                    "价格带与品类、鉴定流程强相关，分箱后可解释性更好", "cat")),
    ("product_category", ("订单", "商品品类", "不同品类的鉴定/打包流程差异巨大（奢侈品 vs 美妆）", "cat")),
    ("item_condition", ("订单", "成色（全新/95新/90新/80新）",
                        "二手成色差的商品需要更多沟通与拍照确认，发货更慢", "cat")),
    ("payment_method", ("订单", "支付方式", "不同支付方式的订单风控等级不同，弱信号", "cat")),

    # ---------------- 卖家历史（PIT） ----------------
    ("seller_orders_7d", ("卖家历史", "卖家近 7 天订单量",
                          "短期单量激增是爆仓的前兆，与积压一起构成'忙不过来'的信号", "num")),
    ("seller_orders_30d", ("卖家历史", "卖家近 30 天订单量", "刻画卖家当前业务体量", "num")),
    ("seller_orders_90d", ("卖家历史", "卖家近 90 天订单量", "平滑后的业务体量，抗短期波动", "num")),
    ("seller_orders_all", ("卖家历史", "卖家历史累计订单数",
                           "老卖家样本多、统计更可信；也是冷启动判断依据", "num")),
    ("seller_open_backlog", ("卖家历史", "t0 时该卖家仍未发出的历史订单数（既成事实，合法）",
                             "积压代表产能被占满，是高单量卖家最接近'实时状态'的变量；单量分散时信号会变弱", "num")),
    ("seller_cancel_rate_90d", ("卖家历史", "近 90 天已落定订单的超时取消率（贝叶斯平滑）",
                                "卖家履约能力的直接画像；平滑避免小样本卖家比率剧烈跳动", "num")),
    ("seller_cancel_rate_all", ("卖家历史", "历史全量超时取消率（贝叶斯平滑）",
                                "长期稳定性，与 90 天版本互补（近期恶化 vs 一贯如此）", "num")),
    ("seller_cancel_cnt_90d", ("卖家历史", "近 90 天超时取消单数",
                               "区分'0/10'与'0/2'：绝对次数比比率更能反映真实风险暴露", "num")),
    ("seller_recent_cancel_7d", ("卖家历史", "近 7 天超时取消单数",
                                 "最近一次翻车往往意味着当前正处于问题期（账号异常、被处罚）", "num")),
    ("seller_avg_ship_hours_90d", ("卖家历史", "近 90 天平均发货时长（小时）",
                                "比取消率更连续、更早反映履约恶化；取消率是它的截断版本", "num")),
    ("seller_p90_ship_hours_90d", ("卖家历史", "近 90 天发货时长 P90",
                                "均值会被偶尔的极快订单稀释，P90 更能刻画尾部风险", "num")),
    ("seller_avg_ship_hours_all", ("卖家历史", "历史平均发货时长",
                                "长期基线，用于和 90 天版本对比识别'近期变慢'", "num")),
    ("seller_gmv_90d", ("卖家历史", "近 90 天成交 GMV",
                        "大卖家有更强的履约动机与资源，但绝对值也代表单量压力", "num")),
    ("seller_days_since_last_order", ("卖家历史", "距离上一笔订单的天数",
                                      "长期不活跃的卖家突然出单，响应速度慢、账号可能已被降权", "num")),
    ("seller_is_new", ("卖家历史", "t0 时是否没有任何已落定历史订单",
                       "冷启动标记：让模型知道该行的历史特征来自先验而非真实观测", "num")),
    ("seller_rating", ("卖家历史", "卖家当前评分（5 分制）", "平台已有信誉体系，是被扣分/投诉的直接结果", "num")),
    ("seller_level", ("卖家历史", "卖家等级（金牌/银牌/普通）", "等级与平台资源、履约要求挂钩", "cat")),
    ("seller_type", ("卖家历史", "卖家类型（专业/兼职/高风险倒卖）",
                     "专业卖家有固定打包流程，兼职个人响应不稳定", "cat")),

    # ---------------- 买家历史（PIT） ----------------
    ("buyer_prior_orders", ("买家历史", "该买家此前下单数",
                            "历史活跃买家沟通更顺畅；也可能对时效更挑剔（弱信号）", "num")),
    ("buyer_prior_cancels", ("买家历史", "该买家此前已落定的取消单数",
                             "高风险买家会带来额外扰动，但主要作为控制变量", "num")),
    ("buyer_account_age_days", ("买家历史", "买家账号注册天数", "新号可能信息不全，卖家需要额外确认地址", "num")),

    # ---------------- 交叉 ----------------
    ("backlog_x_cancel_rate", ("交叉", "在手积压 × 近 90 天取消率",
                               "'本来就不靠谱'且'现在正忙'的卖家，风险不是相加而是相乘", "num")),
    ("gmv_x_backlog", ("交叉", "log(GMV) × log(1+积压)",
                      "高客单 + 高积压：需要额外鉴定却没人手，是最高危组合", "num")),
    ("night_x_high_risk", ("交叉", "夜间下单 × 高风险卖家",
                           "夜间下单本就慢，叠加不靠谱卖家，是最典型的超时场景", "num")),
    ("price_ratio_category", ("交叉", "价格 / 同品类价格中位数",
                              "同品类内的相对贵贱，比绝对价格更能反映鉴定复杂度（同等品类可比）", "num")),
    ("promo_x_backlog", ("交叉", "大促 × log(1+积压)",
                         "大促期间积压的边际伤害更大（物流同时拥堵）", "num")),
])

# 候选过但未入模的特征：高基数地域列在验证集上无增量、且显著加剧过拟合（见报告 §4.2）。
# 保留 same_state 已经覆盖了“同省/跨省”的主要业务含义。
DROPPED_FEATURES: List[str] = ["buyer_state", "seller_state", "state_pair"]

NUMERIC_FEATURES: List[str] = [k for k, v in FEATURE_DOC.items() if v[3] == "num"]
CATEGORICAL_FEATURES: List[str] = [k for k, v in FEATURE_DOC.items() if v[3] == "cat"]
ALL_FEATURES: List[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# --------------------------------------------------------------------------- #
# 基础特征
# --------------------------------------------------------------------------- #
def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    ts = df["paid_at"]
    df["order_hour"] = ts.dt.hour
    df["order_weekday"] = ts.dt.dayofweek
    df["is_weekend"] = (ts.dt.dayofweek >= 5).astype(int)
    df["is_night"] = (((ts.dt.hour >= 22) | (ts.dt.hour <= 6))).astype(int)
    df["order_month"] = ts.dt.month
    df["deadline_is_weekend"] = (df["deadline_at"].dt.dayofweek >= 5).astype(int)
    df["seller_tenure_days"] = (
        (ts - df["seller_registered_at"]).dt.total_seconds() / 86400
    ).clip(lower=0)
    return df


def add_order_features(
    df: pd.DataFrame,
    category_price_ref: Optional[Dict[str, float]] = None,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    df = df.copy()
    df["log_gmv"] = np.log1p(df["gmv"])
    df["quantity"] = df["quantity"].astype(int)
    df["freight_ratio"] = df["freight"] / df["price"].clip(lower=1)
    df["installments"] = df["installments"].astype(int)
    df["is_installment"] = (df["installments"] > 1).astype(int)
    df["same_state"] = (df["seller_state"] == df["buyer_state"]).astype(int)
    df["price_band"] = pd.cut(
        df["price"], bins=[-1, 200, 500, 1500, 3000, np.inf],
        labels=["<200", "200-500", "500-1500", "1500-3000", ">3000"],
    ).astype(str)

    # 品类价格基准必须来自训练期，避免用到未来的价格分布
    if category_price_ref is None:
        category_price_ref = df.groupby("product_category")["price"].median().to_dict()
    median_price = df["product_category"].map(category_price_ref).fillna(
        float(np.median(list(category_price_ref.values()))) if category_price_ref else 1.0
    )
    df["price_ratio_category"] = df["price"] / median_price.clip(lower=1)
    return df, category_price_ref


# --------------------------------------------------------------------------- #
# PIT 聚合（本项目的核心）
# --------------------------------------------------------------------------- #
def add_seller_pit_features(
    df: pd.DataFrame,
    prior_cancel_rate: float = 0.08,
    median_latency: float = 24.0,
    smooth_m: float = 10.0,
) -> pd.DataFrame:
    """卖家历史特征，严格 as-of t0。

    对卖家 s 的订单 i：
      可用历史 = { j : seller_j=s, paid_j < paid_i, resolved_j < paid_i }
      —— "在 i 支付之前，结果已经落定"的历史单，包含 j 的标签与发货时长。
    在手积压 = { j : seller_j=s, paid_j < paid_i, deadline_j >= paid_i }
      —— 支付时间已知、截止时间已知，不涉及任何结果信息，因此完全合法。

    smooth_m 是贝叶斯平滑强度：n=0 时回退到全局先验，n 越大越相信自身观测。
    """
    df = df.copy()
    df["_t"] = df["paid_at"].values.astype("datetime64[ns]").astype("int64")
    df["_res"] = df["_resolved_at"].values.astype("datetime64[ns]").astype("int64")
    df["_dl"] = df["deadline_at"].values.astype("datetime64[ns]").astype("int64")
    df["_ship_i"] = df["_ship_t"].values.astype("datetime64[ns]").astype("int64")

    cols = ["seller_orders_7d", "seller_orders_30d", "seller_orders_90d",
            "seller_orders_all", "seller_open_backlog",
            "seller_cancel_rate_90d", "seller_cancel_rate_all",
            "seller_cancel_cnt_90d", "seller_recent_cancel_7d",
            "seller_avg_ship_hours_90d", "seller_p90_ship_hours_90d",
            "seller_avg_ship_hours_all", "seller_gmv_90d",
            "seller_days_since_last_order", "seller_is_new"]
    out = {c: np.full(len(df), np.nan) for c in cols}
    res_index = df.index

    for _, g in df.groupby("seller_id", sort=False):
        t = g["_t"].to_numpy()
        res = g["_res"].to_numpy()
        dl = g["_dl"].to_numpy()
        ship_i = g["_ship_i"].to_numpy()
        y = g["is_timeout_cancel"].to_numpy().astype(float)
        lat = g["_latency_h"].to_numpy()
        gmv = g["gmv"].to_numpy()
        pos = res_index.get_indexer(g.index)

        for i in range(len(g)):
            t0 = t[i]
            prior = t < t0
            age_days = (t0 - t) / DAY_NS
            settled = prior & (res < t0)

            out["seller_orders_7d"][pos[i]] = np.sum(prior & (age_days <= 7))
            out["seller_orders_30d"][pos[i]] = np.sum(prior & (age_days <= 30))
            out["seller_orders_90d"][pos[i]] = np.sum(prior & (age_days <= 90))
            n_all = int(np.sum(prior))
            out["seller_orders_all"][pos[i]] = n_all
            out["seller_is_new"][pos[i]] = int(n_all == 0)

            # 真实在手积压：t0 时仍未发出的历史订单数。
            # 历史订单"是否已发货"在 t0 已是既成事实（不是未来信息），因此合法。
            out["seller_open_backlog"][pos[i]] = np.sum(prior & (ship_i > t0))

            m90 = settled & (age_days <= 90)
            n90 = int(np.sum(m90))
            c90 = int(np.sum(y[m90]))
            out["seller_cancel_cnt_90d"][pos[i]] = c90
            out["seller_cancel_rate_90d"][pos[i]] = (c90 + prior_cancel_rate * smooth_m) / (n90 + smooth_m)
            n_settled = int(np.sum(settled))
            c_all = int(np.sum(y[settled]))
            out["seller_cancel_rate_all"][pos[i]] = (c_all + prior_cancel_rate * smooth_m) / (n_settled + smooth_m)
            out["seller_recent_cancel_7d"][pos[i]] = np.sum(y[settled & (age_days <= 7)])

            lat_90 = lat[m90 & np.isfinite(lat)]
            out["seller_avg_ship_hours_90d"][pos[i]] = lat_90.mean() if lat_90.size else median_latency
            out["seller_p90_ship_hours_90d"][pos[i]] = (
                np.percentile(lat_90, 90) if lat_90.size >= 3 else median_latency
            )
            lat_all = lat[settled & np.isfinite(lat)]
            out["seller_avg_ship_hours_all"][pos[i]] = lat_all.mean() if lat_all.size else median_latency

            out["seller_gmv_90d"][pos[i]] = np.sum(gmv[prior & (age_days <= 90)])
            out["seller_days_since_last_order"][pos[i]] = (
                age_days[prior].min() if n_all > 0 else np.nan
            )

    for c in cols:
        df[c] = out[c]

    # 交叉特征
    df["backlog_x_cancel_rate"] = df["seller_open_backlog"] * df["seller_cancel_rate_90d"]
    df["gmv_x_backlog"] = df["log_gmv"] * np.log1p(df["seller_open_backlog"])
    df["night_x_high_risk"] = df["is_night"] * (df["seller_type"] == "高风险倒卖").astype(int)
    df["promo_x_backlog"] = df["is_promo"] * np.log1p(df["seller_open_backlog"])
    df["state_pair"] = df["seller_state"].astype(str) + "-" + df["buyer_state"].astype(str)
    return df


def add_buyer_pit_features(df: pd.DataFrame) -> pd.DataFrame:
    """买家历史：同样只使用 t0 前支付、且 t0 前已落定的订单。"""
    df = df.copy()
    df["_t"] = df["_t"].astype("int64")
    out_orders = np.full(len(df), 0.0)
    out_cancels = np.full(len(df), 0.0)
    res_index = df.index

    for _, g in df.groupby("customer_id", sort=False):
        t = g["_t"].to_numpy()
        res = g["_res"].to_numpy()
        y = g["is_timeout_cancel"].to_numpy().astype(float)
        pos = res_index.get_indexer(g.index)
        for i in range(len(g)):
            t0 = t[i]
            prior = t < t0
            out_orders[pos[i]] = np.sum(prior)
            out_cancels[pos[i]] = np.sum(y[prior & (res < t0)])

    df["buyer_prior_orders"] = out_orders
    df["buyer_prior_cancels"] = out_cancels
    return df


# --------------------------------------------------------------------------- #
# 编排
# --------------------------------------------------------------------------- #
def fit_reference(df_train: pd.DataFrame) -> Dict[str, object]:
    """只在训练集上估计的基准量（先验、中位数），供其它切分复用。"""
    return {
        "prior_cancel_rate": float(df_train["is_timeout_cancel"].mean()),
        "median_latency": float(df_train.loc[df_train["_latency_h"].notna(), "_latency_h"].median()),
        "category_price_ref": df_train.groupby("product_category")["price"].median().to_dict(),
    }


def build_features(df: pd.DataFrame, ref: Optional[Dict[str, object]] = None) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """一站式构造全部特征，返回 (带特征的表, 基准量)。"""
    ref = ref or {}
    df, cat_ref = add_order_features(df, ref.get("category_price_ref"))
    df = add_calendar_features(df)
    df = add_seller_pit_features(
        df,
        prior_cancel_rate=float(ref.get("prior_cancel_rate", 0.08)),
        median_latency=float(ref.get("median_latency", 24.0)),
    )
    df = add_buyer_pit_features(df)

    missing = [c for c in ALL_FEATURES if c not in df.columns]
    assert not missing, f"特征字典与代码不一致，缺少：{missing}"
    return df, ref


def prepare_for_lightgbm(
    train: pd.DataFrame, others: List[pd.DataFrame], cat_cols: List[str] = CATEGORICAL_FEATURES
) -> Tuple[pd.DataFrame, List[pd.DataFrame]]:
    """类别列转 category dtype：类别集合只来自训练集，验证/测试中未见过的置为缺失。

    这样既避免了 unseen category 报错，也防止测试集类别分布泄漏进训练。
    """
    train = train.copy()
    cats = {}
    for c in cat_cols:
        categories = pd.Index(sorted(train[c].dropna().astype(str).unique()))
        cats[c] = categories
        train[c] = pd.Categorical(train[c].astype(str), categories=categories)
    out = []
    for d in others:
        d = d.copy()
        for c in cat_cols:
            d[c] = pd.Categorical(d[c].astype(str), categories=cats[c])
        out.append(d)
    return train, out


def build_feature_doc_markdown() -> str:
    """从 FEATURE_DOC 自动生成特征字典，保证文档与代码同步。"""
    lines = ["# 特征字典（自动生成）", "",
             "| # | 特征 | 组别 | 类型 | 为什么构造它 | 预期怎么起作用 |",
             "|---|---|---|---|---|---|"]
    for i, (name, (group, why, expect, kind)) in enumerate(FEATURE_DOC.items(), 1):
        lines.append(f"| {i} | `{name}` | {group} | {'数值' if kind == 'num' else '类别'} | {why} | {expect} |")
    return "\n".join(lines) + "\n"
