"""生成贴近业务的模拟数据（DGP: Data Generating Process）。

为什么不直接用 Olist？
-----------------------
1. Olist 没有"成色""大促""卖家保证金"等二手平台字段，且"超时未发货取消"的样本量偏少；
2. 仿真数据让我们**知道真实的因果结构**，可以验证模型是否学到了"该学的东西"
   （例如 seller backlog 应该是最重要特征之一）。这正是仿真数据的方法验证价值。
   真实数据的接入路径见 olist_loader.py，两者共用同一套特征/建模代码。

生成过程（务必看懂，这是本项目"数据从哪来"的唯一答案）
--------------------------------------------------------
1. 卖家有潜在类型（专业 / 兼职 / 高风险倒卖），决定其基础发货速度与弃单率；
2. 订单按日到达，服从季节性与大促峰值的泊松过程；
3. **按卖家串行模拟**：每笔订单的发货时长受该卖家"当前在手积压单量"影响
   —— 积压越多越慢，这构成了真实的排队效应，也是模型最强的信号来源；
4. 发货时长服从对数正态，超过 deadline 即判为超时取消；
5. 再叠加买家主动取消 / 支付失败等"需要排除"的样本，使数据贴近真实脏数据。

随机种子固定，结果完全可复现。
"""
from __future__ import annotations

import json
from datetime import timedelta
from typing import Dict

import numpy as np
import pandas as pd

from .config import CFG, SEED, get_path
from .utils import timer

# --------------------------------------------------------------------------- #
# 1. 业务常量
# --------------------------------------------------------------------------- #
CATEGORIES = {
    # 中文品类: (价格中位数, 价格对数标准差, 该品类在平台的自然占比, 发货慢度加成)
    "潮鞋":     (680, 0.55, 0.34, 0.18),
    "潮玩":     (320, 0.60, 0.15, 0.12),
    "服饰":     (260, 0.60, 0.14, -0.05),
    "数码3C":   (1250, 0.65, 0.11, -0.10),
    "奢侈品":   (3800, 0.75, 0.05, 0.35),
    "美妆":     (240, 0.55, 0.09, -0.12),
    "运动装备": (420, 0.60, 0.08, 0.00),
    "球鞋配件": (90, 0.50, 0.04, 0.05),
}
CONDITIONS = ["全新未拆", "95新", "90新", "80新"]
CONDITION_EFFECT = {"全新未拆": -0.05, "95新": 0.02, "90新": 0.10, "80新": 0.18}
PAYMENT_METHODS = ["微信支付", "支付宝", "花呗分期", "银行卡"]
STATES = ["SP", "RJ", "MG", "RS", "PR", "BA", "SC", "DF", "ES", "GO", "PE", "CE", "PA", "MT"]

# 卖家潜在类型: 基础发货对数时长均值 / 波动 / 弃单率 / 日均处理能力 / 占比
SELLER_TYPES: Dict[str, Dict[str, float]] = {
    "专业卖家": {"mu": 2.50, "sigma": 0.45, "abandon": 0.005, "capacity": 9.0, "share": 0.30},
    "兼职个人": {"mu": 2.98, "sigma": 0.60, "abandon": 0.025, "capacity": 2.5, "share": 0.52},
    "高风险倒卖": {"mu": 3.28, "sigma": 0.70, "abandon": 0.090, "capacity": 2.0, "share": 0.18},
}
HOUR_WEIGHTS = np.array(
    [0.4, 0.2, 0.1, 0.1, 0.1, 0.2, 0.5, 1.0, 1.6, 2.2, 2.8, 3.2,
     3.4, 3.0, 2.8, 2.9, 3.1, 3.4, 3.8, 4.2, 4.6, 4.8, 4.2, 2.5]
)
HOUR_WEIGHTS = HOUR_WEIGHTS / HOUR_WEIGHTS.sum()

PROMO_PERIODS = [
    ("2024-06-15", "2024-06-20"),  # 618
    ("2024-11-08", "2024-11-12"),  # 双11
    ("2024-12-09", "2024-12-12"),  # 双12
    ("2025-03-05", "2025-03-08"),  # 女王节
    ("2025-06-14", "2025-06-19"),  # 618
]
CNY_PERIODS = [("2024-02-08", "2024-02-18"), ("2025-01-26", "2025-02-05")]

MONTH_FACTOR = {1: 1.00, 2: 0.78, 3: 0.98, 4: 0.95, 5: 1.02, 6: 1.12,
                7: 0.90, 8: 0.96, 9: 0.98, 10: 1.00, 11: 1.30, 12: 1.12}
WEEKDAY_FACTOR = {0: 1.00, 1: 1.00, 2: 1.02, 3: 1.05, 4: 1.08, 5: 1.12, 6: 0.96}


# --------------------------------------------------------------------------- #
# 2. 辅助函数
# --------------------------------------------------------------------------- #
def _in_period(ts: pd.Series, periods) -> np.ndarray:
    mask = np.zeros(len(ts), dtype=bool)
    for s, e in periods:
        mask |= (ts >= pd.Timestamp(s)) & (ts < pd.Timestamp(e) + pd.Timedelta(days=1))
    return mask


def _build_sellers(rng: np.random.Generator, n: int) -> pd.DataFrame:
    types = rng.choice(
        list(SELLER_TYPES), size=n,
        p=[SELLER_TYPES[t]["share"] for t in SELLER_TYPES],
    )
    pop = rng.lognormal(0.0, 0.85, n)  # 卖家流量分布高度不均（头部效应）

    level = np.where(
        np.isin(types, ["专业卖家"]) & (rng.random(n) < 0.65), "金牌",
        np.where(rng.random(n) < 0.45, "银牌", "普通"),
    )
    # 评级与类型相关：高风险卖家历史上已被扣过分
    base_rating = np.select(
        [types == "专业卖家", types == "兼职个人", types == "高风险倒卖"],
        [4.85, 4.62, 4.15],
    )
    rating = np.clip(base_rating + rng.normal(0, 0.16, n), 2.8, 5.0)

    start = pd.Timestamp(CFG["project"]["start_date"])
    reg_days = rng.integers(30, 1400, n)
    return pd.DataFrame({
        "seller_id": [f"S{i:05d}" for i in range(n)],
        "seller_type": types,
        "seller_level": level,
        "seller_rating": rating.round(2),
        "seller_state": rng.choice(STATES, n, p=[.36, .13, .11, .06, .06, .05, .05, .04, .03, .03, .02, .02, .02, .02]),
        "seller_registered_at": start - pd.to_timedelta(reg_days, unit="D"),
        "popularity": pop,
        "daily_capacity": [SELLER_TYPES[t]["capacity"] for t in types],
        # 3% 卖家在某时点"跑路"：此后所有订单都不再发货（真实风控场景）
        "dormant_at": pd.NaT,
    })


def _build_daily_orders(rng: np.random.Generator) -> pd.DataFrame:
    days = pd.date_range(CFG["project"]["start_date"], CFG["project"]["end_date"], freq="D")
    base = CFG["project"]["n_orders"] / len(days)
    factor = np.array([
        MONTH_FACTOR[d.month] * WEEKDAY_FACTOR[d.weekday()] for d in days
    ])
    promo = _in_period(pd.Series(days), PROMO_PERIODS)
    cny = _in_period(pd.Series(days), CNY_PERIODS)
    factor = factor * np.where(promo, 2.2, 1.0) * np.where(cny, 0.45, 1.0)
    # 归一化：让全年期望单量正好等于 n_orders（否则季节性乘数会把总量抬高 ~8%）
    factor = factor * len(days) / factor.sum()

    counts = rng.poisson(base * factor)
    rows = []
    for d, c in zip(days, counts):
        if c == 0:
            continue
        hour = rng.choice(24, size=c, p=HOUR_WEIGHTS)
        minute = rng.integers(0, 60, size=c)
        rows.append(pd.DataFrame({
            "paid_at": d + pd.to_timedelta(hour, unit="h") + pd.to_timedelta(minute, unit="m")
        }))
    out = pd.concat(rows, ignore_index=True)
    return out.sort_values("paid_at").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# 3. 主流程：按卖家串行模拟发货行为
# --------------------------------------------------------------------------- #
def generate_orders(seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cfg = CFG["project"]

    sellers = _build_sellers(rng, cfg["n_sellers"])
    orders = _build_daily_orders(rng)

    # 给订单分配卖家：流量 ∝ 人气（头部效应）
    w = sellers["popularity"].to_numpy()
    w = w / w.sum()
    orders["seller_id"] = rng.choice(sellers["seller_id"].to_numpy(), size=len(orders), p=w)

    # 买家池：约 30% 的订单来自复购买家
    n_buyers = 22000
    buyer_ids = np.array([f"B{i:06d}" for i in range(n_buyers)])
    repeat = rng.random(len(orders)) < 0.30
    orders["customer_id"] = np.where(
        repeat,
        rng.choice(buyer_ids[:6000], size=len(orders)),          # 复购池
        buyer_ids[6000 + rng.integers(0, n_buyers - 6000, len(orders))],
    )

    m = orders.merge(sellers, on="seller_id", how="left")
    n = len(m)

    # ---- 商品属性 ----
    cats = list(CATEGORIES)
    cat_p = np.array([CATEGORIES[c][2] for c in cats])
    m["product_category"] = rng.choice(cats, n, p=cat_p)
    m["item_condition"] = rng.choice(
        CONDITIONS, n, p=[0.52, 0.28, 0.14, 0.06]
    )
    # 价格：品类中位数 × 对数正态扰动 × 成色折扣
    center = m["product_category"].map(lambda c: CATEGORIES[c][0]).to_numpy()
    sigma = m["product_category"].map(lambda c: CATEGORIES[c][1]).to_numpy()
    cond_disc = m["item_condition"].map(
        {"全新未拆": 1.0, "95新": 0.78, "90新": 0.65, "80新": 0.50}
    ).to_numpy()
    m["price"] = (center * np.exp(rng.normal(0, sigma)) * cond_disc).round(1)
    m["quantity"] = rng.choice([1, 2, 3], n, p=[0.93, 0.05, 0.02])
    m["freight"] = np.where(rng.random(n) < 0.35, 0.0, rng.integers(8, 25, n)).astype(float)
    m["gmv"] = (m["price"] * m["quantity"] + m["freight"]).round(2)

    m["payment_method"] = rng.choice(PAYMENT_METHODS, n, p=[.45, .35, .12, .08])
    m["installments"] = np.where(m["payment_method"] == "花呗分期",
                                 rng.choice([3, 6, 12], n), 1)
    m["buyer_state"] = rng.choice(STATES, n, p=[.38, .12, .10, .06, .06, .05, .05, .04, .03, .03, .02, .02, .02, .02])
    m["buyer_account_age_days"] = rng.integers(1, 2000, n)

    # 挂牌时长：刚挂出就卖掉的更可能是"价格挂低了/急售"，卖家反而更积极
    m["listing_age_days"] = rng.integers(0, 210, n)

    # ---- 时间与规则 ----
    m["is_promo"] = _in_period(m["paid_at"], PROMO_PERIODS).astype(int)
    is_cny = _in_period(m["paid_at"], CNY_PERIODS)
    m["is_cny"] = is_cny.astype(int)
    m["deadline_hours"] = np.where(
        is_cny, CFG["target"]["deadline_hours_cny"],
        np.where(m["is_promo"] == 1, CFG["target"]["deadline_hours_promo"],
                 CFG["target"]["deadline_hours_default"]),
    ).astype(int)
    m["deadline_at"] = m["paid_at"] + pd.to_timedelta(m["deadline_hours"], unit="h")

    # ---- 卖家潜在速度参数 ----
    mu = m["seller_type"].map(lambda t: SELLER_TYPES[t]["mu"]).to_numpy()
    sigma = m["seller_type"].map(lambda t: SELLER_TYPES[t]["sigma"]).to_numpy()
    abandon_p = m["seller_type"].map(lambda t: SELLER_TYPES[t]["abandon"]).to_numpy()
    cat_slow = m["product_category"].map(lambda c: CATEGORIES[c][3]).to_numpy()
    cond_slow = m["item_condition"].map(CONDITION_EFFECT).to_numpy()

    # 高客单需要更仔细的鉴定/打包（gmv 对数 z-score）
    log_gmv = np.log(m["gmv"])
    gmv_z = (log_gmv - log_gmv.mean()) / log_gmv.std()
    m["_gmv_z"] = gmv_z

    hour = m["paid_at"].dt.hour.to_numpy()
    dow = m["paid_at"].dt.dayofweek.to_numpy()
    night = ((hour >= 22) | (hour <= 6)).astype(int)
    weekend = (dow >= 5).astype(int)

    # ---- 串行模拟：逐卖家处理，积压量 = 此前未处理完的订单数 ----
    ship_latency_h = np.full(n, np.nan)
    ship_time = np.full(n, np.datetime64("NaT"), dtype="datetime64[ns]")
    is_dormant_seller = rng.random(len(sellers)) < 0.03
    sellers.loc[is_dormant_seller, "dormant_at"] = (
        pd.Timestamp(cfg["start_date"]) + pd.to_timedelta(
            rng.integers(60, (pd.Timestamp(cfg["end_date"]) - pd.Timestamp(cfg["start_date"])).days, is_dormant_seller.sum()),
            unit="D")
    )
    dormant_map = dict(zip(sellers["seller_id"], sellers["dormant_at"]))
    m["_dormant_at"] = m["seller_id"].map(dormant_map)
    m["_backlog"] = 0
    m["_night"] = night
    m["_weekend"] = weekend

    for sid, idx in m.groupby("seller_id").groups.items():
        idx = np.asarray(idx)
        idx = idx[np.argsort(m["paid_at"].to_numpy()[idx])]
        occupancy = []  # 每笔历史订单"占用卖家精力"到何时（有序）

        for i in idx:
            t0 = m["paid_at"].iat[i]
            deadline = m["deadline_at"].iat[i]

            # 当前积压：未被处理完的历史订单数
            backlog = int(len(occupancy) - np.searchsorted(occupancy, np.datetime64(t0)))
            m.iat[i, m.columns.get_loc("_backlog")] = backlog

            dormant = m["_dormant_at"].iat[i]
            going_dormant = pd.notna(dormant) and t0 >= dormant and rng.random() < 0.9

            if going_dormant or rng.random() < abandon_p[i]:
                latency = np.inf
            else:
                mu_i = (mu[i] + cat_slow[i] + cond_slow[i]
                        + 0.10 * gmv_z[i] + 0.14 * np.log1p(backlog)
                        + 0.35 * night[i] + 0.10 * weekend[i]
                        + 0.20 * m["is_promo"].iat[i] + 0.55 * m["is_cny"].iat[i])
                latency = float(np.clip(rng.lognormal(mu_i, sigma[i]), 1.0, 24 * 30))
            ship_latency_h[i] = latency

            if np.isfinite(latency):
                st = t0 + pd.Timedelta(hours=latency)
                ship_time[i] = np.datetime64(st)
                occupy_until = min(st, deadline)
            else:
                occupy_until = deadline
            # 插入有序队列
            pos = np.searchsorted(occupancy, np.datetime64(occupy_until))
            occupancy.insert(pos, np.datetime64(occupy_until))

    m["_ship_latency_h"] = ship_latency_h
    m["_ship_time"] = pd.to_datetime(ship_time)

    # ---- 结果状态 ----
    n = len(m)
    # 注意：弃单样本的 latency 是 inf 而不是 NaN，必须用 isfinite 判断
    timeout = (~np.isfinite(m["_ship_latency_h"].to_numpy())) | (
        m["_ship_time"] > m["deadline_at"]
    )
    buyer_cancel = rng.random(n) < 0.025
    pay_fail = rng.random(n) < 0.015
    seller_cancel = rng.random(n) < 0.008

    status = np.select(
        [pay_fail, buyer_cancel, seller_cancel, timeout],
        ["payment_failed", "canceled_by_buyer", "canceled_by_seller", "canceled_by_timeout"],
        default="shipped",
    )
    m["order_status"] = status
    # 只有真正"按时发出"的订单才有揽收时间；其余置空（这是结果变量，不可入模）
    m["ship_confirmed_at"] = m["_ship_time"].where(
        (status == "shipped") & (m["_ship_time"] <= m["deadline_at"]), pd.NaT
    )
    m["cancel_reason"] = np.select(
        [status == "canceled_by_timeout", status == "canceled_by_buyer",
         status == "canceled_by_seller", status == "payment_failed"],
        ["卖家超时未发货", "买家主动取消", "卖家主动取消", "支付失败"], default=None,
    )

    # ---- 右删失：观测截止时结果尚未确定的订单 ----
    obs_end = pd.Timestamp(cfg["end_date"]) + pd.Timedelta(days=1)
    unclear = (m["deadline_at"] + pd.Timedelta(hours=CFG["target"]["resolution_grace_hours"])) > obs_end
    # 结果窗口尚未走完、且没有揽收记录 → 状态未知，必须剔除而不是当成负样本
    m.loc[unclear & m["ship_confirmed_at"].isna(), "order_status"] = "awaiting_resolution"

    # ---- 清理内部列，输出业务表 ----
    m["order_id"] = [f"O{i:07d}" for i in range(n)]
    m["listing_id"] = m["seller_id"] + "_L" + m.groupby("seller_id").cumcount().astype(str)
    keep = [
        "order_id", "seller_id", "customer_id", "listing_id",
        "product_category", "item_condition", "price", "freight", "quantity", "gmv",
        "payment_method", "installments", "buyer_state", "seller_state",
        "listing_age_days", "buyer_account_age_days",
        "paid_at", "deadline_hours", "deadline_at", "is_promo",
        "seller_type", "seller_level", "seller_rating", "seller_registered_at",
        "ship_confirmed_at", "order_status", "cancel_reason",
    ]
    out = m[keep].copy()
    # 观测截止时间单独存，target.py 用它做删失判断
    out.attrs["observation_end"] = obs_end
    return out


def main() -> pd.DataFrame:
    with timer("生成模拟数据"):
        df = generate_orders()
    raw_dir = get_path("raw")
    path = raw_dir / "orders_raw.csv"
    df.to_csv(path, index=False)

    meta = {
        "seed": SEED,
        "n_orders": len(df),
        "date_range": [str(df["paid_at"].min()), str(df["paid_at"].max())],
        "observation_end": str(df.attrs.get("observation_end")),
        "status_dist": df["order_status"].value_counts().to_dict(),
        "timeout_rate_raw": float((df["order_status"] == "canceled_by_timeout").mean()),
        "seller_types": df["seller_type"].value_counts(normalize=True).round(4).to_dict(),
        "categories": df["product_category"].value_counts(normalize=True).round(4).to_dict(),
        "avg_gmv": float(df["gmv"].mean()),
    }
    with open(raw_dir / "generate_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"\n已写入 {path}")
    return df


if __name__ == "__main__":
    main()
