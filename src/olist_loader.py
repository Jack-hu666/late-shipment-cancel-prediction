"""把真实 Olist 巴西电商数据集映射成本项目的统一订单表。

适用前提
--------
下载 Kaggle "Brazilian E-Commerce Public Dataset by Olist"，解压后把以下 CSV 放进
`data/raw/olist/`：

    olist_orders_dataset.csv
    olist_order_items_dataset.csv
    olist_customers_dataset.csv
    olist_sellers_dataset.csv
    olist_products_dataset.csv
    olist_order_payments_dataset.csv
    product_category_name_translation.csv（可选）

然后执行：`python -m src.olist_loader`

业务口径映射（这是本文件最需要讲清楚的部分）
--------------------------------------------
| 本项目概念          | Olist 字段                                   | 说明 |
|--------------------|----------------------------------------------|------|
| t0 支付时刻         | order_approved_at（缺失时退回 purchase）      | 支付审核通过才算“待发货” |
| 卖家发货时限        | order_items.shipping_limit_date               | Olist 官方定义的“卖家最晚交接给物流”时间；得物口径为固定 72h，可用 force_72h 切换 |
| 实际发货            | order_delivered_carrier_date                  | 交给承运商 = 卖家完成发货 |
| 超时未发货取消      | status=canceled 且 carrier_date 为空          | Olist 无取消原因字段，只能做此近似；已发货后取消的视为买家取消并剔除 |
| 订单金额            | price + freight_value                         | 单卖家订单直接求和；多卖家订单取金额最大的卖家（<1%） |
| 品类                | product_category_name（可翻译）                | |
| 成色/卖家等级/挂牌时长 | 无                                          | 置为缺失/未知，特征工程会自动降级处理 |

已知差异（写进报告，避免上线后才发现）
------------------------------------
1. Olist 的发货时限由平台按品类动态给出（通常 2-9 天），不是统一的 72h；
   `force_72h=True` 可强制对齐得物口径，但会削弱该数据本身的标签质量。
2. Olist 没有"超时取消"的显式原因，正样本中会混入少量买家取消，属于**标签噪声**，
   通常表现为上限受限（AUC 偏低），而不是方法错误。
3. Olist 的卖家没有等级/评分字段，卖家画像只能靠行为聚合（PIT 特征）支撑。
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .config import CFG, get_path

RAW_FILES = {
    "orders": "olist_orders_dataset.csv",
    "items": "olist_order_items_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "products": "olist_products_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "translation": "product_category_name_translation.csv",
}


def load_olist(raw_dir: Optional[Path] = None, force_72h: bool = False) -> pd.DataFrame:
    raw_dir = Path(raw_dir) if raw_dir else (get_path("raw") / "olist")
    missing = [f for f in RAW_FILES.values() if not (raw_dir / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"缺少 Olist 文件：{missing}\n请从 Kaggle 下载后放入 {raw_dir}，"
            "或直接使用仿真数据（python -m src.generate_data）。"
        )

    orders = pd.read_csv(raw_dir / RAW_FILES["orders"],
                         parse_dates=["order_purchase_timestamp", "order_approved_at",
                                      "order_delivered_carrier_date",
                                      "order_delivered_customer_date",
                                      "order_estimated_delivery_date"])
    items = pd.read_csv(raw_dir / RAW_FILES["items"],
                        parse_dates=["shipping_limit_date"])
    customers = pd.read_csv(raw_dir / RAW_FILES["customers"])
    sellers = pd.read_csv(raw_dir / RAW_FILES["sellers"])
    products = pd.read_csv(raw_dir / RAW_FILES["products"])
    payments = pd.read_csv(raw_dir / RAW_FILES["payments"])

    # ---- 品类翻译（可选）----
    if (raw_dir / RAW_FILES["translation"]).exists():
        trans = pd.read_csv(raw_dir / RAW_FILES["translation"])
        products = products.merge(trans, on="product_category_name", how="left")
        products["category"] = products["product_category_name_english"].fillna(
            products["product_category_name"]
        )
    else:
        products["category"] = products["product_category_name"]

    # ---- 选主卖家：多卖家订单取金额最大的卖家（占比 <1%）----
    items = items.sort_values(["order_id", "price"], ascending=[True, False])
    main = items.drop_duplicates("order_id", keep="first").copy()
    agg = items.groupby("order_id").agg(
        quantity=("order_item_id", "count"),
        price_sum=("price", "sum"),
        freight_sum=("freight_value", "sum"),
    ).reset_index()
    main = main.merge(agg, on="order_id")

    df = (orders
          .merge(main[["order_id", "seller_id", "product_id", "shipping_limit_date",
                       "quantity", "price_sum", "freight_sum"]], on="order_id", how="inner")
          .merge(products[["product_id", "category"]], on="product_id", how="left")
          .merge(customers[["customer_id", "customer_state"]], on="customer_id", how="left")
          .merge(sellers[["seller_id", "seller_state"]], on="seller_id", how="left"))

    # ---- 支付信息（同一订单可能多笔，取金额最大的一笔）----
    pay = (payments.sort_values("payment_value", ascending=False)
           .drop_duplicates("order_id", keep="first")[["order_id", "payment_type", "payment_installments"]])
    df = df.merge(pay, on="order_id", how="left")

    # ---- 时间口径 ----
    df["paid_at"] = df["order_approved_at"].fillna(df["order_purchase_timestamp"])
    df = df[df["paid_at"].notna()].copy()

    if force_72h:
        df["deadline_at"] = df["paid_at"] + pd.Timedelta(hours=CFG["target"]["deadline_hours_default"])
    else:
        df["deadline_at"] = df["shipping_limit_date"]
    df["deadline_hours"] = ((df["deadline_at"] - df["paid_at"]).dt.total_seconds() / 3600).round().astype(int)

    # ---- 标签 ----
    carrier = df["order_delivered_carrier_date"]
    canceled = df["order_status"] == "canceled"
    succeeded = df["order_status"].isin(["shipped", "delivered", "invoiced"])

    status = np.select(
        [
            canceled & df["order_approved_at"].isna(),          # 支付前就关单
            canceled & carrier.isna(),                          # 取消且从未交运 → 超时/未履约
            canceled & carrier.notna(),                         # 已交运后被取消 → 买家取消
            df["order_status"].eq("unavailable"),               # 卖家侧不可售 → 主动取消
            succeeded & carrier.notna(),
        ],
        ["payment_failed", "canceled_by_timeout", "canceled_by_buyer",
         "canceled_by_seller", "shipped"],
        default="awaiting_resolution",
    )
    df["order_status"] = status
    df["ship_confirmed_at"] = carrier

    obs_end = df["paid_at"].max() + pd.Timedelta(days=1)
    grace = pd.Timedelta(hours=CFG["target"]["resolution_grace_hours"])
    unclear = (df["deadline_at"] + grace > obs_end) & df["ship_confirmed_at"].isna()
    df.loc[unclear, "order_status"] = "awaiting_resolution"

    # ---- 补齐本项目 schema 的其它字段 ----
    df["order_id"] = df["order_id"]
    df["customer_id"] = df["customer_id"]
    df["listing_id"] = df["product_id"]
    df["product_category"] = df["category"].fillna("未知")
    df["item_condition"] = "未知"        # Olist 无成色字段
    df["seller_type"] = "未知"
    df["seller_level"] = "未知"
    df["seller_rating"] = np.nan
    df["seller_registered_at"] = pd.NaT  # 无入驻时间 → tenure 特征自动缺失
    df["listing_age_days"] = np.nan
    df["buyer_account_age_days"] = np.nan
    df["is_promo"] = 0                   # 无活动标注
    df["buyer_state"] = df["customer_state"]
    df["price"] = df["price_sum"] / df["quantity"].clip(lower=1)
    df["freight"] = df["freight_sum"]
    df["gmv"] = df["price_sum"] + df["freight_sum"]
    df["payment_method"] = df["payment_type"].fillna("未知")
    df["installments"] = df["payment_installments"].fillna(1).astype(int)
    df["cancel_reason"] = np.where(df["order_status"] == "canceled_by_timeout",
                                   "卖家超时未发货", None)

    keep = ["order_id", "seller_id", "customer_id", "listing_id",
            "product_category", "item_condition", "price", "freight", "quantity", "gmv",
            "payment_method", "installments", "buyer_state", "seller_state",
            "listing_age_days", "buyer_account_age_days",
            "paid_at", "deadline_hours", "deadline_at", "is_promo",
            "seller_type", "seller_level", "seller_rating", "seller_registered_at",
            "ship_confirmed_at", "order_status", "cancel_reason"]
    out = df[keep].copy()
    # 时区/精度统一
    for c in ["paid_at", "deadline_at", "ship_confirmed_at"]:
        out[c] = pd.to_datetime(out[c]).dt.tz_localize(None) if getattr(out[c].dt, "tz", None) is not None else pd.to_datetime(out[c])
    return out


def main() -> None:
    df = load_olist()
    out = get_path("raw") / "orders_raw.csv"
    df.to_csv(out, index=False)
    print(f"已转换 {len(df):,} 单 → {out}")
    print(df["order_status"].value_counts(normalize=True).round(4).to_string())


if __name__ == "__main__":
    main()
