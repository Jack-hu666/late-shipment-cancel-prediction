"""数据构建流水线：原始订单 → 标签 → 时间切分 → PIT 特征 → 建模宽表。

执行顺序很重要：
    1) 先打标签（含删失剔除）          —— 决定哪些样本能进模型
    2) 再按时间切分 train/valid/test   —— 决定"过去/未来"的边界
    3) 只用 train 拟合基准量（先验、品类中位价）
    4) 最后对每个切分分别计算 PIT 特征 —— 特征本身已保证 as-of，不存在跨期泄漏

产出：
    data/processed/train.csv / valid.csv / test.csv
    data/processed/feature_ref.json
    reports/sample_audit.csv
"""
from __future__ import annotations

import json
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from .config import CFG, ROOT, get_path
from .features import (
    ALL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES,
    build_features, build_feature_doc_markdown, fit_reference,
)
from .target import LABEL_COL, assert_no_leakage, build_target
from .utils import timer

ID_COLS = ["order_id", "seller_id", "customer_id"]
KEEP_META = ["paid_at", "gmv", "product_category", "seller_type"]


def time_split(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """按时间切分：train 早期、valid 中期、test 最近一期。

    为什么不用随机切分？
      - 聚合类特征（卖家历史）与时间强相关，随机切分会让"未来"的订单进入训练；
      - 线上模型永远面对"未来"，时间切分才能模拟真实泛化能力；
      - 季节性/大促分布也能被测试集覆盖（test 含 618 大促）。
    """
    s = CFG["split"]
    # 边界日必须整日包含：用 "< 次日 0 点" 而不是 "<= 当日 0 点"
    train_end = pd.Timestamp(s["train_end"]) + pd.Timedelta(days=1)
    valid_end = pd.Timestamp(s["valid_end"]) + pd.Timedelta(days=1)
    train = df[df["paid_at"] < train_end].copy()
    valid = df[(df["paid_at"] >= train_end) & (df["paid_at"] < valid_end)].copy()
    test = df[df["paid_at"] >= valid_end].copy()
    return train, valid, test


def leakage_scan(df: pd.DataFrame, features: list) -> pd.DataFrame:
    """相关性扫描：单特征与标签的相关性 > 0.8 时必须人工复核。

    这不是严谨的泄漏检测（高度偏斜的合法特征也可能高相关），而是一道"保险丝"：
    一旦出现异常高的相关性，停下来问一句"这列在 t0 真的可得吗"。
    """
    rows = []
    for c in features:
        x = df[c]
        if not np.issubdtype(x.dtype, np.number):
            continue
        r = np.corrcoef(x.fillna(x.median()).astype(float), df[LABEL_COL].astype(float))[0, 1]
        rows.append({"feature": c, "corr_with_label": r})
    out = pd.DataFrame(rows).assign(abs_corr=lambda d: d["corr_with_label"].abs())
    return out.sort_values("abs_corr", ascending=False).reset_index(drop=True)


def main() -> Dict[str, pd.DataFrame]:
    with timer("读取原始数据"):
        raw = pd.read_csv(get_path("raw") / "orders_raw.csv",
                          parse_dates=["paid_at", "deadline_at", "ship_confirmed_at",
                                       "seller_registered_at"])

    with timer("构造标签 / 剔除样本"):
        labeled, audit = build_target(raw)
        audit.to_csv(get_path("processed") / "sample_audit.csv", index=False, encoding="utf-8-sig")
        print(audit.to_string(index=False))

    with timer("时间切分"):
        train, valid, test = time_split(labeled)

    # 防泄漏第一道闸：特征名审计
    assert_no_leakage(ALL_FEATURES)

    # 基准量只从训练集估计
    ref = fit_reference(train)
    print(f"\n训练期基准：取消率={ref['prior_cancel_rate']:.4f}，"
          f"发货时长中位数={ref['median_latency']:.1f}h")

    with timer("PIT 特征工程"):
        train_f, _ = build_features(train, ref)
        valid_f, _ = build_features(valid, ref)
        test_f, _ = build_features(test, ref)

    # 防泄漏第二道闸：相关性扫描
    scan = leakage_scan(pd.concat([train_f, valid_f, test_f]), ALL_FEATURES)
    scan.to_csv(get_path("reports") / "leakage_scan.csv", index=False)
    top = scan.head(5)
    print("\n与标签相关性最高的 5 个特征（应 < 0.6，否则需复核）：")
    print(top.to_string(index=False))
    if top["abs_corr"].max() > 0.8:
        raise RuntimeError("发现与标签极端高相关的特征，请人工核查是否泄漏")

    keep = ID_COLS + KEEP_META + [LABEL_COL] + ALL_FEATURES
    out = {}
    for name, d in [("train", train_f), ("valid", valid_f), ("test", test_f)]:
        d = d[keep].copy()
        d.to_csv(get_path("processed") / f"{name}.csv", index=False, encoding="utf-8-sig")
        out[name] = d
        print(f"{name:6s} 订单 {len(d):6d}  正样本率 {d[LABEL_COL].mean():.3%}  "
              f"时间 {d['paid_at'].min().date()} ~ {d['paid_at'].max().date()}")

    with open(get_path("processed") / "feature_ref.json", "w", encoding="utf-8") as f:
        json.dump(ref, f, ensure_ascii=False, indent=2)

    # 自动生成特征字典（与代码同步）
    (ROOT / "docs").mkdir(exist_ok=True)
    with open(ROOT / "docs" / "特征字典.md", "w", encoding="utf-8") as f:
        f.write(build_feature_doc_markdown())

    summary = {
        "n_orders": int(len(labeled)),
        "positive_rate": float(labeled[LABEL_COL].mean()),
        "n_features": len(ALL_FEATURES),
        "n_numeric": len(NUMERIC_FEATURES),
        "n_categorical": len(CATEGORICAL_FEATURES),
        "split_sizes": {k: int(len(v)) for k, v in out.items()},
        "split_positive_rates": {k: float(v[LABEL_COL].mean()) for k, v in out.items()},
    }
    with open(get_path("processed") / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n", json.dumps(summary, ensure_ascii=False, indent=2))
    return out


if __name__ == "__main__":
    main()
