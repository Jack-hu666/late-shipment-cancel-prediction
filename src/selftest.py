"""流水线自检：用断言把"业务口径"和"防泄漏"变成可执行的测试。

工程价值：不是"跑通一次就交差"，而是把关键约束固化成了回归测试。
运行：python -m src.selftest
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from .data import load_raw, load_splits
from .features import ALL_FEATURES
from .target import LABEL_COL, assert_no_leakage


def check_labels(raw: pd.DataFrame) -> None:
    timeout = raw["order_status"] == "canceled_by_timeout"
    assert raw.loc[timeout, "ship_confirmed_at"].isna().all(), "正样本不应有揽收时间"
    shipped = raw[raw["order_status"] == "shipped"]
    assert (shipped["ship_confirmed_at"] <= shipped["deadline_at"]).all(), \
        "shipped 状态必须在时限内交运"
    print("✓ 标签口径一致性")


def check_censoring(raw: pd.DataFrame) -> None:
    obs_end = raw["paid_at"].max() + pd.Timedelta(days=1)
    late = raw[raw["deadline_at"] + pd.Timedelta(hours=24) > obs_end]
    unresolved = late[late["ship_confirmed_at"].isna()]
    assert (unresolved["order_status"] == "awaiting_resolution").all(), \
        "结果窗口未走完且无揽收记录的订单必须标记为 awaiting_resolution"
    print(f"✓ 右删失处理（{len(unresolved)} 单）")


def check_splits() -> None:
    s = load_splits()
    assert s["train"]["paid_at"].max() < s["valid"]["paid_at"].min(), "train/valid 时间重叠"
    assert s["valid"]["paid_at"].max() < s["test"]["paid_at"].min(), "valid/test 时间重叠"
    for k, d in s.items():
        assert d[LABEL_COL].isin([0, 1]).all()
        assert 0.02 < d[LABEL_COL].mean() < 0.25, f"{k} 正样本率异常：{d[LABEL_COL].mean()}"
    print("✓ 时间切分无重叠，正样本率在合理区间")


def check_leakage() -> None:
    assert_no_leakage(ALL_FEATURES)
    s = load_splits()
    for c in ["ship_confirmed_at", "order_status", "cancel_reason"]:
        assert c not in s["test"].columns, f"结果列 {c} 不应出现在建模表中"
    print("✓ 特征白名单：无结果变量/未来信息")


def check_pit() -> None:
    """PIT 正确性：同一卖家，订单按时间排序后，在手积压应等于此前未发出的单数。

    用处理后的表反推：对每个卖家取前 200 单做逐单校验。
    """
    df = load_splits()["train"].sort_values(["seller_id", "paid_at"])
    checked = 0
    for sid, g in df.groupby("seller_id", sort=False):
        if len(g) < 3:
            continue
        g = g.head(200)
        # 用 _ship_t 的代理：按时/超时由标签与 deadline 决定，无法完全反推，
        # 因此只校验一个弱不变量：积压 >= 0 且 <= 历史订单数
        hist = np.arange(len(g))
        assert (g["seller_open_backlog"].to_numpy() <= hist).all(), "积压不可能超过历史订单数"
        assert (g["seller_open_backlog"].to_numpy() >= 0).all()
        checked += 1
        if checked >= 500:
            break
    print(f"✓ PIT 特征不变量（抽查 {checked} 个卖家）")


def check_model_outputs() -> None:
    from .config import get_path
    p = get_path("processed") / "test_predictions.csv"
    if not p.exists():
        print("… 尚无模型输出，跳过")
        return
    d = pd.read_csv(p)
    assert d["y_score"].between(0, 1).all(), "概率必须在 [0,1]"
    assert d["y_true"].isin([0, 1]).all()
    assert d["order_id"].is_unique, "订单不应重复"
    print(f"✓ 模型输出合法（{len(d):,} 单）")


def main() -> None:
    raw = load_raw()
    check_labels(raw)
    check_censoring(raw)
    check_splits()
    check_leakage()
    check_pit()
    check_model_outputs()
    print("\n全部自检通过 ✅")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as e:
        print(f"\n自检失败 ❌：{e}")
        sys.exit(1)
