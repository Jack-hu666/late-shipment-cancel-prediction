"""统一的数据读取入口（所有脚本共用，避免路径/类型不一致）。"""
from __future__ import annotations

import json
from typing import Dict

import pandas as pd

from .config import get_path
from .features import ALL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES
from .target import LABEL_COL

DATE_COLS = ["paid_at"]


def load_split(name: str) -> pd.DataFrame:
    path = get_path("processed") / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} 不存在，请先运行 python -m src.build_dataset")
    return pd.read_csv(path, parse_dates=DATE_COLS)


def load_splits() -> Dict[str, pd.DataFrame]:
    return {k: load_split(k) for k in ["train", "valid", "test"]}


def load_raw() -> pd.DataFrame:
    return pd.read_csv(
        get_path("raw") / "orders_raw.csv",
        parse_dates=["paid_at", "deadline_at", "ship_confirmed_at", "seller_registered_at"],
    )


def load_summary() -> dict:
    with open(get_path("processed") / "dataset_summary.json", "r", encoding="utf-8") as f:
        return json.load(f)


def load_feature_ref() -> dict:
    with open(get_path("processed") / "feature_ref.json", "r", encoding="utf-8") as f:
        return json.load(f)


__all__ = [
    "load_split", "load_splits", "load_raw", "load_summary", "load_feature_ref",
    "LABEL_COL", "ALL_FEATURES", "NUMERIC_FEATURES", "CATEGORICAL_FEATURES",
]
