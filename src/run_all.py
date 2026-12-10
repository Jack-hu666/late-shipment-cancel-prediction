"""一键跑通全流程。

用法：
    python -m src.run_all                 # 全流程（生成数据 → 建模 → 解释 → 价值）
    python -m src.run_all --skip-generate # 已有 data/raw/orders_raw.csv（含 Olist 转换结果）
    python -m src.run_all --no-tune       # 跳过超参搜索，约 1 分钟跑完
    python -m src.run_all --steps data,eda
"""
from __future__ import annotations

import argparse
import sys

from . import build_dataset, business_value, eda, generate_data, interpret, report, train
from .utils import timer

STEPS = ["generate", "data", "eda", "train", "interpret", "value", "report"]


def main() -> None:
    parser = argparse.ArgumentParser(description="卖家超时未发货取消预测：全流程")
    parser.add_argument("--steps", default="all", help="逗号分隔，如 data,eda,train")
    parser.add_argument("--skip-generate", action="store_true", help="跳过仿真数据生成")
    parser.add_argument("--no-tune", action="store_true", help="跳过超参搜索")
    args = parser.parse_args()

    steps = STEPS if args.steps == "all" else [s.strip() for s in args.steps.split(",")]
    if args.skip_generate:
        steps = [s for s in steps if s != "generate"]

    for s in steps:
        with timer(f"STEP: {s}"):
            if s == "generate":
                generate_data.main()
            elif s == "data":
                build_dataset.main()
            elif s == "eda":
                eda.run()
            elif s == "train":
                train.run(tune=not args.no_tune)
            elif s == "interpret":
                interpret.run()
            elif s == "value":
                business_value.main()
            elif s == "report":
                report.main()
            else:
                sys.exit(f"未知步骤：{s}")
    print("\n全部完成。报告见 reports/report.md，图表见 reports/figures/")


if __name__ == "__main__":
    main()
