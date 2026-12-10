"""兼容入口：报告生成逻辑已移到 src/report.py（便于 run_all 一键调用）。

运行：python scripts/build_report.py
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.report import main  # noqa: E402

if __name__ == "__main__":
    main()
