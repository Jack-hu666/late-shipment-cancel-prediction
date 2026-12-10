#!/usr/bin/env bash
# 一键跑通：生成数据 → 构建特征 → EDA → 建模 → 解释 → 业务价值
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
if [ ! -x "$PY" ]; then
  PY=python3
fi

echo "使用解释器：$PY"
"$PY" -m src.run_all "$@"
