"""全局配置加载。

设计要点
--------
1. 业务假设（单量、客单价、提醒效果等）全部放在 config.yaml，代码里不写魔法数字。
   业务方问"你这个 ROI 怎么算的"，直接翻配置文件即可。
2. 所有路径基于项目根目录解析，保证从任意目录执行脚本都能跑通。
"""
from __future__ import annotations

import functools
from pathlib import Path
from typing import Any, Dict

import yaml

ROOT: Path = Path(__file__).resolve().parents[1]
CONFIG_PATH: Path = ROOT / "config.yaml"


@functools.lru_cache(maxsize=1)
def load_config(path: str | Path | None = None) -> Dict[str, Any]:
    """读取 config.yaml（带缓存，避免每处调用都做 IO）。"""
    p = Path(path) if path else CONFIG_PATH
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


CFG: Dict[str, Any] = load_config()
SEED: int = int(CFG["project"]["seed"])


def get_path(key: str) -> Path:
    """返回配置中的目录路径，并确保存在。"""
    p = ROOT / CFG["paths"][key]
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_all_paths() -> Dict[str, Path]:
    return {k: get_path(k) for k in CFG["paths"]}
