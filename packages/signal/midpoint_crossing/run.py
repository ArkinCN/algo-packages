"""中点电平穿越检测（OmniTest 实测算法封装）。

来源：OmniTest hardware/py/scope_capture.py（2026-11-30 源码实测）。
原逻辑：取波形中点电平作为阈值，检测信号穿越该电平的位置，用于边沿/周期分析。

算法边界（不伪造）：
- 只做**电平穿越**，不做迟滞比较、不做去抖——那是调用方的事。
- 中点电平按 (max+min)/2 计算，与 OmniTest 实测口径一致。
"""
from __future__ import annotations

import numpy as np


def midpoint_level(values: np.ndarray | list[float]) -> float:
    """计算中点电平 = (max + min) / 2。

    输入为空或全为 NaN 时返回 nan（不补零——与 ACDS 数据契约一致）。
    """
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return float("nan")
    valid = arr[~np.isnan(arr)]
    if valid.size == 0:
        return float("nan")
    return float((np.max(valid) + np.min(valid)) / 2.0)


def detect_crossings(
    values: np.ndarray | list[float],
    level: float | None = None,
) -> list[int]:
    """检测上升/下降穿越位置（返回索引）。

    穿越定义：前一采样点在电平下方（含等于），当前点在上方 → 上升穿越；
    前一采样点在上方，当前点在下方（含等于）→ 下降穿越。
    两者都记录，方向由调用方通过 compare 判断。

    Args:
        values: 采样序列（一维）。
        level: 阈值电平；None 时自动取中点电平。

    Returns:
        穿越位置索引列表（可能为空）。
    """
    arr = np.asarray(values, dtype=float)
    if arr.size < 2:
        return []
    threshold = midpoint_level(arr) if level is None else float(level)
    if np.isnan(threshold):
        return []

    below_or_equal = arr[:-1] <= threshold
    above = arr[1:] > threshold
    below = arr[1:] <= threshold
    above_or_equal = arr[:-1] > threshold

    rising = np.where(below_or_equal & above)[0] + 1
    falling = np.where(above_or_equal & below)[0] + 1
    crossings = sorted(np.concatenate([rising, falling]).tolist())
    return [int(i) for i in crossings]


def run(values: list[float], level: float | None = None) -> dict:
    """标准入口：传入观测序列，返回中点电平与穿越位置。

    Output:
        midpoint_level: float — 自动计算的中点电平
        crossings: list[int] — 穿越索引
        crossing_count: int — 穿越次数
        warnings: list[str] — 降级说明
    """
    warnings: list[str] = []
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        return {
            "midpoint_level": None,
            "crossings": [],
            "crossing_count": 0,
            "warnings": ["输入必须是一维序列"],
        }
    if arr.size < 2:
        warnings.append("采样点少于 2 个，无法检测穿越")

    level_value = midpoint_level(arr) if level is None else float(level)
    if np.isnan(level_value):
        return {
            "midpoint_level": None,
            "crossings": [],
            "crossing_count": 0,
            "warnings": ["无有效采样点（全为 NaN 或空）"],
        }

    crossings = detect_crossings(arr, level_value)
    return {
        "midpoint_level": float(level_value),
        "crossings": crossings,
        "crossing_count": len(crossings),
        "warnings": warnings,
    }
