"""自相关校验（OmniTest 实测算法封装）。

来源：OmniTest hardware/py/scope_capture.py（2026-11-30 源码实测）。
原逻辑：对信号做自相关，按阈值判周期性——宽松分支 ≥0.5，严格分支 ≥0.8。

算法边界（不伪造）：
- 自相关用 numpy.corrcoef 对信号与其滞后副本求相关系数（Pearson）。
- 阈值 0.5 / 0.8 是原系统实测口径，作为参数传入，**不是通用标准**。
- 滞后点数不足时降级返回 insufficient_data，不硬算。
"""
from __future__ import annotations

import numpy as np

LOOSE_THRESHOLD = 0.5
STRICT_THRESHOLD = 0.8


def autocorrelation_at_lag(values: np.ndarray | list[float], lag: int) -> float:
    """计算指定滞后点数下的自相关系数。

    序列长度必须 ≥ lag + 2，否则返回 nan。
    常量序列（方差为 0）返回 nan（无法定义相关性）。
    """
    arr = np.asarray(values, dtype=float)
    if lag < 0 or arr.size < lag + 2:
        return float("nan")
    if np.isnan(arr).any():
        arr = arr[~np.isnan(arr)]
    if arr.size < lag + 2:
        return float("nan")
    if np.std(arr[: arr.size - lag]) == 0 or np.std(arr[lag:]) == 0:
        return float("nan")
    coeff = np.corrcoef(arr[: arr.size - lag], arr[lag:])[0, 1]
    return float(coeff)


def run(
    values: list[float],
    lag: int,
    loose_threshold: float = LOOSE_THRESHOLD,
    strict_threshold: float = STRICT_THRESHOLD,
) -> dict:
    """标准入口：传入观测序列与滞后点数，返回自相关校验结果。

    Output:
        coefficient: float | None — 自相关系数
        loose_pass: bool | None — 是否 ≥ loose_threshold
        strict_pass: bool | None — 是否 ≥ strict_threshold
        status: str — ok / insufficient_data / constant_signal
        warnings: list[str]
    """
    warnings: list[str] = []
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        return {
            "coefficient": None, "loose_pass": None, "strict_pass": None,
            "status": "invalid_input", "warnings": ["输入必须是一维序列"],
        }

    if lag < 1:
        warnings.append("lag 必须 ≥ 1，按 1 处理")
        lag = 1

    coeff = autocorrelation_at_lag(arr, lag)
    if np.isnan(coeff):
        return {
            "coefficient": None, "loose_pass": None, "strict_pass": None,
            "status": "insufficient_data",
            "warnings": ["滞后点数不足或信号为常量，无法计算自相关"] + warnings,
        }

    return {
        "coefficient": round(coeff, 6),
        "loose_pass": bool(coeff >= loose_threshold),
        "strict_pass": bool(coeff >= strict_threshold),
        "status": "ok",
        "warnings": warnings,
    }
