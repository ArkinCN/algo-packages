"""稳健统计基线（OmniTest 实测算法封装）。

来源：OmniTest hardware/py/scope_capture.py（2026-11-30 源码实测）。
原逻辑：转速脉冲用中位数基线 + 1.4826×MAD 做稳健离散判定。
1.4826 是 MAD 转标准差的一致缩放系数（正态分布假设），来自原系统口径。

算法边界（不伪造）：
- MAD = median(|x - median(x)|)，缩放用 1.4826（原系统常数）。
- 不假设数据服从正态分布，只提供稳健离散度估计。
"""
from __future__ import annotations

import numpy as np

MAD_TO_SIGMA = 1.4826


def robust_stats(values: np.ndarray | list[float]) -> dict:
    """计算中位数、MAD 与缩放后的稳健离散度。

    空序列或全 NaN 返回 nan（不补零）。
    """
    arr = np.asarray(values, dtype=float)
    valid = arr[~np.isnan(arr)] if arr.size else arr
    if valid.size == 0:
        return {"median": float("nan"), "mad": float("nan"),
                "scaled_mad": float("nan"), "count": 0}

    med = float(np.median(valid))
    mad = float(np.median(np.abs(valid - med)))
    return {
        "median": med,
        "mad": mad,
        "scaled_mad": float(mad * MAD_TO_SIGMA),
        "count": int(valid.size),
    }


def detect_outliers(
    values: np.ndarray | list[float],
    multiplier: float = 3.0,
) -> list[int]:
    """按 |x - median| > multiplier × scaled_mad 标记离群点索引。"""
    stats = robust_stats(values)
    if np.isnan(stats["scaled_mad"]) or stats["scaled_mad"] == 0:
        return []
    arr = np.asarray(values, dtype=float)
    threshold = multiplier * stats["scaled_mad"]
    return np.where(np.abs(arr - stats["median"]) > threshold)[0].astype(int).tolist()


def run(values: list[float], multiplier: float = 3.0) -> dict:
    """标准入口：返回稳健基线统计与离群点。"""
    warnings: list[str] = ["1.4826 为 MAD→标准差一致缩放系数（正态分布假设）"]
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        return {
            "median": None, "mad": None, "scaled_mad": None,
            "outlier_indices": [], "count": 0,
            "status": "invalid_input", "warnings": warnings + ["输入必须是一维序列"],
        }

    stats = robust_stats(arr)
    if stats["count"] == 0:
        return {
            "median": None, "mad": None, "scaled_mad": None,
            "outlier_indices": [], "count": 0,
            "status": "insufficient_data",
            "warnings": warnings + ["无有效采样点"],
        }
    if stats["scaled_mad"] == 0:
        warnings.append("scaled_mad=0（数据高度集中），离群检测退化为不判定")

    return {
        "median": round(stats["median"], 6),
        "mad": round(stats["mad"], 6),
        "scaled_mad": round(stats["scaled_mad"], 6),
        "outlier_indices": detect_outliers(arr, multiplier) if stats["scaled_mad"] > 0 else [],
        "count": stats["count"],
        "status": "ok",
        "warnings": warnings,
    }
