"""凹陷宽/周期比判据。

来源：OmniTest hardware/py/scope_capture.py（2026-11-30 源码实测）。
原系统口径："凹陷宽/周期 ≤ 0.22"（作为判据）。

算法边界（不伪造）：
- 凹陷 = 波形中**低于中点电平**的连续区间。
- 凹陷宽度以采样点数计，周期以相邻上升沿间隔（中位数）计。
- 判据：每个凹陷的 宽度/周期 比值 ≤ 0.22 视为正常（0.22 是原系统实测阈值，可配置）。
- 只做形态判据，不做"凹陷意味着什么"的故障归因——那是诊断层用算法结果的职责。
"""
from __future__ import annotations

import numpy as np

DEFAULT_DIP_RATIO_MAX = 0.22


def find_dips(values: list[float], level: float | None = None) -> list[tuple[int, int]]:
    """找出所有低于中点电平的连续区间，返回 [(起始索引, 结束索引), ...]。"""
    arr = np.asarray(values, dtype=float)
    if arr.size < 3:
        return []
    threshold = (np.nanmax(arr) + np.nanmin(arr)) / 2.0 if level is None else float(level)

    below = arr <= threshold
    dips: list[tuple[int, int]] = []
    start = None
    for i, is_below in enumerate(below):
        if is_below and start is None:
            start = i
        elif not is_below and start is not None:
            dips.append((start, i - 1))
            start = None
    if start is not None:
        dips.append((start, arr.size - 1))
    return dips


def median_period(values: list[float], level: float | None = None) -> float | None:
    """用上升沿间隔中位数估计周期（采样点）。"""
    arr = np.asarray(values, dtype=float)
    if arr.size < 3:
        return None
    threshold = (np.nanmax(arr) + np.nanmin(arr)) / 2.0 if level is None else float(level)
    rising = np.where((arr[:-1] <= threshold) & (arr[1:] > threshold))[0] + 1
    if rising.size < 2:
        return None
    return float(np.median(np.diff(rising)))


def run(
    values: list[float],
    level: float | None = None,
    ratio_max: float = DEFAULT_DIP_RATIO_MAX,
) -> dict:
    """标准入口：计算每个凹陷的 宽/周期 比值并判定是否超限。

    Output:
        period_samples: float|null — 周期（采样点，上升沿间隔中位数）
        dips: list[dict] — 每个凹陷的 {start, end, width, ratio, pass}
        over_limit_count: int — 超限的凹陷个数
        all_pass: bool|null — 是否全部满足 ≤ ratio_max
        status / warnings
    """
    warnings: list[str] = [f"判据：凹陷宽/周期 ≤ {ratio_max}（OmniTest 实测阈值，可配置）"]
    arr = np.asarray(values, dtype=float)

    if arr.ndim != 1 or arr.size < 3:
        return {"period_samples": None, "dips": [], "over_limit_count": 0,
                "all_pass": None, "status": "insufficient_data",
                "warnings": warnings + ["至少需要 3 个采样点"]}

    period = median_period(arr, level)
    if period is None or period <= 0:
        return {"period_samples": None, "dips": [], "over_limit_count": 0,
                "all_pass": None, "status": "no_period",
                "warnings": warnings + ["无法估计周期（上升沿不足）"]}

    dips = find_dips(arr, level)
    if not dips:
        return {"period_samples": round(period, 2), "dips": [],
                "over_limit_count": 0, "all_pass": True,
                "status": "no_dip",
                "warnings": warnings + ["未检出凹陷（波形始终高于中点电平）"]}

    detail: list[dict] = []
    over = 0
    for start, end in dips:
        width = end - start + 1
        ratio = width / period
        passed = ratio <= ratio_max
        if not passed:
            over += 1
        detail.append({
            "start": start, "end": end,
            "width": width,
            "ratio": round(ratio, 4),
            "pass": bool(passed),
        })

    if over:
        warnings.append(f"{over} 个凹陷超限（宽/周期 > {ratio_max}）")

    return {
        "period_samples": round(period, 2),
        "dips": detail,
        "over_limit_count": over,
        "all_pass": bool(over == 0),
        "status": "ok",
        "warnings": warnings,
    }
