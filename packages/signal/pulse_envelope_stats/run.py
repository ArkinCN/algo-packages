"""脉冲包络合并 + 间隔中位数。

来源：OmniTest hardware/py/scope_capture.py（2026-11-30 源码实测）。
原系统口径（转速脉冲链）："移动平均平滑；脉冲包络合并；间隔中位数"。

算法边界（不伪造）：
- 脉冲包络合并：把过短间隔的相邻脉冲**合并为一个**（抖动/反弹造成的假脉冲）。
  合并依据是间隔小于中位数的一定比例（默认 0.5），该比例是**工程参数**，
  原系统未给出精确值，此处显式声明为可配置参数。
- 间隔中位数：合并后取脉冲间隔的中位数（稳健，不受个别异常间隔影响）。
- 不做转速换算（rpm = 60/间隔×fs）——那是调用方按齿数/每转脉冲数决定的事。
"""
from __future__ import annotations

import numpy as np

DEFAULT_MERGE_RATIO = 0.5


def detect_pulse_onsets(values: list[float], level: float | None = None) -> list[int]:
    """用中点电平检上升沿，返回脉冲起始索引。"""
    arr = np.asarray(values, dtype=float)
    if arr.size < 3:
        return []
    threshold = (np.nanmax(arr) + np.nanmin(arr)) / 2.0 if level is None else float(level)
    rising = np.where((arr[:-1] <= threshold) & (arr[1:] > threshold))[0] + 1
    return [int(i) for i in rising]


def merge_close_pulses(onsets: list[int], merge_ratio: float) -> tuple[list[int], int]:
    """合并间隔过短的相邻脉冲（视为同一次脉冲的抖动）。

    Args:
        onsets: 脉冲起始索引（升序）。
        merge_ratio: 间隔 < 中位数 × ratio 视为需合并。

    Returns:
        (合并后的起始索引, 被合并掉的个数)
    """
    if len(onsets) < 3:
        return onsets, 0

    intervals = np.diff(onsets).astype(float)
    median_interval = float(np.median(intervals))
    if median_interval <= 0:
        return onsets, 0

    threshold = median_interval * merge_ratio
    merged: list[int] = [onsets[0]]
    removed = 0
    for i in range(1, len(onsets)):
        gap = onsets[i] - merged[-1]
        if gap < threshold:
            removed += 1       # 与上一个脉冲太近，视为抖动，丢弃
            continue
        merged.append(onsets[i])
    return merged, removed


def run(
    values: list[float],
    fs: float,
    level: float | None = None,
    merge_ratio: float = DEFAULT_MERGE_RATIO,
) -> dict:
    """标准入口：检测脉冲 → 合并抖动 → 取间隔中位数。

    Output:
        onsets: list[int] — 合并后的脉冲起始索引
        intervals_samples: list[int] — 相邻脉冲间隔（采样点）
        median_interval_samples: int|null
        pulse_rate_hz: float|null — 脉冲频率（fs / 间隔中位数）
        merged_count: int — 被合并掉的抖动脉冲数
        status / warnings
    """
    warnings: list[str] = [
        f"merge_ratio={merge_ratio}：间隔小于中位数的该比例视为抖动合并（工程参数，原系统未给精确值）",
        "本包不做转速换算；rpm 需调用方按每转脉冲数计算",
    ]
    arr = np.asarray(values, dtype=float)

    if arr.ndim != 1 or arr.size < 3:
        return {"onsets": [], "intervals_samples": [], "median_interval_samples": None,
                "pulse_rate_hz": None, "merged_count": 0,
                "status": "insufficient_data",
                "warnings": warnings + ["至少需要 3 个采样点"]}
    if fs <= 0:
        return {"onsets": [], "intervals_samples": [], "median_interval_samples": None,
                "pulse_rate_hz": None, "merged_count": 0,
                "status": "invalid_fs", "warnings": warnings + ["fs 必须 > 0"]}

    raw_onsets = detect_pulse_onsets(arr, level)
    if len(raw_onsets) < 2:
        return {"onsets": raw_onsets, "intervals_samples": [], "median_interval_samples": None,
                "pulse_rate_hz": None, "merged_count": 0,
                "status": "insufficient_pulses",
                "warnings": warnings + [f"只检出 {len(raw_onsets)} 个脉冲，无法算间隔"]}

    onsets, merged = merge_close_pulses(raw_onsets, merge_ratio)
    if merged:
        warnings.append(f"合并掉 {merged} 个抖动脉冲（间隔过短）")
    if len(onsets) < 2:
        return {"onsets": onsets, "intervals_samples": [], "median_interval_samples": None,
                "pulse_rate_hz": None, "merged_count": merged,
                "status": "insufficient_pulses",
                "warnings": warnings + ["合并后剩余脉冲不足 2 个"]}

    intervals = [int(onsets[i + 1] - onsets[i]) for i in range(len(onsets) - 1)]
    med = float(np.median(intervals))

    return {
        "onsets": onsets,
        "intervals_samples": intervals,
        "median_interval_samples": int(med),
        "pulse_rate_hz": round(fs / med, 4) if med > 0 else None,
        "merged_count": merged,
        "status": "ok",
        "warnings": warnings,
    }
