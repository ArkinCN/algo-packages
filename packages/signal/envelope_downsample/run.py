"""min-max 包络降采样。

来源：地铁 aicube-demo dsp/algorithm.py（2026-11-30 源码实测）。
原系统口径："min–max 包络降采样（保极值，不参与指标）"。

算法边界（**重要**，来自原系统）：
- 这是**显示用**降采样：每段保留最小值与最大值，保住极值形态。
- **不参与指标计算**——指标必须用原始序列算，不能用降采样后的。
- 原系统明确标注这一点，本包在输出里也标注，防止误用。
"""
from __future__ import annotations

import numpy as np


def minmax_downsample(values: list[float], target_points: int) -> dict:
    """按 min-max 包络降采样。

    每 target_points//2 个原始点压缩为 2 个输出点（min, max），保持原时序位置。

    Args:
        values: 原始序列（一维）。
        target_points: 目标输出点数（偶数优先）。

    Returns:
        values: 降采样后的序列
        indices: 对应的原始索引（用于对齐时间轴）
        ratio: 实际压缩比
        status / warnings
    """
    warnings: list[str] = ["显示用降采样，保极值，**不参与指标计算**"]
    arr = np.asarray(values, dtype=float)

    if arr.ndim != 1 or arr.size == 0:
        return {"values": [], "indices": [], "ratio": None,
                "status": "invalid_input",
                "warnings": warnings + ["输入必须是非空一维序列"]}
    if target_points < 2:
        return {"values": [], "indices": [], "ratio": None,
                "status": "invalid_target",
                "warnings": warnings + ["target_points 必须 ≥ 2"]}
    if arr.size <= target_points:
        # 原始点数已不超目标，直接返回（不放大）
        return {"values": [round(float(v), 6) for v in arr],
                "indices": list(range(arr.size)),
                "ratio": 1.0,
                "status": "no_downsample_needed",
                "warnings": warnings + [f"原始点数 {arr.size} ≤ 目标 {target_points}，未降采样"]}

    # 每桶点数（每桶输出 min+max 两点，故桶数 = target_points // 2）
    bucket_count = max(1, target_points // 2)
    bucket_size = arr.size / bucket_count
    out_values: list[float] = []
    out_indices: list[int] = []

    for i in range(bucket_count):
        start = int(round(i * bucket_size))
        end = int(round((i + 1) * bucket_size))
        end = max(end, start + 1)
        if start >= arr.size:
            break
        segment = arr[start:min(end, arr.size)]
        if segment.size == 0:
            continue
        # 保极值：先记 min 位置，再记 max 位置（按原始顺序输出更自然）
        i_min = start + int(np.argmin(segment))
        i_max = start + int(np.argmax(segment))
        for idx in sorted({i_min, i_max}):
            out_values.append(round(float(arr[idx]), 6))
            out_indices.append(idx)

    return {
        "values": out_values,
        "indices": out_indices,
        "ratio": round(arr.size / len(out_values), 2) if out_values else None,
        "status": "ok",
        "warnings": warnings,
    }


def run(values: list[float], target_points: int) -> dict:
    """标准入口（A10 要求），转发到 minmax_downsample。"""
    return minmax_downsample(values, target_points)
