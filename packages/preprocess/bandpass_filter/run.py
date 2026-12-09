"""Butterworth 带通滤波 + 去均值（ISO 13374 DM 阶段）。

标准实现：scipy.signal.butter + sosfiltfilt（零相位，避免相位失真）。
纯函数、成熟库、不重写算法；缺数据返回空 + reason。
"""

from __future__ import annotations

import numpy as np
from scipy import signal

DEFAULT_LOW_HZ = 10.0
DEFAULT_HIGH_HZ = 1000.0
FILTER_ORDER = 4


def run(payload: dict, params: dict | None = None) -> dict:
    params = params or {}
    values = payload.get("values") or []
    fs = float(payload.get("fs", params.get("fs", 0)))

    if not values:
        return {"values": [], "n": 0, "reason": "无输入数据（null_reason=no_data）"}
    if fs <= 0:
        return {"values": [], "n": 0, "reason": "采样率无效（null_reason=invalid_fs）"}

    arr = np.asarray(values, dtype=float)
    if np.any(~np.isfinite(arr)):
        return {"values": [], "n": 0, "reason": "含非有限值（null_reason=non_finite）"}

    low = float(params.get("low", DEFAULT_LOW_HZ))
    high = float(params.get("high", DEFAULT_HIGH_HZ))
    nyq = fs / 2.0
    # 边界保护：截止频率必须在 (0, Nyquist)
    low = max(0.1, min(low, nyq * 0.99))
    high = max(low + 0.1, min(high, nyq * 0.99))

    mean_val = float(np.mean(arr))
    centered = arr - mean_val

    sos = signal.butter(FILTER_ORDER, [low / nyq, high / nyq], btype="bandpass", output="sos")
    filtered = signal.sosfiltfilt(sos, centered)

    return {
        "values": filtered.tolist(),
        "removed_mean": round(mean_val, 4),
        "n": int(filtered.size),
        "reason": f"带通 {low:.1f}-{high:.1f}Hz @ fs={fs:.0f}Hz，已去均值",
    }
