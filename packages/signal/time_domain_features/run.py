"""时域无量纲特征（ISO 13374 DM 输出，供 HA 融合）。

标准实现：numpy 统计 + scipy.stats.kurtosis。不重写统计量定义。
缺数据返回 null + reason，不补零。
"""

from __future__ import annotations

import numpy as np
from scipy import stats

MIN_SAMPLES = 8


def run(payload: dict, params: dict | None = None) -> dict:
    values = payload.get("values") or []
    if len(values) < MIN_SAMPLES:
        return {"n": len(values), "reason": "样本不足（null_reason=insufficient_data）"}

    arr = np.asarray(values, dtype=float)
    if np.any(~np.isfinite(arr)):
        return {"n": len(arr), "reason": "含非有限值（null_reason=non_finite）"}

    rms = float(np.sqrt(np.mean(np.square(arr))))
    peak = float(np.max(np.abs(arr)))
    mean_abs = float(np.mean(np.abs(arr)))
    sqrt_mean = float(np.mean(np.sqrt(np.abs(arr))) ** 2)
    kurt = float(stats.kurtosis(arr, fisher=True))

    # 无量纲指标（分母为 0 时安全降级）
    crest = peak / rms if rms > 0 else None
    impulse = peak / mean_abs if mean_abs > 0 else None
    margin = peak / sqrt_mean if sqrt_mean > 0 else None

    return {
        "rms": round(rms, 4),
        "peak": round(peak, 4),
        "kurtosis": round(kurt, 4),
        "crest_factor": round(crest, 4) if crest is not None else None,
        "impulse_factor": round(impulse, 4) if impulse is not None else None,
        "margin_factor": round(margin, 4) if margin is not None else None,
        "n": int(arr.size),
        "reason": "时域特征提取完成",
    }
