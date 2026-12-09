"""周期一致性 / 频率 / 占空比。

来源：OmniTest hardware/py/scope_capture.py（2026-11-30 源码实测）。
原系统口径："周期一致性 ±20%；频率与占空比"。

算法边界（不伪造）：
- 周期一致性：相邻周期相对偏差超过 ±20% 记为不一致（20% 是原系统实测阈值，作为参数）。
- 频率：由周期中位数取倒数（不是 FFT 主峰，原系统按脉冲周期算）。
- 占空比：高电平时长 / 周期。
"""
from __future__ import annotations

import numpy as np

DEFAULT_PERIOD_TOLERANCE = 0.20


def detect_periods(values: list[float], level: float | None = None) -> list[int]:
    """用中点电平检上升沿，返回相邻上升沿间隔（周期，单位：采样点）。"""
    arr = np.asarray(values, dtype=float)
    if arr.size < 3:
        return []
    threshold = (np.nanmax(arr) + np.nanmin(arr)) / 2.0 if level is None else float(level)

    # 上升沿：前一点 <= 阈值，当前点 > 阈值
    rising = np.where((arr[:-1] <= threshold) & (arr[1:] > threshold))[0] + 1
    if rising.size < 2:
        return []
    return [int(rising[i + 1] - rising[i]) for i in range(rising.size - 1)]


def run(
    values: list[float],
    fs: float,
    level: float | None = None,
    tolerance: float = DEFAULT_PERIOD_TOLERANCE,
) -> dict:
    """标准入口：计算周期一致性、频率、占空比。

    Output:
        periods_samples: list[int] — 周期（采样点）
        period_median_samples: int|null
        frequency_hz: float|null — 由周期中位数取倒数 × fs
        duty_cycle: float|null — 高电平占比
        consistency: float|null — 落在 ±tolerance 内的周期占比
        is_consistent: bool|null — consistency == 1.0 才算一致
        warnings
    """
    warnings: list[str] = []
    arr = np.asarray(values, dtype=float)

    if arr.ndim != 1 or arr.size < 3:
        return {"periods_samples": [], "period_median_samples": None,
                "frequency_hz": None, "duty_cycle": None,
                "consistency": None, "is_consistent": None,
                "status": "insufficient_data",
                "warnings": ["至少需要 3 个采样点"]}
    if fs <= 0:
        return {"periods_samples": [], "period_median_samples": None,
                "frequency_hz": None, "duty_cycle": None,
                "consistency": None, "is_consistent": None,
                "status": "invalid_fs", "warnings": ["fs 必须 > 0"]}

    periods = detect_periods(arr, level)
    if len(periods) < 2:
        return {"periods_samples": periods, "period_median_samples": None,
                "frequency_hz": None, "duty_cycle": None,
                "consistency": None, "is_consistent": None,
                "status": "insufficient_periods",
                "warnings": [f"只检出 {len(periods)} 个完整周期，无法评估一致性"]}

    med = float(np.median(periods))
    lo, hi = med * (1 - tolerance), med * (1 + tolerance)
    in_tol = [p for p in periods if lo <= p <= hi]
    consistency = len(in_tol) / len(periods)

    # 占空比：高于中点电平的采样点占比（原系统按电平判高/低）
    threshold = (np.nanmax(arr) + np.nanmin(arr)) / 2.0 if level is None else float(level)
    duty = float(np.mean(arr > threshold))

    if consistency < 1.0:
        warnings.append(f"{len(periods) - len(in_tol)} 个周期超出 ±{int(tolerance*100)}% 容差")

    return {
        "periods_samples": periods,
        "period_median_samples": int(med),
        "frequency_hz": round(fs / med, 4) if med > 0 else None,
        "duty_cycle": round(duty, 4),
        "consistency": round(consistency, 4),
        "is_consistent": bool(consistency == 1.0),
        "status": "ok",
        "warnings": warnings,
    }
