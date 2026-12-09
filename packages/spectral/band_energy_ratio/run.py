"""频段系数平方和占比（地铁 DSP 实测算法封装）。

来源：aicube-demo dsp/algorithm.py（2026-11-30 源码实测）。
原逻辑：对 STFT 系数取平方和，计算目标频段占比。

算法边界（诚实标注，来自原系统口径）：
- 这是**频谱系数平方和占比**，不是物理能量、不是概率。
- 不做归一化成概率分布（原系统明确不这么叫）。
- 频率分辨率由 fs/nfft 决定，需调用方传入 fs。
"""
from __future__ import annotations

import numpy as np


def band_ratio(
    spectrum: np.ndarray,
    freqs: np.ndarray,
    low_hz: float,
    high_hz: float,
) -> float:
    """计算目标频段系数平方和占全频段平方和的比例。

    Args:
        spectrum: STFT 系数幅值（二维或一维，沿频率轴求和）。
        freqs: 与 spectrum 频率轴对应的频率数组。
        low_hz / high_hz: 目标频段（含边界）。

    Returns:
        占比 [0,1]；全频段平方和为 0 时返回 nan（不补零）。
    """
    spec = np.asarray(spectrum, dtype=float)
    freq_arr = np.asarray(freqs, dtype=float)
    if spec.ndim == 0 or freq_arr.ndim != 1:
        return float("nan")

    # 多维谱（频率 × 时间）：沿非频率轴求和，得到每个频点的能量代理
    if spec.ndim > 1:
        axis = tuple(i for i in range(spec.ndim) if i != 0)
        power = np.sum(spec**2, axis=axis)
    else:
        power = spec**2

    if power.shape[0] != freq_arr.shape[0]:
        return float("nan")

    total = float(np.sum(power))
    if total == 0 or np.isnan(total):
        return float("nan")

    in_band = (freq_arr >= low_hz) & (freq_arr <= high_hz)
    return float(np.sum(power[in_band]) / total)


def run(
    spectrum: list[list[float]],
    freqs: list[float],
    low_hz: float,
    high_hz: float,
) -> dict:
    """标准入口：传入频谱与频率轴，返回目标频段占比。"""
    warnings: list[str] = ["指标口径：频谱系数平方和占比（非物理能量、非概率）"]
    if high_hz <= low_hz:
        return {
            "ratio": None, "low_hz": low_hz, "high_hz": high_hz,
            "status": "invalid_band", "warnings": warnings + ["high_hz 必须 > low_hz"],
        }

    ratio = band_ratio(spectrum, freqs, low_hz, high_hz)
    if np.isnan(ratio):
        return {
            "ratio": None, "low_hz": low_hz, "high_hz": high_hz,
            "status": "insufficient_data",
            "warnings": warnings + ["频谱为空或全零，无法计算占比"],
        }

    return {
        "ratio": round(ratio, 6),
        "low_hz": low_hz,
        "high_hz": high_hz,
        "status": "ok",
        "warnings": warnings,
    }
