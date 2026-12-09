"""短时傅里叶变换（STFT）。

来源：地铁 aicube-demo dsp/algorithm.py（2026-11-30 源码实测）。
原系统口径：hann 窗，nperseg=256 / noverlap=128 / nfft=256，scaling="spectrum"。

算法边界（不伪造）：
- 直接调 scipy.signal.stft，不重写算法。
- scaling="spectrum" 表示输出**幅值谱**（非能量谱、非功率谱）——与原系统一致。
- 原系统三参数 256/128/256 作为默认值，可覆盖。
"""
from __future__ import annotations

import numpy as np
from scipy import signal

DEFAULT_NPERSEG = 256
DEFAULT_NOVERLAP = 128
DEFAULT_NFFT = 256
DEFAULT_WINDOW = "hann"
DEFAULT_SCALING = "spectrum"


def run(
    values: list[float],
    fs: float,
    nperseg: int = DEFAULT_NPERSEG,
    noverlap: int = DEFAULT_NOVERLAP,
    nfft: int = DEFAULT_NFFT,
    window: str = DEFAULT_WINDOW,
    scaling: str = DEFAULT_SCALING,
) -> dict:
    """标准入口：计算 STFT，返回频率轴、时间轴与幅值谱。

    Output:
        freqs: list[float] — 频率轴 Hz
        times: list[float] — 时间轴 s
        magnitude: list[list[float]] — 幅值谱（频率 × 时间）
        shape: list[int] — [频点数, 时间帧数]
        warnings: list[str]
    """
    warnings: list[str] = [f"scaling={scaling}（幅值谱，非能量谱/功率谱）"]
    arr = np.asarray(values, dtype=float)

    if arr.ndim != 1 or arr.size == 0:
        return {"freqs": [], "times": [], "magnitude": [], "shape": [0, 0],
                "status": "invalid_input",
                "warnings": warnings + ["输入必须是非空一维序列"]}
    if fs <= 0:
        return {"freqs": [], "times": [], "magnitude": [], "shape": [0, 0],
                "status": "invalid_fs", "warnings": warnings + ["fs 必须 > 0"]}

    # 序列短于窗长时自动缩小窗长，避免 scipy 报错（降级而非中断）
    effective_nperseg = min(nperseg, arr.size)
    if effective_nperseg < nperseg:
        warnings.append(f"采样点 {arr.size} < nperseg {nperseg}，窗长自动降为 {effective_nperseg}")
    effective_noverlap = min(noverlap, effective_nperseg - 1)
    effective_nfft = max(nfft, effective_nperseg)

    freqs, times, Zxx = signal.stft(
        arr, fs=fs, window=window,
        nperseg=effective_nperseg, noverlap=effective_noverlap,
        nfft=effective_nfft, scaling=scaling,
    )
    magnitude = np.abs(Zxx)

    return {
        "freqs": [round(float(f), 4) for f in freqs],
        "times": [round(float(t), 6) for t in times],
        "magnitude": [[round(float(v), 6) for v in col] for col in magnitude.T],
        "shape": [int(magnitude.shape[0]), int(magnitude.shape[1])],
        "status": "ok",
        "warnings": warnings,
    }
