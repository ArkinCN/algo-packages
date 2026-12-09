"""频域特征与包络解调（ISO 13374 DM 输出）。

标准实现：scipy.signal.welch（PSD）+ numpy.fft（幅值谱）+ scipy.signal.hilbert（包络）。
轴承早期故障核心：包络谱在 BPFO 附近出现峰（包络 / 低频谱线能量比）。
纯函数、成熟库；缺数据返回 null + reason。
"""

from __future__ import annotations

import numpy as np
from scipy import signal

MIN_SAMPLES = 32
TOP_PEAKS = 5


def _top_fft_peaks(arr: np.ndarray, fs: float) -> list[dict]:
    n = arr.size
    spec = np.abs(np.fft.rfft(arr))
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    # 去掉直流分量
    spec[0] = 0.0
    idx = np.argsort(spec)[-TOP_PEAKS:][::-1]
    return [
        {"freq_hz": round(float(freqs[i]), 2), "amplitude": round(float(spec[i]), 4)}
        for i in idx
    ]


def run(payload: dict, params: dict | None = None) -> dict:
    params = params or {}
    values = payload.get("values") or []
    fs = float(payload.get("fs", params.get("fs", 0)))

    if len(values) < MIN_SAMPLES:
        return {"reason": "样本不足（null_reason=insufficient_data）"}
    if fs <= 0:
        return {"reason": "采样率无效（null_reason=invalid_fs）"}

    arr = np.asarray(values, dtype=float)
    if np.any(~np.isfinite(arr)):
        return {"reason": "含非有限值（null_reason=non_finite）"}

    arr = arr - np.mean(arr)

    # 1) 幅值谱主峰
    fft_peaks = _top_fft_peaks(arr, fs)

    # 2) PSD（Welch）谱重心
    freqs, psd = signal.welch(arr, fs=fs, nperseg=min(1024, arr.size))
    total = float(np.sum(psd))
    centroid = float(np.sum(freqs * psd) / total) if total > 0 else 0.0

    # 3) 频带能量分布（低频 <100Hz / 中频 100-1000Hz / 高频 >1000Hz）
    def band_energy(lo: float, hi: float) -> float:
        mask = (freqs >= lo) & (freqs < hi)
        return float(np.sum(psd[mask]))

    bands = {
        "low_0_100hz": round(band_energy(0, 100), 4),
        "mid_100_1000hz": round(band_energy(100, 1000), 4),
        "high_1000hz_plus": round(band_energy(1000, fs / 2), 4),
    }

    # 4) 包络解调：Hilbert 包络 → 包络谱 → 检测 BPFO 附近能量比
    #    标准做法：先在共振频带（默认 2000–4000Hz）带通，再取包络，再求包络谱。
    envelope_ratio: float | None = None
    bpfo = payload.get("bpfo") or params.get("bpfo")
    if bpfo:
        res_low = float(params.get("res_low", 2000.0))
        res_high = float(params.get("res_high", min(4000.0, fs / 2 * 0.98)))
        nyq = fs / 2.0
        res_low = max(0.1, min(res_low, nyq * 0.95))
        res_high = max(res_low + 1.0, min(res_high, nyq * 0.99))
        if res_high > res_low:
            sos = signal.butter(4, [res_low / nyq, res_high / nyq], btype="bandpass", output="sos")
            res_band = signal.sosfiltfilt(sos, arr)
        else:
            res_band = arr
        analytic = signal.hilbert(res_band)
        envelope = np.abs(analytic)
        envelope = envelope - np.mean(envelope)
        env_spec = np.abs(np.fft.rfft(envelope))
        env_freqs = np.fft.rfftfreq(envelope.size, d=1.0 / fs)
        total_env = float(np.sum(env_spec))
        if total_env > 0:
            lo, hi = bpfo * 0.95, bpfo * 1.05
            mask = (env_freqs >= lo) & (env_freqs <= hi)
            envelope_ratio = round(float(np.sum(env_spec[mask]) / total_env), 4)

    return {
        "fft_peaks": fft_peaks,
        "psd_centroid": round(centroid, 2),
        "band_energy": bands,
        "envelope_bpfo_ratio": envelope_ratio,
        "reason": "频域特征与包络解调完成",
    }
