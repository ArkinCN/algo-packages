"""多特征融合健康指标 HI（ISO 13374 HA 阶段）。

方法：各特征按行业经验阈值归一化为 0–1 劣化度，加权融合后映射到 0–100 健康度。
权重与归一化区间来自 standards.md / 工程经验，可通过 params 覆盖；不重写算法。
"""

from __future__ import annotations

# 各特征归一化上限（劣化到该值即视为满分劣化 1.0）
RMS_FULL = 11.2          # ISO 10816 D 区上界（mm/s）
KURTOSIS_FULL = 8.0      # 峭度 8 视为强冲击
CREST_FULL = 8.0         # 峰值因子 8 视为强冲击
ENVELOPE_RATIO_FULL = 0.15  # 包络 BPFO 能量占比 15% 视为明显故障
# 权重依据：RMS（ISO 振动烈度）与包络 BPFO 能量比是轴承劣化最可靠的指示；
# 峭度仅在早期稀疏冲击时敏感、低频振动增大后会回落，故权重降低。
WEIGHTS = {"rms": 0.4, "kurtosis": 0.1, "crest": 0.15, "envelope": 0.35}

HEALTHY_MIN = 70.0
WARNING_MIN = 40.0


def _norm(value: float | None, full: float) -> float:
    """劣化度 0–1（0 健康，1 劣化到底）。"""
    if value is None or full <= 0:
        return 0.0
    return max(0.0, min(1.0, float(value) / full))


def run(payload: dict, params: dict | None = None) -> dict:
    params = params or {}
    rms = payload.get("rms_mm_s")
    if rms is None:
        return {"hi": None, "level": "healthy", "reason": "无 RMS 数据（null_reason=no_data）",
                "contributions": {}}

    d_rms = _norm(rms, params.get("rms_full", RMS_FULL))
    d_kurt = _norm(payload.get("kurtosis"), params.get("kurtosis_full", KURTOSIS_FULL))
    d_crest = _norm(payload.get("crest_factor"), params.get("crest_full", CREST_FULL))
    d_env = _norm(payload.get("envelope_bpfo_ratio"),
                  params.get("envelope_full", ENVELOPE_RATIO_FULL))

    w = WEIGHTS
    degradation = (w["rms"] * d_rms + w["kurtosis"] * d_kurt
                   + w["crest"] * d_crest + w["envelope"] * d_env)
    hi = round(100.0 * (1.0 - degradation), 2)

    if hi >= HEALTHY_MIN:
        level = "healthy"
    elif hi >= WARNING_MIN:
        level = "warning"
    else:
        level = "critical"

    return {
        "hi": hi,
        "level": level,
        "contributions": {
            "rms_degradation": round(d_rms, 3),
            "kurtosis_degradation": round(d_kurt, 3),
            "crest_degradation": round(d_crest, 3),
            "envelope_degradation": round(d_env, 3),
        },
        "reason": f"HI={hi}（{level}），劣化度加权融合",
    }
