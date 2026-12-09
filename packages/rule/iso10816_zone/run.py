"""ISO 10816-3 振动速度 RMS 区域判定（SD 状态检测阶段）。

标准阈值（机器组别 I：功率 ≤15kW，刚性安装）：
  A 良好   ≤ 1.8 mm/s
  B 满意   1.8 – 4.5
  C 不满意 4.5 – 11.2
  D 不可接受 > 11.2
阈值来源 standards.md，不拍脑袋。可被 params.thresholds 覆盖以适配其他机器组别。
"""

from __future__ import annotations

# 默认阈值（mm/s）；真实项目按机器组别查表覆盖
ZONE_A_MAX = 1.8
ZONE_B_MAX = 4.5
ZONE_C_MAX = 11.2

ZONE_META = {
    "A": ("info", "良好：新交付设备水平，正常运行"),
    "B": ("info", "满意：可长期运行，常规监测"),
    "C": ("warning", "不满意：不宜长期运行，计划维护"),
    "D": ("critical", "不可接受：可能损坏设备，立即停机检查"),
}


def run(payload: dict, params: dict | None = None) -> dict:
    params = params or {}
    rms = payload.get("rms_mm_s")
    if rms is None:
        return {"zone": "A", "severity": "info", "recommendation": "无 RMS 数据（null_reason=no_data）",
                "thresholds": _thresholds(params)}

    rms = float(rms)
    a_max = float(params.get("zone_a_max", ZONE_A_MAX))
    b_max = float(params.get("zone_b_max", ZONE_B_MAX))
    c_max = float(params.get("zone_c_max", ZONE_C_MAX))

    if rms <= a_max:
        zone = "A"
    elif rms <= b_max:
        zone = "B"
    elif rms <= c_max:
        zone = "C"
    else:
        zone = "D"

    severity, rec = ZONE_META[zone]
    return {
        "zone": zone,
        "severity": severity,
        "recommendation": f"ISO 10816 区域 {zone}（RMS {rms:.2f} mm/s）— {rec}",
        "thresholds": {"A_max": a_max, "B_max": b_max, "C_max": c_max},
    }


def _thresholds(params: dict) -> dict:
    return {
        "A_max": float(params.get("zone_a_max", ZONE_A_MAX)),
        "B_max": float(params.get("zone_b_max", ZONE_B_MAX)),
        "C_max": float(params.get("zone_c_max", ZONE_C_MAX)),
    }
