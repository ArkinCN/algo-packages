"""规则化交叉验证（根因追溯，非自治 Agent）。

输入：多模态对齐窗口（振动/电流/温度/工况事件的归一化指标）+ 振动异常判定。
输出：倾向性判断（轴承故障 / 负载变化 / 数据不足）+ 证据充分度 + 每条证据。
纪律：
- 不编造未提供的证据；缺哪个物理量就如实标"未提供"；
- 只输出"倾向"，不下绝对结论；证据不足时 confidence 降低并说明；
- 规则阈值走参数，不写死。
"""

from __future__ import annotations


def run(payload: dict, params: dict | None = None) -> dict:
    params = params or {}
    vib_abnormal = bool(payload.get("vibration_abnormal", False))
    current_spike = payload.get("current_spike_ratio")   # 电流突增比（相对基线）
    temp_rise = payload.get("temperature_rise_c")        # 温升
    material_change = bool(payload.get("material_change", False))  # 换料/工况事件

    current_th = float(params.get("current_spike_threshold", 0.3))
    temp_th = float(params.get("temperature_rise_threshold", 5.0))

    evidence: list[dict] = []
    provided = 0
    if current_spike is not None:
        provided += 1
        evidence.append({"source": "current", "value": current_spike,
                         "signal": "spike" if current_spike >= current_th else "normal"})
    else:
        evidence.append({"source": "current", "value": None, "signal": "未提供"})
    if temp_rise is not None:
        provided += 1
        evidence.append({"source": "temperature", "value": temp_rise,
                         "signal": "rise" if temp_rise >= temp_th else "normal"})
    else:
        evidence.append({"source": "temperature", "value": None, "signal": "未提供"})
    if material_change:
        provided += 1
        evidence.append({"source": "workorder_event", "value": True, "signal": "material_change"})

    current_normal = current_spike is not None and current_spike < current_th
    temp_normal = temp_rise is not None and temp_rise < temp_th

    if vib_abnormal and current_normal and temp_normal:
        tendency = "bearing_fault_suspected"
        confidence = 0.75 if provided >= 2 else 0.5
        reason = "振动异常但电流/温度正常，排除明显负载突变，倾向轴承类故障"
    elif vib_abnormal and (not current_normal or material_change):
        tendency = "load_change_suspected"
        confidence = 0.6 if provided >= 2 else 0.4
        reason = "振动异常伴随电流突增/换料事件，倾向负载变化而非轴承故障"
    elif not vib_abnormal:
        tendency = "no_vibration_anomaly"
        confidence = 0.9
        reason = "振动未判异常，无需根因追溯"
    else:
        tendency = "insufficient_evidence"
        confidence = 0.3
        reason = "多模态证据不足，不下倾向性结论"

    sufficiency = "sufficient" if provided >= 2 else "insufficient"
    return {
        "tendency": tendency,
        "confidence": confidence,
        "evidence_sufficiency": sufficiency,
        "evidence": evidence,
        "reason": reason,
        "disclaimer": "规则化交叉验证输出倾向性判断，非自动诊断结论，需人工确认",
    }
