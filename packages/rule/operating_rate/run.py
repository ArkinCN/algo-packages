"""有界状态机时间聚合 + 加权比率（operating_rate）。

来源：冲压智能管理平台 src/aggregation.py（2026-11-30 源码实测）。
原系统口径："有界状态机时间聚合（running / idle / stopped / unknown）+ 加权比率 + operating_rate"。

算法边界（不伪造）：
- 状态**有界**：只允许 running / idle / stopped / unknown 四种，其他值一律归 unknown。
  这是原系统的"有界"含义——防止脏数据引入新状态。
- 加权比率：按各状态累计时长占比计算。
- operating_rate 口径：**running 时长 / 有效时长**（有效 = 总时长 - unknown），
  与原系统一致（unknown 数据不计入分母，避免数据缺失拉低分母）。
"""
from __future__ import annotations

VALID_STATES = ("running", "idle", "stopped", "unknown")
STATE_RUNNING = "running"
STATE_UNKNOWN = "unknown"


def normalize_state(raw: str | int | None) -> str:
    """把任意输入归一到四个合法状态（有界状态机）。

    原系统运行态编码：1=运行 / 0=停机 / -1=空闲（边缘端口径），也一并映射。
    """
    if raw is None:
        return STATE_UNKNOWN
    # 数字编码映射（冲压边缘端）
    if isinstance(raw, (int, float)) or (isinstance(raw, str) and raw.strip() in ("1", "0", "-1")):
        try:
            code = int(float(raw))
        except (TypeError, ValueError):
            return STATE_UNKNOWN
        return {1: STATE_RUNNING, 0: "stopped", -1: "idle"}.get(code, STATE_UNKNOWN)

    text = str(raw).strip().lower()
    if text in VALID_STATES:
        return text
    # 常见中文/别名映射
    alias = {"运行": STATE_RUNNING, "空转": "idle", "停机": "stopped",
             "run": STATE_RUNNING, "stop": "stopped", "idle": "idle"}
    return alias.get(text, STATE_UNKNOWN)


def run(events: list[dict]) -> dict:
    """标准入口：按事件序列聚合各状态时长并计算 operating_rate。

    Args:
        events: [{"state": "running", "duration_s": 60}, ...]
                或 [{"state": 1, "duration_s": 60}, ...]（数字编码）
                state 缺失/非法 → 归 unknown

    Output:
        durations_s: dict — 四状态累计时长
        total_s: float — 总时长
        effective_s: float — 有效时长（总时长 - unknown）
        ratios: dict — 各状态占比（相对总时长）
        operating_rate: float|null — running / effective_s
        status / warnings
    """
    warnings: list[str] = ["有界状态机：非 running/idle/stopped/unknown 一律归 unknown"]
    durations = {s: 0.0 for s in VALID_STATES}
    normalized = 0
    dropped = 0

    for ev in events or []:
        if not isinstance(ev, dict):
            dropped += 1
            continue
        dur = ev.get("duration_s", ev.get("duration", 0))
        try:
            dur = float(dur)
        except (TypeError, ValueError):
            dropped += 1
            continue
        if dur < 0:
            dropped += 1
            continue
        state = normalize_state(ev.get("state", ev.get("status")))
        durations[state] += dur
        normalized += 1

    if dropped:
        warnings.append(f"{dropped} 条事件缺失或非法 duration，已跳过")

    total = sum(durations.values())
    if total <= 0:
        return {"durations_s": durations, "total_s": 0.0, "effective_s": 0.0,
                "ratios": {s: None for s in VALID_STATES}, "operating_rate": None,
                "status": "insufficient_data",
                "warnings": warnings + ["无有效时长"]}

    effective = total - durations[STATE_UNKNOWN]
    ratios = {s: round(durations[s] / total, 4) for s in VALID_STATES}
    operating_rate = round(durations[STATE_RUNNING] / effective, 4) if effective > 0 else None
    if effective <= 0:
        warnings.append("有效时长为 0（全部 unknown），operating_rate 无法计算")

    return {
        "durations_s": {s: round(v, 2) for s, v in durations.items()},
        "total_s": round(total, 2),
        "effective_s": round(effective, 2),
        "ratios": ratios,
        "operating_rate": operating_rate,
        "event_count": normalized,
        "status": "ok",
        "warnings": warnings,
    }
