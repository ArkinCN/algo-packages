"""health_score / healthy_code 映射与告警判定。

来源：冲压边缘端 PHM（云端消费契约 production/monitoring.py，2026-11-30 实测）。
原系统口径：
- 每件产品输出 health_score（0–100）+ healthy_code + 故障链
- 分类：normal / abnormal / unknown 三类
- **health_score ≤ 60 触发显示告警**

算法边界（诚实标注）：
- **边缘端源码未获取**（SSH 密码拒绝），区间边界（>60 正常、≤60 告警）来自接口实测与云端消费契约。
  60 是明确的阈值；但"normal/abnormal/unknown"三类的精确分数边界**材料未给出**，
  本包因此只做**明确的 60 告警判定**，三分类交由调用方按场景配置，不臆造边界。
"""
from __future__ import annotations

ALARM_THRESHOLD = 60.0
STATE_ALARM = "alarm"
STATE_OK_BY_THRESHOLD = "ok"


def run(health_score: float, threshold: float = ALARM_THRESHOLD) -> dict:
    """标准入口：由 health_score 判定是否告警。

    Args:
        health_score: 0–100 健康分。
        threshold: 告警阈值（原系统 60，可配置）。

    Output:
        health_score: 归一后的分数
        healthy_code: "alarm" / "ok_by_threshold"
        alarm: bool — 是否触发告警
        threshold: 使用的阈值
        status / warnings
    """
    warnings: list[str] = [
        "阈值口径：health_score ≤ 阈值触发告警（原系统阈值 60，2026-11-30 接口实测）",
        "三分类（normal/abnormal/unknown）的分数边界材料未给出，本包不臆造",
    ]
    try:
        score = float(health_score)
    except (TypeError, ValueError):
        return {"health_score": None, "healthy_code": None, "alarm": None,
                "threshold": threshold, "status": "invalid_input",
                "warnings": warnings + ["health_score 必须是数值"]}

    if not (0 <= score <= 100):
        clamped = min(100.0, max(0.0, score))
        warnings.append(f"health_score {score} 超出 0–100，已截断为 {clamped}")
        score = clamped

    alarm = score <= threshold
    return {
        "health_score": round(score, 2),
        "healthy_code": STATE_ALARM if alarm else STATE_OK_BY_THRESHOLD,
        "alarm": alarm,
        "threshold": threshold,
        "status": "ok",
        "warnings": warnings,
    }
