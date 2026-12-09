"""预测性维护绩效评价（GB/T 45507-2025 技术效果 + 经济收益口径）。

纯函数：输入已验证的诊断/标签列表，输出预警率 / 准确率 / 漏报率 / ROI。
- 公式来自解读文章对 GB/T 45507-2025 的应用框架（正文按维护成本/效果/效率维度）；
- 评价基准（优秀/良好/需改进）为参考线，不作代码硬阈值，只作 level 标注；
- 数据不足返回 null + reason，禁止补零或虚构。
"""

from __future__ import annotations

# 参考基准（来自解读文章，非标准正文强制阈值）——只用于等级标注
BENCHMARKS = {
    "warning_rate": {"excellent": 85.0, "good": 70.0},
    "accuracy": {"excellent": 90.0, "good": 75.0},
    "miss_rate": {"excellent": 5.0, "good": 15.0},  # 越低越好
}


def _level(value: float, bench: dict, lower_is_better: bool = False) -> str:
    if lower_is_better:
        return "excellent" if value <= bench["excellent"] else ("good" if value <= bench["good"] else "needs_improvement")
    return "excellent" if value >= bench["excellent"] else ("good" if value >= bench["good"] else "needs_improvement")


def _rate(numer: int, denom: int) -> float | None:
    return round(100.0 * numer / denom, 2) if denom > 0 else None


def run(payload: dict, params: dict | None = None) -> dict:
    params = params or {}
    # labels: [{verdict: true_fault|false_alarm|missed, was_warned: bool}]
    labels = payload.get("labels") or []
    if not labels:
        return {"warning_rate": None, "accuracy": None, "miss_rate": None,
                "level": {}, "reason": "无已验证标签（null_reason=no_verified_labels）"}

    true_faults = [x for x in labels if x.get("verdict") == "true_fault"]
    false_alarms = [x for x in labels if x.get("verdict") == "false_alarm"]
    missed = [x for x in labels if x.get("verdict") == "missed"]
    warned_true = [x for x in true_faults if x.get("was_warned", True)]

    # 故障预警率 = 预警发现并验证的潜在故障 / (预警发现 + 未预警突发故障)
    warning_rate = _rate(len(warned_true), len(warned_true) + len(missed))
    # 诊断准确率 = 确认为真实故障的报警 / 全部报警
    accuracy = _rate(len(true_faults), len(true_faults) + len(false_alarms))
    # 漏报率 = 未预警即发生故障 / 实际总故障
    miss_rate = _rate(len(missed), len(true_faults) + len(missed))

    levels = {}
    if warning_rate is not None:
        levels["warning_rate"] = _level(warning_rate, BENCHMARKS["warning_rate"])
    if accuracy is not None:
        levels["accuracy"] = _level(accuracy, BENCHMARKS["accuracy"])
    if miss_rate is not None:
        levels["miss_rate"] = _level(miss_rate, BENCHMARKS["miss_rate"], lower_is_better=True)

    # ROI 参数化：避免损失 + 维修成本降低 - 投入，除以投入
    econ = params.get("economics") or {}
    roi = None
    if econ:
        avoided = float(econ.get("avoided_loss", 0.0))
        saved = float(econ.get("maintenance_saving", 0.0))
        invest = float(econ.get("investment", 0.0))
        if invest > 0:
            roi = round(100.0 * (avoided + saved - invest) / invest, 2)

    return {
        "warning_rate": warning_rate,
        "accuracy": accuracy,
        "miss_rate": miss_rate,
        "level": levels,
        "roi": roi,
        "counts": {"true_fault": len(true_faults), "false_alarm": len(false_alarms), "missed": len(missed)},
        "benchmark_source": "解读文章对 GB/T 45507-2025 的应用框架（参考线，非正文强制阈值）",
        "economics_source": "参数化演示假设值" if econ else None,
    }
