"""故障链 scores 聚合。

来源：冲压边缘端 PHM（云端契约 production/monitoring.py，2026-11-30 实测）。
原系统口径："每件产品输出 health_score + healthy_code + **故障链 chain_code / scores**"。

算法边界（诚实标注）：
- 边缘端源码未获取（SSH 密码拒绝），**链内聚合公式材料未给出**。
- 因此本包只做**材料能支撑的部分**：
  ① 按 chain_code 分组；② 组内取**最大值**（最严重项决定链条等级）；
  ③ 输出排序后的链条清单。这是"最严重决定整体"的通用口径，**不是**原系统精确公式。
- **不做**：加权求和、乘积、软投票等——无依据不臆造（会在 warnings 里声明）。
- 调用方可传入 `formula` 选择：`max`（默认）/ `mean`，但须自行承担口径责任。
"""
from __future__ import annotations

import numpy as np

FORMULA_MAX = "max"
FORMULA_MEAN = "mean"
VALID_FORMULAS = (FORMULA_MAX, FORMULA_MEAN)


def run(items: list[dict], formula: str = FORMULA_MAX) -> dict:
    """标准入口：按 chain_code 聚合故障分数。

    Args:
        items: [{"chain_code": "C1", "scores": [30, 80, 55]}, ...]
               或 [{"chain_code": "C1", "score": 80}, ...]
        formula: max（默认，最严重项决定）/ mean

    Output:
        chains: list[dict] — 每条链 {chain_code, aggregated_score, item_count, max_item}
        chain_count: int
        worst_chain: dict|null — 聚合分最高的链
        status / warnings
    """
    warnings: list[str] = [
        "边缘端源码未获取，链内聚合公式材料未给出；默认 max（最严重决定整体）为通用口径，非原系统精确公式",
    ]
    if formula not in VALID_FORMULAS:
        return {"chains": [], "chain_count": 0, "worst_chain": None,
                "status": "invalid_formula",
                "warnings": warnings + [f"formula 必须是 {VALID_FORMULAS} 之一，收到 {formula!r}"]}

    if not items:
        return {"chains": [], "chain_count": 0, "worst_chain": None,
                "status": "insufficient_data",
                "warnings": warnings + ["无故障项"]}

    grouped: dict[str, list[float]] = {}
    dropped = 0
    for it in items:
        if not isinstance(it, dict):
            dropped += 1
            continue
        code = it.get("chain_code", it.get("chain"))
        if not code:
            dropped += 1
            continue
        # scores 可以是列表或单值
        raw_scores = it.get("scores")
        if raw_scores is None:
            single = it.get("score")
            raw_scores = [single] if single is not None else []
        values: list[float] = []
        for s in raw_scores if isinstance(raw_scores, (list, tuple)) else [raw_scores]:
            try:
                values.append(float(s))
            except (TypeError, ValueError):
                dropped += 1
        if values:
            grouped.setdefault(str(code), []).extend(values)

    if not grouped:
        return {"chains": [], "chain_count": 0, "worst_chain": None,
                "status": "insufficient_data",
                "warnings": warnings + [f"无可解析的 chain_code/分数（丢弃 {dropped} 项）"]}

    if dropped:
        warnings.append(f"丢弃 {dropped} 个无法解析的项")

    chains: list[dict] = []
    for code, scores in grouped.items():
        arr = np.asarray(scores, dtype=float)
        agg = float(np.max(arr)) if formula == FORMULA_MAX else float(np.mean(arr))
        chains.append({
            "chain_code": code,
            "aggregated_score": round(agg, 2),
            "item_count": int(arr.size),
            "max_item": round(float(np.max(arr)), 2),
            "mean_item": round(float(np.mean(arr)), 2),
        })

    chains.sort(key=lambda c: c["aggregated_score"], reverse=True)
    worst = chains[0]

    return {
        "chains": chains,
        "chain_count": len(chains),
        "worst_chain": worst,
        "formula": formula,
        "status": "ok",
        "warnings": warnings,
    }
