"""算法漂移检测（成熟统计方法封装，非手写野算法）。

方法：scipy.stats.ks_2samp 比较参考分布与当前分布；或 PSI（群体稳定性指数）。
- 不引 MLOps 平台；超阈值只输出 needs_retrain 标记，由上层决定是否重训；
- 样本不足返回 null + reason，禁止得出结论；
- 阈值走参数（默认 0.2），不写死在代码逻辑里。
"""

from __future__ import annotations

import numpy as np
from scipy import stats

MIN_SAMPLES = 5
DEFAULT_ALPHA = 0.05
DEFAULT_PSI_THRESHOLD = 0.2


def _psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """群体稳定性指数：分箱后比较占比分布。"""
    edges = np.linspace(float(reference.min()), float(reference.max()) + 1e-9, bins + 1)
    ref_pct = np.histogram(reference, bins=edges)[0] / reference.size
    cur_pct = np.histogram(current, bins=edges)[0] / current.size
    ref_pct = np.clip(ref_pct, 1e-6, None)
    cur_pct = np.clip(cur_pct, 1e-6, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def run(payload: dict, params: dict | None = None) -> dict:
    params = params or {}
    method = params.get("method", "ks")
    reference = np.asarray(payload.get("reference") or [], dtype=float)
    current = np.asarray(payload.get("current") or [], dtype=float)

    if reference.size < MIN_SAMPLES or current.size < MIN_SAMPLES:
        return {"statistic": None, "threshold": None, "needs_retrain": False,
                "reason": f"样本不足（ref={reference.size}, cur={current.size}，最小 {MIN_SAMPLES}，null_reason=insufficient_data）"}

    if method == "psi":
        threshold = float(params.get("threshold", DEFAULT_PSI_THRESHOLD))
        statistic = _psi(reference, current)
        detail = {"method": "psi", "reference_n": int(reference.size), "current_n": int(current.size)}
    else:
        alpha = float(params.get("alpha", DEFAULT_ALPHA))
        threshold = alpha  # p 值 < alpha 视为分布显著不同
        ks = stats.ks_2samp(reference, current)
        statistic = round(float(ks.statistic), 6)
        p_value = round(float(ks.pvalue), 6)
        detail = {"method": "ks_2samp", "p_value": p_value,
                  "reference_n": int(reference.size), "current_n": int(current.size)}

    needs_retrain = bool(statistic > threshold) if method == "psi" else bool(detail["p_value"] < threshold)
    return {
        "statistic": round(statistic, 6),
        "threshold": threshold,
        "needs_retrain": needs_retrain,
        "method": method,
        "detail": detail,
    }
