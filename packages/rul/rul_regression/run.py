"""剩余寿命 RUL 回归（ISO 13374 PA 阶段）。

方法：对健康指标 HI 时序做线性回归拟合退化趋势，外推到失效阈值（默认 HI=40），
得到剩余时间；用残差标准误计算 95% 预测区间，导出 RUL 置信区间。
标准实现：numpy.polyfit / scipy.stats。样本不足或趋势不劣化返回 null + reason。
"""

from __future__ import annotations

import numpy as np

MIN_POINTS = 5
DEFAULT_THRESHOLD = 40.0
CONFIDENCE_Z = 1.96  # 95%


def _linear_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """返回 (slope, intercept, residual_std)。"""
    slope, intercept = np.polyfit(x, y, 1)
    y_hat = slope * x + intercept
    residuals = y - y_hat
    dof = max(1, len(x) - 2)
    residual_std = float(np.sqrt(np.sum(residuals ** 2) / dof))
    return float(slope), float(intercept), residual_std


def run(payload: dict, params: dict | None = None) -> dict:
    params = params or {}
    hi_series = payload.get("hi_series") or []
    model = params.get("model", "linear")
    threshold = float(params.get("threshold", DEFAULT_THRESHOLD))

    if len(hi_series) < MIN_POINTS:
        return {"rul": None, "unit": "step", "confidence_interval": None, "model": model,
                "reason": f"HI 序列不足（{len(hi_series)}<{MIN_POINTS}，null_reason=insufficient_data）"}

    y = np.asarray(hi_series, dtype=float)
    if np.any(~np.isfinite(y)):
        return {"rul": None, "unit": "step", "confidence_interval": None, "model": model,
                "reason": "HI 含非有限值（null_reason=non_finite）"}

    timestamps = payload.get("timestamps")
    x = np.asarray(timestamps, dtype=float) if timestamps else np.arange(y.size, dtype=float)

    # 指数模型：对 HI 取对数后线性拟合（适用于加速劣化）
    if model == "exponential":
        eps = 1e-6
        y_fit = np.log(np.clip(y, eps, None))
        slope, intercept, resid = _linear_fit(x, y_fit)
        if slope >= 0:
            return {"rul": None, "unit": "step", "confidence_interval": None, "model": model,
                    "reason": "HI 未呈劣化趋势（指数斜率≥0，null_reason=no_degradation）"}
        t_fail = (np.log(max(threshold, eps)) - intercept) / slope
        rul = float(t_fail - x[-1])
    else:
        slope, intercept, resid = _linear_fit(x, y)
        if slope >= 0:
            return {"rul": None, "unit": "step", "confidence_interval": None, "model": model,
                    "reason": "HI 未呈劣化趋势（线性斜率≥0，null_reason=no_degradation）"}
        t_fail = (threshold - intercept) / slope
        rul = float(t_fail - x[-1])

    # RUL 对斜率的敏感度：d(RUL)/d(slope) = -(threshold - intercept)/slope²
    se_slope = resid / (np.sqrt(np.sum((x - x.mean()) ** 2)) or 1.0)
    span = CONFIDENCE_Z * abs((threshold - intercept) / (slope ** 2)) * se_slope

    rul = max(0.0, rul)
    ci_low = max(0.0, rul - span)
    ci_high = rul + span

    return {
        "rul": round(rul, 2),
        "unit": "step",
        "confidence_interval": [round(ci_low, 2), round(ci_high, 2)],
        "model": model,
        "reason": f"{model} 退化外推，HI 达阈值 {threshold} 前剩余 {rul:.1f} 步",
    }
