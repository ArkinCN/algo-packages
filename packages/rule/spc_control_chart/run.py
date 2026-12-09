"""SPC 控制图（X-bar / I-MR）。

来源：T2 工业常用算法 F 类（阈值规则）——过程健康与制程稳定的核心方法。
方法为标准统计过程控制，不是自造：
- I-MR（单值-移动极差）：适用于单件测量（每批 1 个样本）
- X-bar（均值图）：适用于子组测量（每子组 n 个样本）

算法边界（不伪造）：
- 控制限用 3σ 原则（Shewhart 标准），常数 d2 按子组大小取值（标准表）。
- **不做判异准则的全套（Western Electric 8 条）**——只做最基础的"越界"判异，
  其余规则（连续 7 点上升等）在 warnings 声明未实现，避免假装做了。
- 子组大小 > 10 时 d2 近似值精度下降，在 warnings 声明。
"""
from __future__ import annotations

import numpy as np

CHART_I_MR = "i-mr"
CHART_XBAR = "xbar"
VALID_CHARTS = (CHART_I_MR, CHART_XBAR)

# d2 常数（子组大小 n → d2），标准 SPC 表（n=2..10）
D2_TABLE = {2: 1.128, 3: 1.693, 4: 2.059, 5: 2.326, 6: 2.534,
            7: 2.704, 8: 2.847, 9: 2.970, 10: 3.078}
SIGMA_MULTIPLIER = 3.0


def _imr_chart(values: np.ndarray) -> dict:
    """I-MR 图：单值图 + 移动极差图。"""
    mean = float(np.mean(values))
    mr = np.abs(np.diff(values))
    mr_bar = float(np.mean(mr)) if mr.size else 0.0
    # sigma 用 MR_bar / d2 (n=2 → d2=1.128)
    sigma = mr_bar / D2_TABLE[2] if mr_bar > 0 else 0.0
    ucl, lcl = mean + SIGMA_MULTIPLIER * sigma, mean - SIGMA_MULTIPLIER * sigma
    mr_ucl = D2_TABLE[2] * sigma * SIGMA_MULTIPLIER if sigma > 0 else mr_bar

    idx = np.where((values > ucl) | (values < lcl))[0].astype(int).tolist()
    mr_idx = np.where(mr > mr_ucl)[0].astype(int).tolist() if mr_ucl > 0 else []
    return {
        "chart": CHART_I_MR, "center_line": round(mean, 6),
        "ucl": round(ucl, 6), "lcl": round(lcl, 6),
        "sigma": round(sigma, 6),
        "mr_bar": round(mr_bar, 6), "mr_ucl": round(mr_ucl, 6),
        "out_of_control_indices": idx,
        "mr_out_of_control_indices": mr_idx,
    }


def _xbar_chart(groups: np.ndarray) -> dict:
    """X-bar 图：子组均值图。"""
    n = groups.shape[1]
    means = groups.mean(axis=1)
    grand_mean = float(np.mean(means))
    if n in D2_TABLE:
        sigma_within = float(np.mean(groups.std(axis=1, ddof=1))) / D2_TABLE[n] if n >= 2 else 0.0
        sigma_used = sigma_within
    else:
        # n > 10：d2 无表值，退化为子组内标准差均值（近似）
        sigma_used = float(np.mean(groups.std(axis=1, ddof=1)))
    # 均值图控制限：3σ/√n
    half = SIGMA_MULTIPLIER * sigma_used / np.sqrt(n) if sigma_used > 0 else 0.0
    ucl, lcl = grand_mean + half, grand_mean - half
    idx = np.where((means > ucl) | (means < lcl))[0].astype(int).tolist()
    return {
        "chart": CHART_XBAR, "center_line": round(grand_mean, 6),
        "ucl": round(ucl, 6), "lcl": round(lcl, 6),
        "sigma_within": round(sigma_used, 6), "subgroup_size": int(n),
        "out_of_control_indices": idx,
    }


def run(values: list[float], chart: str = CHART_I_MR, subgroup_size: int = 0) -> dict:
    """标准入口：生成 SPC 控制图并判异。

    Args:
        values: 观测序列（chart=xbar 时按 subgroup_size 切成子组）。
        chart: "i-mr"（单值）或 "xbar"（子组均值）。
        subgroup_size: xbar 图的子组大小；i-mr 忽略。

    Output:
        center_line / ucl / lcl: 控制限
        out_of_control_indices: 越界点索引
        in_control: bool — 是否受控
        status / warnings
    """
    warnings: list[str] = ["控制限用 3σ Shewhart 原则", "只判越界（未实现 Western Electric 连续 7 点等 8 条判异准则）"]

    if chart not in VALID_CHARTS:
        return {"center_line": None, "ucl": None, "lcl": None,
                "out_of_control_indices": [], "in_control": None,
                "chart": chart, "status": "invalid_chart",
                "warnings": warnings + [f"chart 必须是 {VALID_CHARTS} 之一"]}

    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or arr.size < 4:
        return {"center_line": None, "ucl": None, "lcl": None,
                "out_of_control_indices": [], "in_control": None,
                "chart": chart, "status": "insufficient_data",
                "warnings": warnings + ["至少需要 4 个采样点"]}
    if np.isnan(arr).any():
        arr = arr[~np.isnan(arr)]
        warnings.append("已剔除 NaN 点")

    if chart == CHART_I_MR:
        result = _imr_chart(arr)
    else:
        n = subgroup_size if subgroup_size >= 2 else 2
        if n > 10:
            warnings.append(f"子组大小 {n} > 10，d2 无标准表值，σ 用子组内标准差近似")
        usable = arr.size - (arr.size % n)
        if usable < 2 * n:
            return {"center_line": None, "ucl": None, "lcl": None,
                    "out_of_control_indices": [], "in_control": None,
                    "chart": chart, "status": "insufficient_subgroups",
                    "warnings": warnings + [f"数据 {arr.size} 点不足 2 个子组（每子组 {n} 点）"]}
        if usable < arr.size:
            warnings.append(f"末尾 {arr.size - usable} 点不足以组成完整子组，已忽略")
        result = _xbar_chart(arr[:usable].reshape(-1, n))

    result["in_control"] = len(result["out_of_control_indices"]) == 0
    result["status"] = "ok"
    result["warnings"] = warnings
    if not result["in_control"]:
        result["warnings"].append(
            f"{len(result['out_of_control_indices'])} 个点越出控制限（过程失控信号）")
    return result
