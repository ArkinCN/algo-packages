"""异常值剔除（3σ / IQR 双方法）。

来源：T2 工业常用算法 A 类（预处理）——工业数据清洗必备。
方法均为统计标准做法，不是自造：
- 3σ：|x - mean| > k × std 判为异常（假设近似正态，k 默认 3）
- IQR：x < Q1 - k×IQR 或 x > Q3 + k×IQR 判为异常（不假设分布，k 默认 1.5）

算法边界（不伪造）：
- 两种方法各有适用面，**不合并成一个"智能判定"**——调用方按数据分布选。
- 只标记与剔除，不做插值填充（填充策略由调用方决定）。
- 3σ 对非正态数据会误杀（重尾分布），这是方法固有局限，在 warnings 里声明。
"""
from __future__ import annotations

import numpy as np

METHOD_SIGMA = "3sigma"
METHOD_IQR = "iqr"
VALID_METHODS = (METHOD_SIGMA, METHOD_IQR)

DEFAULT_SIGMA_K = 3.0
DEFAULT_IQR_K = 1.5


def run(
    values: list[float],
    method: str = METHOD_SIGMA,
    k: float | None = None,
    return_clean: bool = True,
    iterative: bool = False,
    max_iter: int = 5,
) -> dict:
    """标准入口：标记并（可选）剔除异常值。

    Args:
        values: 一维序列。
        method: "3sigma" 或 "iqr"。
        k: 阈值倍数（3sigma 默认 3.0；iqr 默认 1.5）。
        return_clean: 是否返回剔除后的序列。
        iterative: 迭代剔除——每轮剔除后重算统计量再判，直到无新增或达 max_iter。
                   **注意：迭代无法解决"单个极端值拉大 std"的固有缺陷**
                   （第一轮就无新增，直接退出）。它的用处是处理"多层级偏离"，
                   不是处理单点极端值。单点极端值请用 iqr 或 robust_mad_baseline。
        max_iter: 迭代上限（默认 5）。

    Output:
        outlier_indices: list[int] — 异常值索引
        outlier_count: int
        lower_bound / upper_bound: float — 最终判定边界
        clean_values: list[float] — 剔除后的序列（return_clean=True 时）
        rounds: int — 迭代轮次（非迭代模式为 1）
        method / k / iterative / status / warnings
    """
    warnings: list[str] = []
    if method not in VALID_METHODS:
        return {"outlier_indices": [], "outlier_count": 0, "lower_bound": None,
                "upper_bound": None, "clean_values": [], "method": method,
                "status": "invalid_method",
                "warnings": [f"method 必须是 {VALID_METHODS} 之一"]}

    arr = np.asarray(values, dtype=float)
    valid_mask = ~np.isnan(arr)
    if arr.ndim != 1 or valid_mask.sum() < 4:
        return {"outlier_indices": [], "outlier_count": 0, "lower_bound": None,
                "upper_bound": None, "clean_values": [], "method": method,
                "status": "insufficient_data",
                "warnings": [f"至少需要 4 个有效采样点（当前 {int(valid_mask.sum())}）"]}

    kk = (DEFAULT_SIGMA_K if method == METHOD_SIGMA else DEFAULT_IQR_K) if k is None else float(k)

    # 原始有效索引（用于把剔除结果映射回原数组位置）
    original_indices = np.where(valid_mask)[0]
    keep_mask = np.ones(arr.size, dtype=bool)   # 当前保留的样本（含 NaN 位置先设 False）
    keep_mask[~valid_mask] = False

    rounds = 0
    lower = upper = None
    while rounds < (max_iter if iterative else 1):
        rounds += 1
        data = arr[keep_mask]
        if data.size < 4:
            warnings.append(f"第 {rounds} 轮后有效样本不足 4 个，停止")
            break

        if method == METHOD_SIGMA:
            mean = float(np.mean(data))
            std = float(np.std(data, ddof=1))
            if std == 0:
                lower = upper = mean
                break
            lower, upper = mean - kk * std, mean + kk * std
        else:
            q1, q3 = float(np.percentile(data, 25)), float(np.percentile(data, 75))
            iqr = q3 - q1
            if iqr == 0:
                lower, upper = q1, q3
                break
            lower, upper = q1 - kk * iqr, q3 + kk * iqr

        # 本轮新判出的异常
        new_outliers = (arr < lower) | (arr > upper)
        new_outliers &= keep_mask
        if not new_outliers.any():
            break
        keep_mask &= ~new_outliers
        if not iterative:
            break

    if method == METHOD_SIGMA:
        warnings.append(
            "3σ 固有缺陷：极端值参与计算 std 时会拉大 std、使自身落在界内（迭代也无效）"
            "——含疑似极端值时请用 iqr，或先人工剔除明显异常，或改用 robust_mad_baseline（中位数+MAD）")
    else:
        warnings.append(f"IQR 不假设分布；k={kk} 是 Tukey 常用值")
    if iterative:
        warnings.append(f"迭代剔除共 {rounds} 轮（每轮重算统计量）")

    outlier_mask = ~keep_mask
    indices = np.where(outlier_mask)[0].astype(int).tolist()
    if np.isnan(arr).any():
        warnings.append(f"含 {int(np.isnan(arr).sum())} 个 NaN，已计入异常")

    result = {
        "outlier_indices": indices,
        "outlier_count": len(indices),
        "lower_bound": round(float(lower), 6) if lower is not None else None,
        "upper_bound": round(float(upper), 6) if upper is not None else None,
        "method": method,
        "k": kk,
        "iterative": bool(iterative),
        "rounds": rounds,
        "status": "ok",
        "warnings": warnings,
    }
    if return_clean:
        clean = arr[keep_mask]
        result["clean_values"] = [round(float(v), 6) for v in clean]
        result["clean_count"] = int(clean.size)
    else:
        result["clean_values"] = []
    return result
