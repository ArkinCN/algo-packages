"""主成分分析降维（PCA）。

来源：T2 工业常用算法 E 类（特征工程）——特征降维与可视化通用手段。
封装 sklearn.decomposition.PCA，不重写算法。

算法边界（不伪造）：
- PCA 是**线性**降维，对非线性流形无效（那是 t-SNE/UMAP 的事）——在 warnings 声明。
- 返回解释方差比与累计解释方差，调用方可据此选主成分数。
- 标准化与否是**口径问题**：默认 `standardize=True`（各特征量纲不同时必须标准化，
  否则量纲大的特征主导主成分）。这一点必须显式，不能默认关。
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA


def run(
    features: list[list[float]],
    n_components: int | None = None,
    standardize: bool = True,
) -> dict:
    """标准入口：对特征矩阵做 PCA。

    Args:
        features: 二维特征矩阵 [样本数 × 特征数]。
        n_components: 目标主成分数；None 表示保留全部。
        standardize: 是否先按列标准化（量纲不同时必须 True）。

    Output:
        components: list[list[float]] — 投影后的主成分得分（样本 × 主成分）
        explained_variance_ratio: list[float]
        cumulative_variance_ratio: list[float]
        n_components: int
        warnings / status
    """
    warnings: list[str] = ["PCA 是线性降维；非线性流形不适用（改用 t-SNE/UMAP）"]
    try:
        X = np.asarray(features, dtype=float)
    except (TypeError, ValueError):
        return {"components": [], "explained_variance_ratio": [], "cumulative_variance_ratio": [],
                "n_components": 0, "status": "invalid_input",
                "warnings": warnings + ["features 必须是二维数值矩阵"]}

    if X.ndim != 2:
        return {"components": [], "explained_variance_ratio": [], "cumulative_variance_ratio": [],
                "n_components": 0, "status": "invalid_input",
                "warnings": warnings + [f"需要二维矩阵，收到 {X.ndim} 维"]}

    n_samples, n_features = X.shape
    if n_samples < 2 or n_features < 2:
        return {"components": [], "explained_variance_ratio": [], "cumulative_variance_ratio": [],
                "n_components": 0, "status": "insufficient_data",
                "warnings": warnings + [f"至少需要 2 样本 × 2 特征（当前 {n_samples}×{n_features}）"]}
    if np.isnan(X).any():
        return {"components": [], "explained_variance_ratio": [], "cumulative_variance_ratio": [],
                "n_components": 0, "status": "contains_nan",
                "warnings": warnings + ["特征矩阵含 NaN，请先做缺失值处理"]}

    if standardize:
        std = X.std(axis=0, ddof=1)
        std[std == 0] = 1.0          # 常量列不缩放，避免除零
        X_in = (X - X.mean(axis=0)) / std
    else:
        X_in = X
        warnings.append("未标准化：量纲大的特征会主导主成分（仅当各特征同量纲时才可关闭）")

    max_components = min(n_samples, n_features)
    if n_components is not None:
        n_components = max(1, min(int(n_components), max_components))

    model = PCA(n_components=n_components, random_state=0)
    scores = model.fit_transform(X_in)

    ratio = [round(float(v), 6) for v in model.explained_variance_ratio_]
    cumulative = [round(float(v), 6) for v in np.cumsum(model.explained_variance_ratio_)]

    if cumulative and cumulative[-1] < 0.8:
        warnings.append(f"前 {len(ratio)} 个主成分只解释 {cumulative[-1]*100:.1f}% 方差（<80%），可能需增加主成分数")

    return {
        "components": [[round(float(v), 6) for v in row] for row in scores],
        "explained_variance_ratio": ratio,
        "cumulative_variance_ratio": cumulative,
        "n_components": int(scores.shape[1]),
        "n_samples": int(n_samples),
        "n_features": int(n_features),
        "standardized": bool(standardize),
        "status": "ok",
        "warnings": warnings,
    }
