"""单类支持向量机异常检测（One-Class SVM）。

来源：T2 工业常用算法 G 类（异常检测）——只有正常样本时的无监督异常检测。
封装 sklearn.svm.OneClassSVM，不重写算法。

算法边界（不伪造）：
- One-Class SVM **只用正常数据训练**（无监督）。若已有标注异常样本，
  应改用有监督分类（`classify` 域），不要拿这个硬套。
- 对**特征缩放极敏感**——默认 standardize=True，关闭需自行承担风险。
- `nu` 是异常比例上界（约等于训练时被容忍的"异常"占比），不是精确比例。
- 输出 `decision_function` 值越大越正常，负值判异常。
"""
from __future__ import annotations

import numpy as np
from sklearn.svm import OneClassSVM

DEFAULT_NU = 0.05
DEFAULT_GAMMA = "scale"


def run(
    normal_samples: list[list[float]],
    test_samples: list[list[float]] | None = None,
    nu: float = DEFAULT_NU,
    standardize: bool = True,
) -> dict:
    """标准入口：用正常样本训练，判定测试样本是否异常。

    Args:
        normal_samples: 正常样本矩阵 [样本 × 特征]（训练用）。
        test_samples: 待判样本；None 则回判训练集。
        nu: 异常比例上界（0–1）。
        standardize: 是否标准化特征。

    Output:
        predictions: list[int] — 1=正常，-1=异常
        scores: list[float] — decision_function 值（越大越正常）
        anomaly_indices: list[int] — 判为异常的索引
        status / warnings
    """
    warnings: list[str] = ["One-Class SVM 只用正常样本训练；有标注异常时应用有监督分类",
                           f"nu={nu} 是异常比例上界，不是精确比例"]
    try:
        X_train = np.asarray(normal_samples, dtype=float)
    except (TypeError, ValueError):
        return {"predictions": [], "scores": [], "anomaly_indices": [],
                "status": "invalid_input",
                "warnings": warnings + ["normal_samples 必须是二维数值矩阵"]}

    if X_train.ndim != 2 or X_train.shape[0] < 2:
        return {"predictions": [], "scores": [], "anomaly_indices": [],
                "status": "insufficient_data",
                "warnings": warnings + ["训练集至少需要 2 样本 × N 特征"]}
    if np.isnan(X_train).any():
        return {"predictions": [], "scores": [], "anomaly_indices": [],
                "status": "contains_nan",
                "warnings": warnings + ["训练集含 NaN，请先清洗"]}

    if test_samples is None:
        X_test = X_train
        warnings.append("未提供测试集，回判训练集（分数偏乐观）")
    else:
        try:
            X_test = np.asarray(test_samples, dtype=float)
        except (TypeError, ValueError):
            return {"predictions": [], "scores": [], "anomaly_indices": [],
                    "status": "invalid_input",
                    "warnings": warnings + ["test_samples 必须是二维数值矩阵"]}
        if X_test.ndim != 2 or X_test.shape[1] != X_train.shape[1]:
            return {"predictions": [], "scores": [], "anomaly_indices": [],
                    "status": "dim_mismatch",
                    "warnings": warnings + [f"特征数不一致：训练 {X_train.shape[1]} vs 测试 "
                                            f"{X_test.shape[1] if X_test.ndim == 2 else '非二维'}"]}

    if standardize:
        mu = X_train.mean(axis=0)
        sd = X_train.std(axis=0, ddof=1)
        sd[sd == 0] = 1.0
        X_train_in = (X_train - mu) / sd
        X_test_in = (X_test - mu) / sd
    else:
        X_train_in, X_test_in = X_train, X_test
        warnings.append("未标准化：One-Class SVM 对量纲极敏感，仅当特征同量纲时才可关闭")

    model = OneClassSVM(kernel="rbf", nu=float(nu), gamma=DEFAULT_GAMMA)
    model.fit(X_train_in)

    preds = model.predict(X_test_in)
    scores = model.decision_function(X_test_in)
    anomaly_idx = np.where(preds == -1)[0].astype(int).tolist()

    if anomaly_idx:
        warnings.append(f"{len(anomaly_idx)}/{len(preds)} 个样本判为异常")

    return {
        "predictions": [int(v) for v in preds],
        "scores": [round(float(v), 6) for v in scores],
        "anomaly_indices": anomaly_idx,
        "anomaly_rate": round(len(anomaly_idx) / len(preds), 4),
        "train_size": int(X_train.shape[0]),
        "test_size": int(X_test.shape[0]),
        "nu": float(nu),
        "standardized": bool(standardize),
        "status": "ok",
        "warnings": warnings,
    }
