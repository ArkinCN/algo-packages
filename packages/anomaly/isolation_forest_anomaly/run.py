"""IsolationForest 无监督异常检测（sklearn 标准实现）。

输入多特征样本矩阵；返回最新样本的异常分与判定。
纯函数、成熟库、不重写算法；样本不足返回 null + reason。
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest

MIN_SAMPLES = 20
RANDOM_STATE = 42
CONTAMINATION = 0.1


def run(payload: dict, params: dict | None = None) -> dict:
    params = params or {}
    features = payload.get("features") or []
    if len(features) < MIN_SAMPLES:
        return {"is_anomaly": False, "anomaly_score": None,
                "reason": f"样本不足（{len(features)}<{MIN_SAMPLES}，null_reason=insufficient_data）"}

    X = np.asarray(features, dtype=float)
    if X.ndim != 2 or np.any(~np.isfinite(X)):
        return {"is_anomaly": False, "anomaly_score": None,
                "reason": "特征矩阵非法（null_reason=invalid_features）"}

    model = IsolationForest(
        n_estimators=int(params.get("n_estimators", 100)),
        contamination=float(params.get("contamination", CONTAMINATION)),
        random_state=RANDOM_STATE,
    )
    model.fit(X)
    scores = model.decision_function(X)   # 越大越正常
    preds = model.predict(X)              # 1 正常 / -1 异常

    latest_score = float(scores[-1])
    latest_is_anomaly = bool(preds[-1] == -1)

    return {
        "is_anomaly": latest_is_anomaly,
        "anomaly_score": round(latest_score, 4),
        "reason": (
            f"IsolationForest 判定最新样本异常（score={latest_score:.3f}）"
            if latest_is_anomaly
            else f"IsolationForest 判定最新样本正常（score={latest_score:.3f}）"
        ),
    }
