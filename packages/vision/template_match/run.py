"""模板匹配定位（OpenCV 标准算子封装）。

来源：场景 FR-06（磁钢位置度）/ FR-09（磁钢位置异常）——装配偏移/缺失的视觉定位。
方法为 OpenCV 成熟算子：
- cv2.matchTemplate：标准模板匹配，支持 TM_CCOEFF_NORMED / TM_SQDIFF_NORMED 等
- 非极大抑制：按分数降序取匹配，滤掉距离过近的重复命中

算法边界（不伪造，务必阅读）：
- **只做定位与相似度打分，不判定"合格/不合格"**。位置度公差由场景侧规则引擎判定。
- 模板匹配对光照变化、尺度变化、旋转敏感；跨型号/角度须重新取模板，在 warnings 声明。
- TM_SQDIFF 系列"越小越像"，本包统一换算为"越大越像"的 score，避免调用方搞反方向。
- 不返回真实物理坐标（mm）——像素坐标须经标定换算，标定不在本包职责内。
"""
from __future__ import annotations

import numpy as np
import cv2

DEFAULT_METHOD = "TM_CCOEFF_NORMED"
DEFAULT_THRESHOLD = 0.8
DEFAULT_MAX_MATCHES = 10
DEFAULT_MIN_DISTANCE = 5

# 归一化的匹配方法；SQDIFF 系列越小越像，需反转分数
METHODS = {
    "TM_CCOEFF_NORMED": (cv2.TM_CCOEFF_NORMED, False),
    "TM_CCORR_NORMED": (cv2.TM_CCORR_NORMED, False),
    "TM_SQDIFF_NORMED": (cv2.TM_SQDIFF_NORMED, True),
}


def run(
    image,
    template,
    method: str = DEFAULT_METHOD,
    threshold: float = DEFAULT_THRESHOLD,
    max_matches: int = DEFAULT_MAX_MATCHES,
    min_distance: int = DEFAULT_MIN_DISTANCE,
) -> dict:
    """标准入口：在搜索图中定位模板并输出相似度。

    Args:
        image: 二维灰度搜索图。
        template: 二维灰度模板（须小于搜索图）。
        method: 匹配方法名（见 METHODS）。
        threshold: 归一化分数阈值（0-1，越大越像）。
        max_matches: 最多返回匹配数。
        min_distance: 非极大抑制的最小像素距离。

    Output:
        matches: [{bbox:[x,y,w,h], score:float, top_left:[x,y]}, ...]（按 score 降序）
        match_count / best_score
        status: ok / invalid_input / template_too_large
        warnings
    """
    warnings: list[str] = []
    img = np.asarray(image)
    tpl = np.asarray(template)

    if img.ndim != 2 or tpl.ndim != 2 or img.size == 0 or tpl.size == 0:
        return {
            "matches": [], "match_count": 0, "best_score": None,
            "status": "invalid_input",
            "warnings": [f"image/template 须为非空 2D 数组，当前 {img.ndim}D/{tpl.ndim}D"],
        }
    if tpl.shape[0] > img.shape[0] or tpl.shape[1] > img.shape[1]:
        return {
            "matches": [], "match_count": 0, "best_score": None,
            "status": "template_too_large",
            "warnings": [f"模板 {tpl.shape} 不得大于搜索图 {img.shape}"],
        }

    def _u8(a: np.ndarray) -> np.ndarray:
        if a.dtype == np.uint8:
            return a
        f = a.astype(np.float64)
        f = np.where(np.isfinite(f), f, 0.0)
        lo, hi = float(f.min()), float(f.max())
        return ((f - lo) / (hi - lo) * 255.0).astype(np.uint8) if hi > lo else np.zeros_like(f, dtype=np.uint8)

    img_u8, tpl_u8 = _u8(img), _u8(tpl)

    if method not in METHODS:
        warnings.append(f"method={method!r} 不在支持列表，回退为 {DEFAULT_METHOD}")
        method = DEFAULT_METHOD
    cv_method, invert = METHODS[method]

    result = cv2.matchTemplate(img_u8, tpl_u8, cv_method)
    if invert:
        # SQDIFF：值越小越像 → 1 - 值 归一化为"越大越像"（截断到 0-1）
        score_map = np.clip(1.0 - result, 0.0, 1.0)
    else:
        score_map = np.clip(result, 0.0, 1.0)

    th = float(threshold)
    if not (0.0 <= th <= 1.0):
        th = DEFAULT_THRESHOLD
        warnings.append(f"threshold 须在 0-1，已回退为 {th}")

    ys, xs = np.where(score_map >= th)
    candidates = sorted(
        ((float(score_map[y, x]), int(x), int(y)) for y, x in zip(ys, xs)),
        key=lambda t: t[0],
        reverse=True,
    )

    h, w = tpl_u8.shape
    dist = max(1, int(min_distance))
    selected = []
    for score, x, y in candidates:
        if any(abs(x - s[1]) < dist and abs(y - s[2]) < dist for s in selected):
            continue
        selected.append((score, x, y))
        if len(selected) >= max(1, int(max_matches)):
            break

    matches = [
        {
            "bbox": [int(x), int(y), int(w), int(h)],
            "score": round(float(score), 6),
            "top_left": [int(x), int(y)],
        }
        for score, x, y in selected
    ]

    warnings.extend([
        "模板匹配对光照/尺度/旋转敏感；跨型号或角度变化须重新取模板并现场标定",
        "输出为像素坐标，非物理坐标（mm）；须经标定换算后才能判位置度公差",
        "本包只输出定位与相似度，不判定合格/不合格——判定由场景侧规则引擎完成",
    ])

    return {
        "matches": matches,
        "match_count": len(matches),
        "best_score": round(float(selected[0][0]), 6) if selected else None,
        "status": "ok",
        "warnings": warnings,
    }
