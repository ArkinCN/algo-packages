"""颜色异常区域检测（OpenCV 标准算子封装）。

来源：场景 FR-09（锈蚀/污渍/绝缘破损等纹理与颜色类缺陷）。
方法均为 OpenCV 成熟算子：
- cv2.cvtColor(BGR2HSV)：转到对光照更鲁棒的色彩空间
- cv2.inRange：按 HSV 阈值生成掩膜
- cv2.morphologyEx(OPEN)：开运算去小噪点
- cv2.connectedComponentsWithStats：连通域统计

算法边界（不伪造，务必阅读）：
- **只做颜色区域候选，不判定"这是锈蚀还是污渍"**。颜色阈值须现场标定；
  默认值是通用起点，不是本项目实测值。
- HSV 对光照仍敏感，反光/阴影会造成误报；不替代人工复核。
- 输入须为 BGR 顺序（OpenCV 默认）；若用 RGB 图须调用方先转换，在 warnings 提醒。
- 不输出"合格/不合格"——严重等级判定由场景侧规则引擎完成。
"""
from __future__ import annotations

import numpy as np
import cv2

DEFAULT_HUE_RANGE = (0, 30)
DEFAULT_SAT_MIN = 60
DEFAULT_VAL_MIN = 40
DEFAULT_MIN_AREA = 10
DEFAULT_MORPH_KERNEL = 3
DEFAULT_MAX_REGIONS = 50


def run(
    image,
    hue_range=None,
    sat_min: int = DEFAULT_SAT_MIN,
    val_min: int = DEFAULT_VAL_MIN,
    min_area: int = DEFAULT_MIN_AREA,
    morph_kernel: int = DEFAULT_MORPH_KERNEL,
    max_regions: int = DEFAULT_MAX_REGIONS,
) -> dict:
    """标准入口：检测符合 HSV 阈值的颜色异常区域。

    Args:
        image: 三维 BGR 彩色图像数组。
        hue_range: [min, max]（OpenCV Hue 0-179），默认 [0,30]（红-橙，锈色常见区间）。
        sat_min / val_min: 最低饱和度 / 明度（0-255）。
        min_area: 最小连通域面积（像素）。
        morph_kernel: 开运算核大小（奇数，去噪）。
        max_regions: 最多返回区域数（按面积降序）。

    Output:
        regions: [{bbox, area, centroid}, ...]
        region_count / total_area
        status: ok / invalid_input
        warnings
    """
    warnings: list[str] = []
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.size == 0:
        return {
            "regions": [], "region_count": 0, "total_area": 0,
            "status": "invalid_input",
            "warnings": [f"image 须为 H×W×3 彩色数组，当前 shape={arr.shape}"],
        }

    if arr.dtype != np.uint8:
        f = arr.astype(np.float64)
        f = np.where(np.isfinite(f), f, 0.0)
        lo, hi = float(f.min()), float(f.max())
        arr = ((f - lo) / (hi - lo) * 255.0).astype(np.uint8) if hi > lo else np.zeros_like(f, dtype=np.uint8)

    hrange = hue_range if (hue_range is not None and len(hue_range) == 2) else DEFAULT_HUE_RANGE
    h_lo, h_hi = int(hrange[0]), int(hrange[1])
    if h_lo > h_hi:
        h_lo, h_hi = h_hi, h_lo
        warnings.append("hue_range 已按大小排序校正")
    h_lo, h_hi = max(0, min(179, h_lo)), max(0, min(179, h_hi))
    s_min = max(0, min(255, int(sat_min)))
    v_min = max(0, min(255, int(val_min)))

    hsv = cv2.cvtColor(arr, cv2.COLOR_BGR2HSV)
    lower = np.array([h_lo, s_min, v_min], dtype=np.uint8)
    upper = np.array([h_hi, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)

    k = int(morph_kernel)
    if k % 2 == 0:
        k += 1
    if k < 3:
        k = 3
    kernel = np.ones((k, k), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

    area_min = max(0, int(min_area))
    candidates = []
    for i in range(1, count):  # 跳过背景（label 0）
        x, y, w, h, area = (int(v) for v in stats[i])
        if area < area_min:
            continue
        cx, cy = float(centroids[i][0]), float(centroids[i][1])
        candidates.append({
            "bbox": [x, y, w, h],
            "area": area,
            "centroid": [int(cx), int(cy)],
        })

    candidates.sort(key=lambda d: d["area"], reverse=True)
    limit = max(0, int(max_regions))
    selected = candidates[:limit]
    if len(candidates) > limit:
        warnings.append(f"区域数 {len(candidates)} 超过 max_regions={limit}，已按面积降序截断")

    warnings.extend([
        "本包只输出颜色异常候选区域，不判定缺陷类别（锈蚀/污渍/绝缘破损须人工或模型确认）",
        f"HSV 阈值 hue={h_lo}-{h_hi}/sat>={s_min}/val>={v_min} 为通用起点，须现场标定",
        "输入须为 BGR 顺序（OpenCV 默认）；若为 RGB 图，调用方须先转换",
        "HSV 对光照仍敏感，反光/阴影会造成误报；不替代人工复核",
    ])

    return {
        "regions": selected,
        "region_count": len(selected),
        "total_area": sum(r["area"] for r in selected),
        "status": "ok",
        "warnings": warnings,
    }
