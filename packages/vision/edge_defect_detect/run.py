"""边缘纹理缺陷检测（OpenCV 标准算子封装）。

来源：场景 FR-09（划痕/磕碰/缺口检测）/ FR-10（缺陷定位）——纹理类缺陷的可解释候选。
方法均为 OpenCV 成熟算子：
- Canny：标准边缘检测（双阈值 + 非极大值抑制）
- morphologyEx(CLOSE)：闭运算连接断裂边缘、填小孔
- findContours + contourArea：连通域提取与面积过滤

算法边界（不伪造，务必阅读）：
- **只输出"缺陷候选"，不是分类结论**。Canny 抓的是边缘，噪声/纹理/正常结构都会出边缘；
  本包不做"这是划痕还是正常纹路"的判定——那需要模型或人工复核。
- 阈值低/高需现场标定；默认值只是通用起点，不是本项目实测值。
- 对反光、低对比度、重复纹理表面失效概率高，在 warnings 声明。
- 不返回"合格/不合格"——判定由场景侧规则引擎结合公差/严重等级完成。
"""
from __future__ import annotations

import numpy as np
import cv2

DEFAULT_LOW = 50.0
DEFAULT_HIGH = 150.0
DEFAULT_MORPH_KERNEL = 3
DEFAULT_MIN_AREA = 4
DEFAULT_MAX_DEFECTS = 100


def run(
    image,
    low_threshold: float = DEFAULT_LOW,
    high_threshold: float = DEFAULT_HIGH,
    morph_kernel: int = DEFAULT_MORPH_KERNEL,
    min_area: int = DEFAULT_MIN_AREA,
    max_defects: int = DEFAULT_MAX_DEFECTS,
) -> dict:
    """标准入口：检测边缘型缺陷候选并定位。

    Args:
        image: 二维灰度图像（numpy 或嵌套序列），建议先经 image_preprocess。
        low_threshold / high_threshold: Canny 双阈值。
        morph_kernel: 闭运算核大小（自动校正为奇数、>=3）。
        min_area: 最小连通域面积，过滤噪声。
        max_defects: 最多返回候选数（按面积降序）。

    Output:
        defects: [{bbox:[x,y,w,h], area:int, centroid:[cx,cy]}, ...]
        defect_count / total_area
        status: ok / invalid_input
        warnings: 方法局限与参数校正说明
    """
    warnings: list[str] = []
    arr = np.asarray(image)
    if arr.ndim != 2 or arr.size == 0:
        return {
            "defects": [], "defect_count": 0, "total_area": 0,
            "status": "invalid_input",
            "warnings": [f"image 须为 2D 非空灰度数组，当前 ndim={arr.ndim}, size={arr.size}"],
        }

    if arr.dtype != np.uint8:
        f = arr.astype(np.float64)
        finite = np.isfinite(f)
        if not finite.all():
            warnings.append(f"含 {int((~finite).sum())} 个非有限值，已按 0 处理")
            f = np.where(finite, f, 0.0)
        lo, hi = float(f.min()), float(f.max())
        arr = ((f - lo) / (hi - lo) * 255.0).astype(np.uint8) if hi > lo else np.zeros_like(f, dtype=np.uint8)

    low = float(low_threshold)
    high = float(high_threshold)
    if high <= low:
        high = low + 100.0
        warnings.append(f"high_threshold 须大于 low_threshold，已校正为 {high}")

    edges = cv2.Canny(arr, max(0, int(low)), max(0, int(high)))

    k = int(morph_kernel)
    if k % 2 == 0:
        k += 1
    if k < 3:
        k = 3
    kernel = np.ones((k, k), dtype=np.uint8)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    area_min = max(0, int(min_area))
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        # 细划痕/缺口：Canny 只产生单像素边缘线，contourArea≈0，
        # 但 boundingRect 有实际宽高。用 bbox 面积做主过滤，避免漏掉细长缺陷。
        contour_area = int(cv2.contourArea(cnt))
        bbox_area = int(w) * int(h)
        effective_area = max(contour_area, bbox_area)
        if effective_area < area_min:
            continue
        m = cv2.moments(cnt)
        if m["m00"] > 0:
            cx, cy = int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"])
        else:
            cx, cy = x + w // 2, y + h // 2
        candidates.append({
            "bbox": [int(x), int(y), int(w), int(h)],
            "area": effective_area,
            "contour_area": contour_area,
            "bbox_area": bbox_area,
            "centroid": [cx, cy],
        })

    candidates.sort(key=lambda d: d["area"], reverse=True)
    limit = max(0, int(max_defects))
    selected = candidates[:limit]
    if len(candidates) > limit:
        warnings.append(f"候选数 {len(candidates)} 超过 max_defects={limit}，已按面积降序截断")

    warnings.extend([
        "本包只输出缺陷候选（边缘连通域），不判定缺陷类别——噪声/纹理/正常结构也会产生边缘",
        f"Canny 阈值 low={low}/high={high} 为通用起点，须现场标定，不可当作本项目实测值",
        "对反光、低对比度、重复纹理表面失效概率高；建议配合 image_preprocess 与人工复核",
    ])

    return {
        "defects": selected,
        "defect_count": len(selected),
        "total_area": sum(d["area"] for d in selected),
        "status": "ok",
        "warnings": warnings,
    }
