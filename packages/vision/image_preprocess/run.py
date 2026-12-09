"""2D 图像预处理（OpenCV 标准算子封装）。

来源：场景 FR-02（2D 彩色图像采集）/ FR-09（缺陷检测）——图像预处理是缺陷可读性的前提。
方法均为 OpenCV 成熟算子，不是自造：
- 灰度：cv2.cvtColor(BGR2GRAY)
- 去噪：cv2.GaussianBlur（线性平滑，保边缘优于均值滤波）
- 光照归一化：cv2.createCLAHE（对比度受限自适应直方图均衡，避免全局均衡放大噪声）

算法边界（不伪造）：
- 只做预处理，不做缺陷判定——判定由后续 edge_defect_detect / color_defect_detect 负责。
- CLAHE 会放大局部噪声；暗场/强反光图像的适用性须现场验证，在 warnings 声明。
- 幂等性：不保证多次调用结果相同（每次都重新处理），调用方控制调用次数。
"""
from __future__ import annotations

import numpy as np
import cv2

DEFAULT_KERNEL = 3
DEFAULT_CLIP_LIMIT = 2.0
DEFAULT_TILE_SIZE = 8


def run(
    image,
    grayscale: bool = True,
    denoise: bool = True,
    kernel_size: int = DEFAULT_KERNEL,
    clahe: bool = True,
    clip_limit: float = DEFAULT_CLIP_LIMIT,
    tile_size: int = DEFAULT_TILE_SIZE,
    target_size=None,
) -> dict:
    """标准入口：按配置顺序执行图像预处理。

    Args:
        image: 二维或三维图像数组（numpy 或可转 numpy 的嵌套序列）。
        grayscale: 是否转灰度（彩色图 → 灰度；已是灰度则跳过）。
        denoise: 是否高斯去噪。
        kernel_size: 高斯核大小，自动校正为奇数、>=3。
        clahe: 是否 CLAHE 对比度归一化（仅对灰度图生效）。
        clip_limit: CLAHE 裁剪限幅（越大对比度越强，也越放大噪声）。
        tile_size: CLAHE 网格大小。
        target_size: 可选 [w, h]，用 cv2.resize 归一化尺寸。

    Output:
        image: 预处理后二维/三维数组（tolist()）
        shape: 输出形状
        steps: 实际执行步骤列表
        status: ok / invalid_input
        warnings: 方法局限与参数校正说明
    """
    warnings: list[str] = []
    steps: list[str] = []

    arr = np.asarray(image)
    if arr.ndim not in (2, 3) or arr.size == 0:
        return {
            "image": [], "shape": [], "steps": [], "status": "invalid_input",
            "warnings": [f"image 须为 2D/3D 非空数组，当前 ndim={arr.ndim}, size={arr.size}"],
        }

    # 数值归一化到 uint8（OpenCV 多数算子要求）
    if arr.dtype != np.uint8:
        f = arr.astype(np.float64)
        finite = np.isfinite(f)
        if not finite.all():
            warnings.append(f"含 {int((~finite).sum())} 个非有限值，已按 0 处理")
            f = np.where(finite, f, 0.0)
        lo, hi = float(f.min()), float(f.max())
        if hi > lo:
            f = (f - lo) / (hi - lo) * 255.0
        arr = f.astype(np.uint8)
        steps.append("normalize_uint8")

    if grayscale and arr.ndim == 3:
        if arr.shape[2] == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        elif arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
        else:
            arr = arr[:, :, 0]
        steps.append("grayscale")
    elif grayscale and arr.ndim == 2:
        steps.append("grayscale_already")

    if denoise:
        k = int(kernel_size)
        if k % 2 == 0:
            k += 1
        if k < 3:
            k = 3
            warnings.append("kernel_size 校正为 3（须为奇数且 >=3）")
        elif k != kernel_size:
            warnings.append(f"kernel_size 由 {kernel_size} 校正为奇数 {k}")
        arr = cv2.GaussianBlur(arr, (k, k), 0)
        steps.append(f"gaussian_blur_k{k}")

    if clahe and arr.ndim == 2:
        t = int(tile_size)
        if t < 1:
            t = DEFAULT_TILE_SIZE
            warnings.append(f"tile_size 校正为 {t}")
        clip = float(clip_limit)
        if clip <= 0:
            clip = DEFAULT_CLIP_LIMIT
            warnings.append(f"clip_limit 校正为 {clip}")
        clahe_obj = cv2.createCLAHE(clipLimit=clip, tileGridSize=(t, t))
        arr = clahe_obj.apply(arr)
        steps.append(f"clahe_clip{clip}_tile{t}")
    elif clahe and arr.ndim == 3:
        warnings.append("CLAHE 仅对灰度图生效，已跳过（grayscale=false）")

    if target_size:
        if len(target_size) == 2 and all(isinstance(v, int) and v > 0 for v in target_size):
            arr = cv2.resize(arr, (int(target_size[0]), int(target_size[1])))
            steps.append(f"resize_{target_size[0]}x{target_size[1]}")
        else:
            warnings.append("target_size 须为 [正整数 w, 正整数 h]，已忽略")

    warnings.append(
        "CLAHE 会放大局部噪声；暗场/强反光图像的适用性须现场验证，"
        "不可把预处理后图像当作原始证据"
    )

    return {
        "image": arr.tolist(),
        "shape": list(arr.shape),
        "grayscale": bool(arr.ndim == 2),
        "steps": steps,
        "status": "ok",
        "warnings": warnings,
    }
