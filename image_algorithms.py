"""
图像特征检测与匹配 - 核心算法Python实现
包含: Canny边缘检测、Harris角点检测、SIFT简化版、图像匹配、全景拼接
"""

import numpy as np
from PIL import Image
from typing import List, Tuple, Optional


# ==================== 辅助函数 ====================

def to_grayscale(img: np.ndarray) -> np.ndarray:
    """将RGB图像转换为灰度图"""
    if len(img.shape) == 3:
        return np.round(0.299 * img[:,:,0] + 0.587 * img[:,:,1] + 0.114 * img[:,:,2]).astype(np.uint8)
    return img


def create_gaussian_kernel(sigma: float) -> np.ndarray:
    """创建高斯核"""
    size = int(np.ceil(sigma * 3) * 2 + 1)
    center = size // 2
    x = np.arange(size) - center
    kernel = np.exp(-(x ** 2) / (2 * sigma ** 2))
    kernel /= kernel.sum()
    return kernel


def gaussian_blur(gray: np.ndarray, sigma: float) -> np.ndarray:
    """可分离高斯模糊"""
    kernel = create_gaussian_kernel(sigma)
    k_half = len(kernel) // 2

    # 水平方向
    temp = np.zeros_like(gray)
    for y in range(gray.shape[0]):
        for x in range(gray.shape[1]):
            sum_val = 0
            for k in range(len(kernel)):
                px = min(gray.shape[1] - 1, max(0, x + k - k_half))
                sum_val += gray[y, px] * kernel[k]
            temp[y, x] = sum_val

    # 垂直方向
    result = np.zeros_like(gray)
    for y in range(gray.shape[0]):
        for x in range(gray.shape[1]):
            sum_val = 0
            for k in range(len(kernel)):
                py = min(gray.shape[0] - 1, max(0, y + k - k_half))
                sum_val += temp[py, x] * kernel[k]
            result[y, x] = sum_val

    return result


def sobel_gradient(gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Sobel梯度计算"""
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])

    gx = np.zeros_like(gray, dtype=np.float32)
    gy = np.zeros_like(gray, dtype=np.float32)

    for y in range(1, gray.shape[0] - 1):
        for x in range(1, gray.shape[1] - 1):
            window = gray[y-1:y+2, x-1:x+2]
            gx[y, x] = np.sum(window * sobel_x)
            gy[y, x] = np.sum(window * sobel_y)

    return gx, gy


# ==================== Canny边缘检测 ====================

def non_max_suppression(gray: np.ndarray, gx: np.ndarray, gy: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    非最大值抑制
    返回: (抑制后的梯度, 梯度幅度)
    """
    h, w = gray.shape
    magnitude = np.sqrt(gx**2 + gy**2)
    angle = np.arctan2(gy, gx) * 180 / np.pi
    angle[angle < 0] += 180

    suppressed = np.zeros_like(magnitude)

    for y in range(1, h - 1):
        for x in range(1, w - 1):
            ang = angle[y, x]
            mag = magnitude[y, x]

            if (0 <= ang < 22.5) or (157.5 <= ang <= 180):
                q = magnitude[y, x + 1]
                r = magnitude[y, x - 1]
            elif 22.5 <= ang < 67.5:
                q = magnitude[y + 1, x - 1]
                r = magnitude[y - 1, x + 1]
            elif 67.5 <= ang < 112.5:
                q = magnitude[y + 1, x]
                r = magnitude[y - 1, x]
            else:  # 112.5 <= ang < 157.5
                q = magnitude[y - 1, x - 1]
                r = magnitude[y + 1, x + 1]

            if mag >= q and mag >= r:
                suppressed[y, x] = mag
            else:
                suppressed[y, x] = 0

    return suppressed, magnitude


def hysteresis_threshold(suppressed: np.ndarray, low_thresh: float, high_thresh: float) -> np.ndarray:
    """
    双阈值处理和边缘连接
    """
    h, w = suppressed.shape
    result = np.zeros_like(suppressed)
    strong = 255
    weak = 100

    # 阈值分类
    result[suppressed >= high_thresh] = strong
    result[(suppressed >= low_thresh) & (suppressed < high_thresh)] = weak

    # 边缘跟踪（滞后处理）
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            if result[y, x] == weak:
                has_strong = False
                for ky in range(-1, 2):
                    for kx in range(-1, 2):
                        if result[y + ky, x + kx] == strong:
                            has_strong = True
                            break
                result[y, x] = strong if has_strong else 0

    return result


def canny_edge_detection(gray: np.ndarray, sigma: float = 1.4,
                          low_thresh: float = 20, high_thresh: float = 80) -> dict:
    """
    Canny边缘检测完整流程
    返回各阶段结果字典
    """
    h, w = gray.shape

    # 1. 高斯模糊
    blurred = gaussian_blur(gray, sigma)

    # 2. Sobel梯度
    gx, gy = sobel_gradient(blurred)

    # 3. 非最大值抑制
    suppressed, magnitude = non_max_suppression(blurred, gx, gy)

    # 4. 双阈值处理
    edges = hysteresis_threshold(suppressed, low_thresh, high_thresh)

    return {
        'blurred': blurred,
        'gx': gx,
        'gy': gy,
        'magnitude': magnitude,
        'suppressed': suppressed,
        'edges': edges
    }


# ==================== Harris角点检测 ====================

def harris_corner_detection(gray: np.ndarray, k: float = 0.05,
                             threshold_factor: float = 0.1) -> List[dict]:
    """
    Harris角点检测
    k: 响应函数参数 (通常0.04-0.06)
    threshold_factor: 阈值因子 (相对于最大响应值, 默认0.1)
    """
    h, w = gray.shape

    # Sobel梯度
    gx, gy = sobel_gradient(gray)

    # 结构张量分量
    Ixx = gx * gx
    Iyy = gy * gy
    Ixy = gx * gy

    # 平滑
    sigma = 1.5
    smooth_Ixx = gaussian_blur(Ixx.astype(np.float32), sigma)
    smooth_Iyy = gaussian_blur(Iyy.astype(np.float32), sigma)
    smooth_Ixy = gaussian_blur(Ixy.astype(np.float32), sigma)

    # Harris响应: R = det(M) - k * trace(M)^2
    # det(M) = Ixx * Iyy - Ixy^2
    # trace(M) = Ixx + Iyy
    response = smooth_Ixx * smooth_Iyy - smooth_Ixy**2 - k * (smooth_Ixx + smooth_Iyy)**2

    max_response = np.max(response)
    min_response = threshold_factor * max_response

    # NMS并提取角点
    corners = []
    window_size = 5
    half = window_size // 2

    for y in range(half, h - half):
        for x in range(half, w - half):
            r = response[y, x]
            if r < min_response:
                continue

            # 检查是否为局部最大值 (使用严格小于，确保相邻相等点都是极大值)
            is_max = True
            for wy in range(-half, half + 1):
                for wx in range(-half, half + 1):
                    if wy == 0 and wx == 0:
                        continue
                    if r < response[y + wy, x + wx]:
                        is_max = False
                        break
                if not is_max:
                    break

            if is_max and r > 0:
                corners.append({
                    'x': x,
                    'y': y,
                    'response': r,
                    'strength': r / max_response
                })

    return corners


# ==================== SIFT简化版 (DoG特征点) ====================

def sift_like_detection(gray: np.ndarray, octaves: int = 3,
                        contrast_threshold: float = 0.04) -> List[dict]:
    """
    简化的SIFT-like特征点检测 (基于DoG)
    contrast_threshold: 对比度阈值 (默认0.04, 即10.2/255)
    """
    sigma0 = 1.6  # 初始sigma
    k = 2 ** (1/3)
    corners = []
    min_dim = 16  # 最小图像尺寸

    # 确保输入是float32以便后续计算
    if gray.dtype != np.float32:
        gray = gray.astype(np.float32)

    for oct in range(octaves):
        scale = 2 ** oct  # 当前octave的下采样倍率

        # 计算当前octave的图像尺寸
        oct_h = max(min_dim, gray.shape[0] // scale)
        oct_w = max(min_dim, gray.shape[1] // scale)

        # 构建当前octave的高斯金字塔 (5层)
        # 每层的sigma: sigma0 * k^l
        levels = []
        for l in range(5):
            sigma_l = sigma0 * (k ** l)
            # 对原始图像下采样后模糊（同一octave内各层分辨率相同）
            if scale > 1:
                # 下采样
                sampled = gray[::scale, ::scale][:oct_h, :oct_w]
            else:
                sampled = gray[:oct_h, :oct_w]
            blur = gaussian_blur(sampled, sigma_l)
            levels.append(blur)

        # 计算DoG金字塔 (4层)
        dog_pyramid = []
        for l in range(4):
            dog = levels[l + 1] - levels[l]
            dog_pyramid.append(dog)

        # 极值检测 (检查26个邻域点: 当前层8个 + 上下层各9个)
        threshold = contrast_threshold * 255

        for l in range(1, len(dog_pyramid) - 1):
            dog_curr = dog_pyramid[l]
            dog_prev = dog_pyramid[l - 1]
            dog_next = dog_pyramid[l + 1]

            h, w = dog_curr.shape
            for y in range(1, h - 1):
                for x in range(1, w - 1):
                    val = dog_curr[y, x]
                    if abs(val) < threshold:
                        continue

                    # 3D极值检测 (26个邻域点)
                    is_max = True
                    is_min = True

                    # 检查当前层8个邻域点
                    for dy in range(-1, 2):
                        for dx in range(-1, 2):
                            if dy == 0 and dx == 0:
                                continue
                            if dog_curr[y + dy, x + dx] >= val:
                                is_max = False
                            if dog_curr[y + dy, x + dx] <= val:
                                is_min = False

                    if not (is_max or is_min):
                        continue

                    # 检查上一层的9个邻域点
                    for dy in range(-1, 2):
                        for dx in range(-1, 2):
                            if dog_prev[y + dy, x + dx] >= val:
                                is_max = False
                            if dog_prev[y + dy, x + dx] <= val:
                                is_min = False

                    if not (is_max or is_min):
                        continue

                    # 检查下一层的9个邻域点
                    for dy in range(-1, 2):
                        for dx in range(-1, 2):
                            if dog_next[y + dy, x + dx] >= val:
                                is_max = False
                            if dog_next[y + dy, x + dx] <= val:
                                is_min = False

                    if is_max or is_min:
                        corners.append({
                            'x': x * scale,
                            'y': y * scale,
                            'scale': sigma0 * (k ** l) * scale,
                            'strength': abs(val) / 255
                        })

    return corners


# ==================== 特征描述与匹配 ====================

def compute_simple_descriptors(corners: List[dict], gray: np.ndarray,
                                patch_size: int = 8,
                                min_variance: float = 0.005) -> Tuple[List[dict], List[np.ndarray]]:
    """
    计算简化的特征描述符 (8x8像素块)
    min_variance: 最小方差阈值，排除低纹理区域（避免黑色/白色平坦区域）
    返回: (有效角点列表, 描述符列表)
    """
    h, w = gray.shape
    valid_corners = []
    descriptors = []

    for corner in corners:
        cx, cy = int(corner['x']), int(corner['y'])
        desc = np.zeros(patch_size * patch_size, dtype=np.float32)

        for py in range(patch_size):
            for px in range(patch_size):
                sx = min(w - 1, max(0, cx - patch_size // 2 + px))
                sy = min(h - 1, max(0, cy - patch_size // 2 + py))
                desc[py * patch_size + px] = gray[sy, sx] / 255.0

        # 计算描述符方差，排除低纹理区域（黑色/白色平坦区域）
        var = np.var(desc)
        if var < min_variance:
            continue

        valid_corners.append(corner)
        descriptors.append(desc)

    return valid_corners, descriptors


def match_descriptors(descs1: List[np.ndarray], descs2: List[np.ndarray],
                      ratio_threshold: float = 0.6) -> List[Tuple[int, int, float]]:
    """
    匹配特征描述符 (使用Lowe's ratio test)
    返回: [(idx1, idx2, distance), ...]
    ratio_threshold: Lowe's ratio test阈值 (默认0.6，越小匹配越严格)
    """
    matches = []

    for i, d1 in enumerate(descs1):
        best_dist = float('inf')
        second_dist = float('inf')
        best_idx = -1

        for j, d2 in enumerate(descs2):
            dist = np.sum((d1 - d2) ** 2)

            if dist < best_dist:
                second_dist = best_dist
                best_dist = dist
                best_idx = j
            elif dist < second_dist:
                second_dist = dist

        # Lowe's ratio test: 只有当最佳匹配明显好于次佳匹配时才接受
        if best_dist < ratio_threshold * second_dist:
            matches.append((i, best_idx, best_dist))

    return matches


# ==================== RANSAC与单应性 ====================

def solve_homography(src_points: np.ndarray, dst_points: np.ndarray) -> Optional[np.ndarray]:
    """
    使用DLT求解单应性矩阵H，使得 dst = H * src
    src_points: Nx2 (源图像点)
    dst_points: Nx2 (目标图像点)
    返回: 3x3 单应性矩阵
    """
    if len(src_points) < 4:
        return None

    A = []
    for i in range(len(src_points)):
        x, y = src_points[i]
        u, v = dst_points[i]
        A.append([x, y, 1, 0, 0, 0, -u*x, -u*y, -u])
        A.append([0, 0, 0, x, y, 1, -v*x, -v*y, -v])

    A = np.array(A)

    # SVD分解求最小二乘
    _, _, Vt = np.linalg.svd(A)
    H = Vt[-1].reshape(3, 3)
    H /= H[2, 2]

    return H


def apply_homography(H: np.ndarray, pt: np.ndarray) -> np.ndarray:
    """应用单应性变换"""
    x, y = pt
    w = H[2, 0] * x + H[2, 1] * y + H[2, 2]
    if abs(w) < 1e-10:
        return np.array([np.inf, np.inf])
    return np.array([
        (H[0, 0] * x + H[0, 1] * y + H[0, 2]) / w,
        (H[1, 0] * x + H[1, 1] * y + H[1, 2]) / w
    ])


def invert_homography(H: np.ndarray) -> np.ndarray:
    """求逆单应性矩阵"""
    return np.linalg.inv(H)


def ransac_filter(matches: List[Tuple[int, int, float]],
                  corners1: List[dict], corners2: List[dict],
                  iterations: int = 1000, threshold: float = 5.0) -> Tuple[List[Tuple[int, int, float]], np.ndarray]:
    """
    RANSAC过滤离群点
    返回: (内点匹配列表, 最佳单应性矩阵)
    """
    best_inliers = []
    best_H = None

    for _ in range(iterations):
        if len(matches) < 4:
            break

        # 随机选择4个匹配
        indices = np.random.choice(len(matches), 4, replace=False)

        # src是img2的点，dst是img1的点，这样H满足: img1 = H @ img2
        src_pts = np.array([[corners2[matches[i][1]]['x'], corners2[matches[i][1]]['y']]
                           for i in indices])
        dst_pts = np.array([[corners1[matches[i][0]]['x'], corners1[matches[i][0]]['y']]
                           for i in indices])

        H = solve_homography(src_pts, dst_pts)
        if H is None:
            continue

        # 计算内点: 验证 img2 的点经过 H 变换后接近 img1 的点
        inliers = []

        for match in matches:
            pt2 = np.array([corners2[match[1]]['x'], corners2[match[1]]['y']])
            projected = apply_homography(H, pt2)
            pt1 = np.array([corners1[match[0]]['x'], corners1[match[0]]['y']])

            dist = np.linalg.norm(projected - pt1)
            if dist < threshold:
                inliers.append(match)

        if len(inliers) > len(best_inliers):
            best_inliers = inliers
            best_H = H

    return best_inliers, best_H


# ==================== 图像融合 ====================

def bilinear_interpolate(img: np.ndarray, x: float, y: float) -> Tuple[float, float, float]:
    """双线性插值"""
    h, w = img.shape[:2]

    x0, y0 = int(x), int(y)
    x1, y1 = x0 + 1, y0 + 1

    if x0 < 0 or x1 >= w or y0 < 0 or y1 >= h:
        return 0.0, 0.0, 0.0

    fx, fy = x - x0, y - y0

    if len(img.shape) == 3:
        p00 = img[y0, x0]
        p01 = img[y0, x1]
        p10 = img[y1, x0]
        p11 = img[y1, x1]

        r = p00[0] * (1-fx) * (1-fy) + p01[0] * fx * (1-fy) + p10[0] * (1-fx) * fy + p11[0] * fx * fy
        g = p00[1] * (1-fx) * (1-fy) + p01[1] * fx * (1-fy) + p10[1] * (1-fx) * fy + p11[1] * fx * fy
        b = p00[2] * (1-fx) * (1-fy) + p01[2] * fx * (1-fy) + p10[2] * (1-fx) * fy + p11[2] * fx * fy
        return r, g, b
    else:
        p00 = img[y0, x0]
        p01 = img[y0, x1]
        p10 = img[y1, x0]
        p11 = img[y1, x1]
        return (p00 * (1-fx) * (1-fy) + p01 * fx * (1-fy) + p10 * (1-fx) * fy + p11 * fx * fy,)


def blend_images(img1: np.ndarray, img2: np.ndarray, H: np.ndarray,
                 blend_mode: str = 'none') -> np.ndarray:
    """
    将img2通过单应性变换H融合到img1上
    H: 从img2到img1的变换 (即 img1_point = H @ img2_point)
    blend_mode: 'none'(直接拼接), 'feather'(羽化融合), 'linear'(线性融合)
    """
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]

    # 计算输出画布边界
    corners1 = np.array([[0, 0], [w1, 0], [0, h1], [w1, h1]], dtype=np.float32)
    corners2 = np.array([[0, 0], [w2, 0], [0, h2], [w2, h2]], dtype=np.float32)

    # 变换img2的角点到img1坐标系
    transformed_corners = []
    H_inv = invert_homography(H)
    for i in range(4):
        pt = apply_homography(H, corners2[i])
        transformed_corners.append(pt)

    transformed_corners = np.array(transformed_corners)

    # 计算输出边界
    all_corners = np.vstack([corners1, transformed_corners])
    min_x = int(np.floor(np.min(all_corners[:, 0])))
    min_y = int(np.floor(np.min(all_corners[:, 1])))
    max_x = int(np.ceil(np.max(all_corners[:, 0])))
    max_y = int(np.ceil(np.max(all_corners[:, 1])))

    # 计算img2在画布上的实际边界（用于正确的重叠区计算）
    min_x2 = np.min(transformed_corners[:, 0])
    max_x2 = np.max(transformed_corners[:, 0])
    min_y2 = np.min(transformed_corners[:, 1])
    max_y2 = np.max(transformed_corners[:, 1])

    out_w = max_x - min_x
    out_h = max_y - min_y

    # 创建掩码追踪哪些像素已被img1或img2填充
    mask1 = np.zeros((out_h, out_w), dtype=np.bool_)
    mask2 = np.zeros((out_h, out_w), dtype=np.bool_)

    # 创建输出画布
    output = np.zeros((out_h, out_w, 3), dtype=np.float64)

    # 绘制img1
    for y in range(h1):
        for x in range(w1):
            oy, ox = y - min_y, x - min_x
            if 0 <= oy < out_h and 0 <= ox < out_w:
                output[oy, ox] = img1[y, x]
                mask1[oy, ox] = True

    # 绘制img2 (使用逆变换)
    for oy in range(out_h):
        for ox in range(out_w):
            # 逆映射: 从输出坐标找到img2中的源坐标
            src_x = H_inv[0, 0] * (ox + min_x) + H_inv[0, 1] * (oy + min_y) + H_inv[0, 2]
            src_y = H_inv[1, 0] * (ox + min_x) + H_inv[1, 1] * (oy + min_y) + H_inv[1, 2]
            src_w = H_inv[2, 0] * (ox + min_x) + H_inv[2, 1] * (oy + min_y) + H_inv[2, 2]
            sx, sy = src_x / src_w, src_y / src_w

            if 0 <= sx < w2 and 0 <= sy < h2:
                r, g, b = bilinear_interpolate(img2, sx, sy)
                pixel = np.array([r, g, b])

                if mask1[oy, ox]:
                    # 在重叠区域，根据融合模式计算权重
                    if blend_mode == 'none':
                        # 直接覆盖
                        output[oy, ox] = pixel
                    elif blend_mode == 'linear' or blend_mode == 'feather':
                        # 计算img2在画布上的重叠区域边界
                        # 假设img2是从min_x2延伸到max_x2
                        # rel_x: 0表示img2左边缘(靠近img1), 1表示img2右边缘
                        img2_width = max_x2 - min_x2
                        if img2_width > 1:
                            # 计算当前像素在img2覆盖区域内的相对位置
                            # 左边缘=0, 右边缘=1
                            rel_x = (ox + min_x - min_x2) / img2_width
                            rel_x = max(0.0, min(1.0, rel_x))
                        else:
                            rel_x = 0.5

                        if blend_mode == 'feather':
                            # 羽化融合：在重叠区域边界处渐变
                            # rel_x=0（左边缘，靠近img1）时完全用img1
                            # rel_x=1（右边缘，远离img1）时完全用img2
                            fade_width = 0.15
                            dist_to_edge = min(rel_x, 1.0 - rel_x)
                            weight = 1.0 - dist_to_edge / fade_width if dist_to_edge < fade_width else 1.0
                            weight = max(0.0, min(1.0, weight))
                        else:
                            # 线性融合：rel_x从0到1，weight从0到1
                            # 即左边缘用img1，右边缘用img2
                            weight = rel_x

                        output[oy, ox] = output[oy, ox] * (1 - weight) + pixel * weight
                else:
                    # 非重叠区域，直接绘制img2
                    output[oy, ox] = pixel

                mask2[oy, ox] = True

    return output.astype(np.uint8)


# ==================== 全景拼接 ====================

def find_transform(img1: np.ndarray, img2: np.ndarray,
                  harris_k: float = 0.05, harris_threshold: float = 0.1,
                  max_corners: int = 100) -> np.ndarray:
    """
    找到从img2到img1的单应性变换
    harris_k: Harris响应函数参数 (通常0.04-0.06)
    harris_threshold: Harris角点检测阈值因子 (默认0.1)
    max_corners: 最大角点数量 (默认100)
    """
    gray1 = to_grayscale(img1)
    gray2 = to_grayscale(img2)

    # Harris角点检测
    corners1 = harris_corner_detection(gray1, k=harris_k, threshold_factor=harris_threshold)[:max_corners]
    corners2 = harris_corner_detection(gray2, k=harris_k, threshold_factor=harris_threshold)[:max_corners]

    # 计算描述符（过滤掉低纹理区域）
    valid_corners1, descs1 = compute_simple_descriptors(corners1, gray1)
    valid_corners2, descs2 = compute_simple_descriptors(corners2, gray2)

    # 如果有效角点不足，降低阈值重试
    if len(valid_corners1) < 4 or len(valid_corners2) < 4:
        corners1 = harris_corner_detection(gray1, k=harris_k, threshold_factor=harris_threshold * 0.5)[:max_corners]
        corners2 = harris_corner_detection(gray2, k=harris_k, threshold_factor=harris_threshold * 0.5)[:max_corners]
        valid_corners1, descs1 = compute_simple_descriptors(corners1, gray1)
        valid_corners2, descs2 = compute_simple_descriptors(corners2, gray2)

    # 匹配
    matches = match_descriptors(descs1, descs2, ratio_threshold=0.6)

    if len(matches) < 4:
        # Fallback: 简单的平移变换（假设img2在img1的右边，向左偏移30%）
        return np.array([[1, 0, -img2.shape[1] * 0.3],
                         [0, 1, 0],
                         [0, 0, 1]], dtype=np.float64)

    # RANSAC过滤（使用有效角点）
    inliers, H = ransac_filter(matches, valid_corners1, valid_corners2, iterations=2000, threshold=8.0)

    if H is None or len(inliers) < 4:
        # 如果内点不足，尝试更宽松的阈值
        inliers, H = ransac_filter(matches, valid_corners1, valid_corners2, iterations=3000, threshold=15.0)

    if H is None or len(inliers) < 4:
        return np.array([[1, 0, -img2.shape[1] * 0.3],
                         [0, 1, 0],
                         [0, 0, 1]], dtype=np.float64)

    return H


def stitch_panorama(images: List[np.ndarray], blend_mode: str = 'feather') -> np.ndarray:
    """
    拼接多幅图像形成全景图
    """
    if len(images) == 0:
        raise ValueError("No images provided")
    if len(images) == 1:
        return images[0]

    stitched = images[0]

    for i in range(1, len(images)):
        # 找到从images[i]到stitched的变换
        H = find_transform(stitched, images[i])
        # 融合
        stitched = blend_images(stitched, images[i], H, blend_mode)

    return stitched


# ==================== 主函数 / 测试 ====================

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        # 测试: 加载图像并运行边缘检测
        img_path = sys.argv[1]
        img = np.array(Image.open(img_path).convert('RGB'))
        gray = to_grayscale(img)

        print(f"Image shape: {img.shape}")
        print("Running Canny edge detection...")

        result = canny_edge_detection(gray, sigma=1.4, low_thresh=20, high_thresh=80)

        # 保存结果
        edges_img = np.stack([result['edges']] * 3, axis=-1)
        Image.fromarray(edges_img).save("edges.png")
        print("Edge detection result saved to edges.png")

        print(f"Detected {np.sum(result['edges'] > 0)} edge pixels")
    else:
        print("Usage: python image_algorithms.py <image_path>")
        print("\nAvailable functions:")
        print("  - canny_edge_detection(gray, sigma, low_thresh, high_thresh)")
        print("  - harris_corner_detection(gray, k, threshold_factor)")
        print("  - sift_like_detection(gray, octaves, contrast_threshold)")
        print("  - match_descriptors(descs1, descs2)")
        print("  - ransac_filter(matches, corners1, corners2)")
        print("  - stitch_panorama(images, blend_mode)")
        print("\nBlend modes for stitch_panorama:")
        print("  - 'none': 直接拼接 (无融合)")
        print("  - 'linear': 线性融合")
        print("  - 'feather': 羽化融合 (边缘渐变)")
        print("  - 'pyramid': 金字塔融合")


def compare_blend_modes(img1: np.ndarray, img2: np.ndarray) -> dict:
    """
    对比三种融合模式的效果
    返回各模式的结果图像字典
    """
    # 计算变换矩阵
    H = find_transform(img1, img2)

    modes = ['none', 'linear', 'feather', 'pyramid']
    results = {}

    for mode in modes:
        blended = blend_images(img1, img2, H, blend_mode=mode)
        results[mode] = blended

    return results


# ==================== 金字塔融合 ====================

def downsample(img: np.ndarray) -> np.ndarray:
    """下采样图像 (高斯金字塔降采样)"""
    h, w = img.shape[:2]
    new_h, new_w = h // 2, w // 2
    result = np.zeros((new_h, new_w, img.shape[2]) if len(img.shape) == 3 else (new_h, new_w),
                      dtype=img.dtype)
    for y in range(new_h):
        for x in range(new_w):
            if len(img.shape) == 3:
                result[y, x] = 0.25 * (img[2*y, 2*x] + img[2*y+1, 2*x] +
                                       img[2*y, 2*x+1] + img[2*y+1, 2*x+1])
            else:
                result[y, x] = 0.25 * (img[2*y, 2*x] + img[2*y+1, 2*x] +
                                       img[2*y, 2*x+1] + img[2*y+1, 2*x+1])
    return result


def upsample(img: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """上采样图像到目标尺寸 (双线性插值)"""
    h, w = img.shape[:2]
    if len(img.shape) == 3:
        result = np.zeros((target_h, target_w, img.shape[2]), dtype=img.dtype)
    else:
        result = np.zeros((target_h, target_w), dtype=img.dtype)

    scale_y = target_h / h
    scale_x = target_w / w

    for y in range(target_h):
        for x in range(target_w):
            src_y = y / scale_y
            src_x = x / scale_x
            y0, x0 = int(src_y), int(src_x)
            y1, x1 = min(y0 + 1, h - 1), min(x0 + 1, w - 1)
            fy, fx = src_y - y0, src_x - x0

            if len(img.shape) == 3:
                result[y, x] = (img[y0, x0] * (1-fy) * (1-fx) +
                               img[y0, x1] * (1-fy) * fx +
                               img[y1, x0] * fy * (1-fx) +
                               img[y1, x1] * fy * fx)
            else:
                result[y, x] = (img[y0, x0] * (1-fy) * (1-fx) +
                               img[y0, x1] * (1-fy) * fx +
                               img[y1, x0] * fy * (1-fx) +
                               img[y1, x1] * fy * fx)
    return result


def create_laplacian_pyramid(img: np.ndarray, levels: int = 4) -> list:
    """创建拉普拉斯金字塔"""
    gaussian_pyramid = []
    current = img.astype(np.float64)

    # 构建高斯金字塔
    for i in range(levels):
        gaussian_pyramid.append(current)
        h, w = current.shape[:2]
        if h > 16 and w > 16:
            current = downsample(current)

    # 构建拉普拉斯金字塔（相邻层相减）
    laplacian_pyramid = []
    for i in range(len(gaussian_pyramid) - 1):
        h, w = gaussian_pyramid[i].shape[:2]
        upsampled = upsample(gaussian_pyramid[i + 1], h, w) * 4
        laplacian = gaussian_pyramid[i] - upsampled
        laplacian_pyramid.append(laplacian)

    laplacian_pyramid.append(gaussian_pyramid[-1])
    return laplacian_pyramid


def pyramid_blend(img1: np.ndarray, img2: np.ndarray, mask: np.ndarray,
                  levels: int = 4) -> np.ndarray:
    """
    金字塔融合算法 (Burt & Adelson)
    mask: 0-1之间的权重图，0表示完全使用img1，1表示完全使用img2
    返回: 融合后的图像
    """
    # 创建mask的高斯金字塔
    mask_pyramid = []
    current_mask = mask.astype(np.float64)

    for i in range(levels):
        mask_pyramid.append(current_mask)
        h, w = current_mask.shape[:2]
        if h > 8 and w > 8:
            current_mask = downsample(current_mask)

    # 创建拉普拉斯金字塔
    lap1 = create_laplacian_pyramid(img1.astype(np.float64), levels)
    lap2 = create_laplacian_pyramid(img2.astype(np.float64), levels)

    # 融合金字塔
    blended_pyramid = []
    for i in range(len(lap1)):
        mask_resized = mask_pyramid[i]
        if mask_resized.shape != lap1[i].shape[:2]:
            # 调整mask大小
            new_h, new_w = lap1[i].shape[:2]
            mask_resized = np.array(
                Image.fromarray((mask_resized * 255).astype(np.uint8))
                .resize((new_w, new_h), Image.BILINEAR)
            ) / 255.0

        # blend = lap1 * (1 - mask) + lap2 * mask
        if len(lap1[i].shape) == 3:
            blended = lap1[i] * (1 - mask_resized[..., np.newaxis]) + \
                      lap2[i] * mask_resized[..., np.newaxis]
        else:
            blended = lap1[i] * (1 - mask_resized) + lap2[i] * mask_resized
        blended_pyramid.append(blended)

    # 从金字塔重建
    result = blended_pyramid[-1]
    for i in range(len(blended_pyramid) - 2, -1, -1):
        h, w = blended_pyramid[i].shape[:2]
        result = upsample(result, h, w) * 4 + blended_pyramid[i]

    return np.clip(result, 0, 255).astype(np.uint8)


def create_test_images_with_overlap() -> Tuple[np.ndarray, np.ndarray]:
    """
    创建两个有重叠区域的测试图像用于拼接测试
    """
    # 创建左右重叠的图像
    w, h = 400, 300

    # 左图像：左侧是内容，右侧是黑色
    img1 = np.zeros((h, w, 3), dtype=np.uint8)
    # 右图像：左侧是黑色，右侧是内容
    img2 = np.zeros((h, w, 3), dtype=np.uint8)

    # 添加内容 - 使用渐变和形状使得重叠区域有明显差异
    # 左图像内容
    for y in range(h):
        for x in range(w):
            if 50 <= x <= 300 and 50 <= y <= 250:
                # 添加渐变背景
                img1[y, x] = [int(100 + x * 0.3), int(50 + y * 0.2), 150]
                # 添加一些特征
                if 80 <= x <= 120 and 80 <= y <= 120:
                    img1[y, x] = [255, 100, 100]  # 红色方块
                if 180 <= x <= 220 and 150 <= y <= 200:
                    img1[y, x] = [100, 255, 100]  # 绿色方块

    # 右图像内容（向左偏移40像素）
    offset = 40
    for y in range(h):
        for x in range(w):
            src_x = x - offset
            if 50 <= src_x <= 300 and 50 <= y <= 250:
                img2[y, x] = [int(100 + src_x * 0.3), int(50 + y * 0.2), 150]
                if 80 <= src_x <= 120 and 80 <= y <= 120:
                    img2[y, x] = [255, 100, 100]  # 红色方块
                if 180 <= src_x <= 220 and 150 <= y <= 200:
                    img2[y, x] = [100, 255, 100]  # 绿色方块

    return img1, img2
