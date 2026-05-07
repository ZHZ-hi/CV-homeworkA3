"""
全景拼接对比实验
实现三种拼接方式：
1. 直接拼接 (Direct Stitch) - 无融合
2. 线性拼接 (Linear Blend) - 线性过渡融合
3. 金字塔拼接 (Pyramid Blend) - 多频段融合

对比它们的拼接效果
"""

import numpy as np
from PIL import Image
from image_algorithms import (
    to_grayscale, harris_corner_detection, compute_simple_descriptors,
    match_descriptors, ransac_filter, find_transform, blend_images,
    pyramid_blend
)


def direct_stitch(img1: np.ndarray, img2: np.ndarray, H: np.ndarray) -> np.ndarray:
    """
    直接拼接 - img2直接覆盖img1的重叠区域
    特点：拼接缝隙明显，可能出现重影
    """
    return blend_images(img1, img2, H, blend_mode='none')


def linear_stitch(img1: np.ndarray, img2: np.ndarray, H: np.ndarray) -> np.ndarray:
    """
    线性拼接 - 在重叠区域使用线性渐变过渡
    特点：过渡较平滑，但可能导致整体变暗
    """
    return blend_images(img1, img2, H, blend_mode='linear')


def pyramid_stitch(img1: np.ndarray, img2: np.ndarray, H: np.ndarray) -> np.ndarray:
    """
    金字塔拼接 - 基于拉普拉斯金字塔的多频段融合
    特点：保留高频细节（如边缘），平滑低频区域（如颜色渐变）
    """
    from image_algorithms import blend_images

    # 先用羽化方式拼接，获得正确的画布尺寸
    temp_result = blend_images(img1, img2, H, blend_mode='feather')
    h_result, w_result = temp_result.shape[:2]

    # 计算img2变换后在画布上的位置，用于确定重叠区域
    h2, w2 = img2.shape[:2]
    corners2 = np.array([[0, 0], [w2, 0], [0, h2], [w2, h2]], dtype=np.float32)
    transformed_corners = []
    H_inv = np.linalg.inv(H)
    for i in range(4):
        pt = apply_homography_to_corners(H, corners2[i])
        transformed_corners.append(pt)
    transformed_corners = np.array(transformed_corners)

    # 计算img2实际覆盖的区域边界
    min_x2 = np.min(transformed_corners[:, 0])
    max_x2 = np.max(transformed_corners[:, 0])

    # 在结果画布上创建mask
    # 左半部分用img1（0），右半部分用img2（1），在重叠区域渐变
    mask = np.zeros((h_result, w_result), dtype=np.float64)
    overlap_start = int((min_x2 + max_x2) / 2)

    for y in range(h_result):
        for x in range(w_result):
            if x > overlap_start:
                mask[y, x] = min(1.0, (x - overlap_start) / (w_result - overlap_start))

    # 提取img1和img2在结果画布上的区域（用于融合）
    # img1通常在左边，img2在右边
    # 创建扩展的img1和img2（填充黑色）
    img1_padded = np.zeros((h_result, w_result, 3), dtype=np.float64)
    img2_padded = np.zeros((h_result, w_result, 3), dtype=np.float64)

    # img1放在左边
    h1, w1 = img1.shape[:2]
    img1_padded[:h1, :w1] = img1.astype(np.float64)

    # img2根据变换矩阵放置
    for y in range(h_result):
        for x in range(w_result):
            src_x = H_inv[0, 0] * x + H_inv[0, 1] * y + H_inv[0, 2]
            src_y = H_inv[1, 0] * x + H_inv[1, 1] * y + H_inv[1, 2]
            src_w = H_inv[2, 0] * x + H_inv[2, 1] * y + H_inv[2, 2]
            sx, sy = src_x / src_w, src_y / src_w
            if 0 <= sx < w2 and 0 <= sy < h2:
                img2_padded[y, x] = bilinear_interpolate_gray(img2, sx, sy)

    return pyramid_blend(img1_padded.astype(np.uint8), img2_padded.astype(np.uint8), mask, levels=4)


def apply_homography_to_corners(H, pt):
    """将齐次坐标的点应用单应性变换"""
    x, y = pt
    w = H[2, 0] * x + H[2, 1] * y + H[2, 2]
    return np.array([
        (H[0, 0] * x + H[0, 1] * y + H[0, 2]) / w,
        (H[1, 0] * x + H[1, 1] * y + H[1, 2]) / w
    ])


def bilinear_interpolate_gray(img: np.ndarray, x: float, y: float) -> np.ndarray:
    """双线性插值（返回RGB）"""
    h, w = img.shape[:2]
    x0, y0 = int(x), int(y)
    x1, y1 = min(x0 + 1, w - 1), min(y0 + 1, h - 1)
    fx, fy = x - x0, y - y0
    return (img[y0, x0] * (1-fy) * (1-fx) +
            img[y0, x1] * (1-fy) * fx +
            img[y1, x0] * fy * (1-fx) +
            img[y1, x1] * fy * fx)


def create_comparison_grid(images: list, titles: list, output_path: str,
                           cell_size: tuple = (300, 400)):
    """
    使用PIL创建对比网格图
    images: 图像列表
    titles: 标题列表
    """
    n = len(images)
    h, w = cell_size[0], cell_size[1]

    # 创建大图：2行3列
    grid_w = w * 3
    grid_h = h * 2
    grid = Image.new('RGB', (grid_w, grid_h + 60), (255, 255, 255))

    positions = [
        (0, 0), (w, 0), (2*w, 0),
        (0, h + 30), (w, h + 30), (2*w, h + 30)
    ]

    for i, (img, title) in enumerate(zip(images, titles)):
        if i >= 6:
            break
        # 调整图像大小
        img_resized = np.array(Image.fromarray(img).resize((w, h), Image.LANCZOS))
        # 转换为PIL
        pil_img = Image.fromarray(img_resized.astype(np.uint8))
        # 粘贴到网格
        grid.paste(pil_img, positions[i])

    # 添加标题
    from PIL import ImageDraw, ImageFont
    draw = ImageDraw.Draw(grid)
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except:
        font = ImageFont.load_default()

    title_positions = [
        (w//2 - 40, h//2 - 10), (w + w//2 - 40, h//2 - 10), (2*w + w//2 - 40, h//2 - 10),
        (w//2 - 80, h + 30 + h//2 - 10), (w + w//2 - 80, h + 30 + h//2 - 10), (2*w + w//2 - 80, h + 30 + h//2 - 10)
    ]

    for i, title in enumerate(titles):
        if i < len(title_positions):
            draw.text(title_positions[i], title, fill=(0, 0, 0), font=font)

    grid.save(output_path)
    print(f"对比图已保存: {output_path}")
    return grid


def compare_stitching_methods(img1: np.ndarray, img2: np.ndarray,
                                output_path: str = None) -> dict:
    """
    对比三种拼接方式的效果
    返回：各方法的结果图像字典
    """
    print("=" * 60)
    print("全景拼接对比实验")
    print("=" * 60)
    print(f"输入图像1尺寸: {img1.shape}")
    print(f"输入图像2尺寸: {img2.shape}")

    # 1. 计算单应性变换
    print("\n[1] 计算图像间的单应性变换...")
    H = find_transform(img1, img2)
    print(f"    变换矩阵H:\n{H}")

    # 2. 直接拼接
    print("\n[2] 直接拼接 (无融合)...")
    result_direct = direct_stitch(img1, img2, H)
    print(f"    输出尺寸: {result_direct.shape}")
    Image.fromarray(result_direct).save("blend_direct.png")
    print("    已保存: blend_direct.png")

    # 3. 线性拼接
    print("\n[3] 线性拼接 (线性过渡)...")
    result_linear = linear_stitch(img1, img2, H)
    print(f"    输出尺寸: {result_linear.shape}")
    Image.fromarray(result_linear).save("blend_linear_v2.png")
    print("    已保存: blend_linear_v2.png")

    # 4. 金字塔拼接
    print("\n[4] 金字塔拼接 (多频段融合)...")
    result_pyramid = pyramid_stitch(img1, img2, H)
    print(f"    输出尺寸: {result_pyramid.shape}")
    Image.fromarray(result_pyramid).save("blend_pyramid_v2.png")
    print("    已保存: blend_pyramid_v2.png")

    # 5. 创建对比可视化
    print("\n[5] 生成对比可视化图...")
    images = [img1, img2, result_direct, result_linear, result_pyramid]
    titles = ['Image 1 (Left)', 'Image 2 (Right)',
              '1. Direct Stitch\n(No Blending)',
              '2. Linear Blend\n(Linear Transition)',
              '3. Pyramid Blend\n(Multi-freq Fusion)']
    create_comparison_grid(images, titles, "panorama_comparison.png")

    return {
        'direct': result_direct,
        'linear': result_linear,
        'pyramid': result_pyramid
    }


def analyze_quality(img1: np.ndarray, img2: np.ndarray, result: np.ndarray,
                    method_name: str) -> dict:
    """分析拼接质量"""
    h, w = result.shape[:2]
    overlap_start = int(w * 0.4)
    overlap_end = int(w * 0.7)
    overlap = result[:, overlap_start:overlap_end]

    metrics = {
        'method': method_name,
        'mean': np.mean(overlap),
        'std': np.std(overlap),
        'min': np.min(overlap),
        'max': np.max(overlap)
    }
    return metrics


if __name__ == "__main__":
    import sys

    print("全景拼接对比实验")
    print("=" * 60)

    # 尝试加载测试图像
    try:
        img1 = np.array(Image.open("test_img1.png").convert('RGB'))
        img2 = np.array(Image.open("test_img2.png").convert('RGB'))
        print(f"已加载测试图像: test_img1.png, test_img2.png")
    except FileNotFoundError:
        try:
            img1 = np.array(Image.open("road_left.jpg").convert('RGB'))
            img2 = np.array(Image.open("road_right.jpg").convert('RGB'))
            print(f"已加载测试图像: road_left.jpg, road_right.jpg")
        except FileNotFoundError:
            print("错误: 未找到测试图像")
            print("请确保 test_img1.png, test_img2.png 或 road_left.jpg, road_right.jpg 在当前目录")
            sys.exit(1)

    print(f"图像尺寸: img1={img1.shape}, img2={img2.shape}")

    # 运行对比实验
    results = compare_stitching_methods(img1, img2, "panorama_comparison.png")

    # 质量分析
    print("\n" + "=" * 60)
    print("拼接质量分析")
    print("=" * 60)

    for method, result in results.items():
        metrics = analyze_quality(img1, img2, result, method)
        print(f"\n{metrics['method']}:")
        print(f"  均值: {metrics['mean']:.2f}")
        print(f"  标准差: {metrics['std']:.2f}")

    print("\n" + "=" * 60)
    print("实验结论")
    print("=" * 60)
    print("""
    1. 直接拼接 (Direct Stitch):
       - 优点: 简单快速，保留原始图像的全部细节
       - 缺点: 重叠区域有明显缝隙或重影
       - 适用场景: 重叠区域内容简单、特征少的情况

    2. 线性拼接 (Linear Blend):
       - 优点: 实现简单，过渡较为平滑
       - 缺点: 可能导致重叠区域整体变暗
       - 适用场景: 对实时性要求高的场景

    3. 金字塔拼接 (Pyramid Blend):
       - 优点: 多频段融合，高频（边缘）保真，低频（颜色）平滑
       - 缺点: 计算复杂度较高
       - 适用场景: 高质量全景拼接，婚纱摄影等
    """)
