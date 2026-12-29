"""图片取色量化模块

在原有 ``core.color.extract_dominant_colors`` 的基础上做一层封装，
为 AI 扩展功能（区域分析、色彩质量评价）提供统一的取色入口：

1. 统一降采样，保证单次取色耗时可控（最长边 400px 以内）；
2. 统一返回"主色 + 权重"结构，权重用于质量评价中的色彩平衡度计算；
3. 支持 MMCQ / K-Means 两种算法的切换，便于对照测试。

本模块不修改原有 ``core/color.py`` 的源码，只在其之上组合调用。
"""

from __future__ import annotations

# 第三方库导入
import numpy as np
from PIL import Image

# 项目模块导入
from .color import extract_dominant_colors, rgb_to_hsb
from .logger import get_logger

logger = get_logger("image_quantizer")

# 取色前统一降采样的最长边（像素）
MAX_SAMPLE_SIDE = 400


class ImageQuantizer:
    """图片取色量化器

    对同一张图片可反复调用，内部不持有图片状态，线程安全。

    Attributes:
        algorithm: 取色算法，``'mmcq'`` 或 ``'kmeans'``
    """

    def __init__(self, algorithm: str = 'mmcq') -> None:
        """初始化量化器

        Args:
            algorithm: 取色算法名称，默认 MMCQ（中位切分）
        """
        self.algorithm = algorithm if algorithm in ('mmcq', 'kmeans') else 'mmcq'

    # ==================== 预处理 ====================
    def prepare(self, image: Image.Image) -> Image.Image:
        """把图片统一转换为 RGB 并降采样

        Args:
            image: PIL 图片对象

        Returns:
            Image.Image: 处理后的 RGB 图片（最长边不超过 400px）
        """
        if image is None:
            raise ValueError("图片对象为空")

        if image.mode != 'RGB':
            image = image.convert('RGB')

        width, height = image.size
        longest = max(width, height)
        if longest <= MAX_SAMPLE_SIDE:
            return image

        scale = MAX_SAMPLE_SIDE / float(longest)
        new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
        # 用 BILINEAR 而不是 LANCZOS：取色场景不需要极致锐度，速度快 3 倍左右
        return image.resize(new_size, Image.BILINEAR)

    # ==================== 取色 ====================
    def extract_palette(
        self,
        image: Image.Image,
        count: int = 5,
        algorithm: str | None = None
    ) -> list[tuple[int, int, int]]:
        """提取图片主色

        Args:
            image: PIL 图片对象（可以是整图，也可以是区域裁剪图）
            count: 主色数量，内部会裁剪到 3~8
            algorithm: 本次调用使用的算法，为空时使用实例默认算法

        Returns:
            list[tuple[int, int, int]]: 按重要性排序的 RGB 主色列表
        """
        algo = algorithm or self.algorithm
        count = max(3, min(8, int(count)))

        prepared = self.prepare(image)
        sample_step = 2 if max(prepared.size) <= 200 else 3

        # 注意：PIL 图片同时拥有 width/height 属性（int），会被 core.color 误判为 QImage，
        # 因此这里统一先转成 numpy 像素数组，走 original_pixels 分支。
        pixels = np.asarray(prepared, dtype=np.uint8)

        try:
            colors = extract_dominant_colors(
                None,
                count=count,
                sample_step=sample_step,
                original_pixels=pixels,
                algorithm=algo
            )
        except Exception as error:
            # 纯色/极少数颜色的图片会让 k-means++ 初始化出现 0 概率（上游已知边界情况），
            # 这里降级到 MMCQ，保证界面始终有结果可用。
            logger.warning(f"取色算法 {algo} 失败，降级为 mmcq: error={error}")
            try:
                colors = extract_dominant_colors(
                    None,
                    count=count,
                    sample_step=sample_step,
                    original_pixels=pixels,
                    algorithm='mmcq'
                )
            except Exception as fallback_error:  # 取色失败不应让整个界面崩溃
                logger.error(f"主色提取失败: error={fallback_error}", exc_info=True)
                return []

        # 去重（同一颜色可能出现两次），最多保留 count 个
        unique: list[tuple[int, int, int]] = []
        for color in colors:
            rgb = tuple(int(v) for v in color[:3])
            if all(sum(abs(a - b) for a, b in zip(rgb, c)) > 12 for c in unique):
                unique.append(rgb)
            if len(unique) >= count:
                break

        return unique

    # ==================== 权重与统计 ====================
    def palette_weights(
        self,
        image: Image.Image,
        palette: list[tuple[int, int, int]]
    ) -> list[float]:
        """计算各主色在图片中的面积占比

        实现方式：把图片像素归到距离最近的调色板颜色，统计各类的像素比例。
        在 400px 降采样图上做全量计算，单张图约 10~20ms。

        Args:
            image: PIL 图片对象
            palette: 主色列表

        Returns:
            list[float]: 与 palette 等长的权重列表，总和为 1
        """
        if not palette:
            return []

        prepared = self.prepare(image)
        pixels = np.asarray(prepared, dtype=np.int16).reshape(-1, 3)
        if pixels.size == 0:
            return [1.0 / len(palette)] * len(palette)

        palette_array = np.asarray([tuple(c[:3]) for c in palette], dtype=np.int16)

        # 分块计算，避免大图内存峰值
        counts = np.zeros(len(palette), dtype=np.int64)
        chunk = 200_000
        for start in range(0, pixels.shape[0], chunk):
            block = pixels[start:start + chunk]
            # (N,1,3) - (1,K,3) → (N,K,3)，求平方和得到距离
            diff = block[:, None, :] - palette_array[None, :, :]
            distances = np.sum(diff.astype(np.int32) ** 2, axis=2)
            nearest = np.argmin(distances, axis=1)
            counts += np.bincount(nearest, minlength=len(palette))

        total = float(counts.sum())
        if total <= 0:
            return [1.0 / len(palette)] * len(palette)

        return [float(c) / total for c in counts]

    def average_color(self, image: Image.Image) -> tuple[int, int, int]:
        """计算图片平均色

        Args:
            image: PIL 图片对象

        Returns:
            tuple[int, int, int]: 平均 RGB
        """
        prepared = self.prepare(image)
        array = np.asarray(prepared, dtype=np.float32).reshape(-1, 3)
        if array.size == 0:
            return (0, 0, 0)
        mean = array.mean(axis=0)
        return (int(mean[0]), int(mean[1]), int(mean[2]))

    def color_stats(self, image: Image.Image) -> dict[str, float]:
        """统计图片的色彩特征（全部归一到 0~1）

        Args:
            image: PIL 图片对象

        Returns:
            dict: 包含 mean_saturation、mean_value、value_range、
                saturation_std、hue_coverage 五项统计
        """
        prepared = self.prepare(image)
        pixels = np.asarray(prepared, dtype=np.float32).reshape(-1, 3) / 255.0
        if pixels.shape[0] == 0:
            return {
                'mean_saturation': 0.0,
                'mean_value': 0.0,
                'value_range': 0.0,
                'saturation_std': 0.0,
                'hue_coverage': 0.0,
            }

        # 向量化计算 HSV，避免逐像素调用 rgb_to_hsb
        r, g, b = pixels[:, 0], pixels[:, 1], pixels[:, 2]
        max_c = np.max(pixels, axis=1)
        min_c = np.min(pixels, axis=1)
        delta = max_c - min_c

        saturation = np.where(max_c > 0, delta / np.maximum(max_c, 1e-6), 0.0)
        value = max_c

        hue = np.zeros_like(max_c)
        mask = delta > 1e-6
        r_mask = mask & (max_c == r)
        g_mask = mask & (max_c == g) & ~r_mask
        b_mask = mask & ~r_mask & ~g_mask
        hue[r_mask] = ((g[r_mask] - b[r_mask]) / delta[r_mask]) % 6
        hue[g_mask] = (b[g_mask] - r[g_mask]) / delta[g_mask] + 2
        hue[b_mask] = (r[b_mask] - g[b_mask]) / delta[b_mask] + 4
        hue = hue * 60.0

        # 色相覆盖度：把 360° 分成 12 个扇区，统计非空扇区比例
        effective = saturation > 0.15
        if np.any(effective):
            sectors = np.unique((hue[effective] / 30.0).astype(np.int32) % 12)
            coverage = len(sectors) / 12.0
        else:
            coverage = 0.0

        return {
            'mean_saturation': float(saturation.mean()),
            'mean_value': float(value.mean()),
            'value_range': float(np.percentile(value, 95) - np.percentile(value, 5)),
            'saturation_std': float(saturation.std()),
            'hue_coverage': float(coverage),
        }

    # ==================== 颜色信息 ====================
    @staticmethod
    def describe_color(rgb: tuple[int, int, int]) -> dict:
        """给出单个颜色的 HSB 描述（供界面显示用）

        Args:
            rgb: RGB 三元组

        Returns:
            dict: ``{'hex': '#RRGGBB', 'hsb': (h, s, b)}``
        """
        r, g, b = (int(v) for v in rgb[:3])
        h, s, v = rgb_to_hsb(r, g, b)
        return {
            'hex': f"#{r:02X}{g:02X}{b:02X}",
            'hsb': (round(h), round(s), round(v)),
        }
