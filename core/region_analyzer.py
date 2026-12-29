"""区域色彩分析模块（FR-08）

对应设计文档中的"图片局部框选多区域色彩分析"：

1. 用户在图片画布上拖出多个矩形，每个矩形是一条独立的分析任务；
2. 模块负责把"画布坐标"换算回"图片原始像素坐标"，避免缩放后取错位置；
3. 对每个区域单独裁剪、降采样、取色，产出该区域的主色卡；
4. 结果可进一步写入配色管理（收藏），因此需要保存足够的信息用于回看。

坐标系约定
----------
- 画布坐标：以控件左上角为原点，单位是屏幕像素；
- 图片坐标：以原图左上角为原点，单位是原图像素；
- 两者通过 :class:`ViewTransform` 换算，缩放比例由"适应窗口"计算得出。
"""

from __future__ import annotations

# 标准库导入
from dataclasses import dataclass, field

# 第三方库导入
from PIL import Image

# 项目模块导入
from .image_quantizer import ImageQuantizer
from .logger import get_logger

logger = get_logger("region_analyzer")

# 一个有效区域的最小边长（画布像素），太小容易误操作
MIN_REGION_SIDE = 12

# 一个有效区域的最小面积占比（相对整图），低于该值提示用户
MIN_AREA_RATIO = 0.001


@dataclass(frozen=True)
class RegionRect:
    """图片坐标系下的矩形

    Attributes:
        x: 左上角 x（原图像素）
        y: 左上角 y（原图像素）
        width: 宽（原图像素）
        height: 高（原图像素）
    """

    x: int
    y: int
    width: int
    height: int

    def __post_init__(self) -> None:
        """初始化后做一次整数化，避免浮点误差累积"""
        object.__setattr__(self, 'x', int(round(self.x)))
        object.__setattr__(self, 'y', int(round(self.y)))
        object.__setattr__(self, 'width', max(1, int(round(self.width))))
        object.__setattr__(self, 'height', max(1, int(round(self.height))))

    @property
    def left(self) -> int:
        """左边界"""
        return self.x

    @property
    def top(self) -> int:
        """上边界"""
        return self.y

    @property
    def right(self) -> int:
        """右边界（不含）"""
        return self.x + self.width

    @property
    def bottom(self) -> int:
        """下边界（不含）"""
        return self.y + self.height

    @property
    def area(self) -> int:
        """区域像素面积"""
        return self.width * self.height

    def clamp(self, image_size: tuple[int, int]) -> 'RegionRect':
        """把矩形限制在图片范围内

        Args:
            image_size: (宽, 高)

        Returns:
            RegionRect: 裁剪后的新矩形
        """
        img_w, img_h = image_size
        left = max(0, min(self.x, img_w - 1))
        top = max(0, min(self.y, img_h - 1))
        right = max(left + 1, min(self.right, img_w))
        bottom = max(top + 1, min(self.bottom, img_h))
        return RegionRect(left, top, right - left, bottom - top)

    def is_valid(self, image_size: tuple[int, int]) -> bool:
        """判断区域是否满足最小面积要求

        Args:
            image_size: (宽, 高)

        Returns:
            bool: 是否有效
        """
        img_w, img_h = image_size
        if img_w <= 0 or img_h <= 0:
            return False
        if self.width < 4 or self.height < 4:
            return False
        return (self.area / float(img_w * img_h)) >= MIN_AREA_RATIO

    def to_dict(self) -> dict[str, int]:
        """序列化为字典（用于保存到配置文件）"""
        return {'x': self.x, 'y': self.y, 'width': self.width, 'height': self.height}

    @classmethod
    def from_dict(cls, data: dict) -> 'RegionRect':
        """从字典恢复矩形"""
        return cls(
            int(data.get('x', 0)),
            int(data.get('y', 0)),
            int(data.get('width', 1)),
            int(data.get('height', 1))
        )


@dataclass
class RegionResult:
    """单个区域的分析结果

    Attributes:
        index: 区域编号，从 1 开始
        rect: 区域在原图中的位置
        palette: 该区域的主色列表
        weights: 各主色在该区域内的占比
        thumbnail: 区域缩略图（PIL）
        area_ratio: 区域面积占整图比例
        average_color: 区域平均色
        elapsed_ms: 分析耗时（毫秒），用于性能说明
    """

    index: int
    rect: RegionRect
    palette: list[tuple[int, int, int]] = field(default_factory=list)
    weights: list[float] = field(default_factory=list)
    thumbnail: Image.Image | None = None
    area_ratio: float = 0.0
    average_color: tuple[int, int, int] = (0, 0, 0)
    elapsed_ms: float = 0.0

    @property
    def dominant(self) -> tuple[int, int, int]:
        """区域主色（取色列表第一位）"""
        return self.palette[0] if self.palette else self.average_color

    @property
    def dominant_hex(self) -> str:
        """区域主色的 HEX 字符串"""
        r, g, b = self.dominant
        return f"#{r:02X}{g:02X}{b:02X}"

    def palette_hex(self) -> list[str]:
        """主色列表的 HEX 字符串列表"""
        return [f"#{r:02X}{g:02X}{b:02X}" for r, g, b in self.palette]


class ViewTransform:
    """画布坐标与图片坐标的双向换算

    "适应窗口"显示时图片四周可能留有空白，因此需要同时记录缩放比例与偏移。
    """

    def __init__(
        self,
        scale: float = 1.0,
        offset_x: float = 0.0,
        offset_y: float = 0.0,
        image_size: tuple[int, int] = (0, 0)
    ) -> None:
        """初始化换算器

        Args:
            scale: 图片像素 → 画布像素的缩放比例
            offset_x: 图片左上角在画布中的 x 偏移
            offset_y: 图片左上角在画布中的 y 偏移
            image_size: 原图尺寸 (宽, 高)
        """
        self.scale = max(1e-6, float(scale))
        self.offset_x = float(offset_x)
        self.offset_y = float(offset_y)
        self.image_size = image_size

    @classmethod
    def fit(
        cls,
        image_size: tuple[int, int],
        view_size: tuple[int, int],
        margin: int = 8
    ) -> 'ViewTransform':
        """按"适应窗口"的方式计算换算参数

        Args:
            image_size: 原图尺寸
            view_size: 画布控件尺寸
            margin: 四周留白

        Returns:
            ViewTransform: 换算器
        """
        img_w, img_h = image_size
        view_w, view_h = view_size
        if img_w <= 0 or img_h <= 0 or view_w <= 0 or view_h <= 0:
            return cls(1.0, 0.0, 0.0, image_size)

        available_w = max(1, view_w - margin * 2)
        available_h = max(1, view_h - margin * 2)
        scale = min(available_w / float(img_w), available_h / float(img_h))
        draw_w = img_w * scale
        draw_h = img_h * scale
        offset_x = (view_w - draw_w) / 2.0
        offset_y = (view_h - draw_h) / 2.0
        return cls(scale, offset_x, offset_y, image_size)

    # ==================== 单点换算 ====================
    def to_image_point(self, x: float, y: float) -> tuple[float, float]:
        """画布坐标 → 图片坐标"""
        return ((x - self.offset_x) / self.scale, (y - self.offset_y) / self.scale)

    def to_view_point(self, x: float, y: float) -> tuple[float, float]:
        """图片坐标 → 画布坐标"""
        return (x * self.scale + self.offset_x, y * self.scale + self.offset_y)

    # ==================== 矩形换算 ====================
    def to_image_rect(self, rect: tuple[float, float, float, float]) -> RegionRect:
        """画布矩形 → 图片矩形（自动裁剪到图片范围）

        Args:
            rect: 画布坐标下的 (x, y, w, h)

        Returns:
            RegionRect: 图片坐标下的矩形
        """
        x, y, w, h = rect
        left, top = self.to_image_point(x, y)
        right, bottom = self.to_image_point(x + w, y + h)
        image_rect = RegionRect(
            round(left), round(top),
            round(right - left), round(bottom - top)
        )
        return image_rect.clamp(self.image_size) if self.image_size != (0, 0) else image_rect

    def to_view_rect(self, rect: RegionRect) -> tuple[float, float, float, float]:
        """图片矩形 → 画布矩形

        Args:
            rect: 图片坐标下的矩形

        Returns:
            tuple: 画布坐标下的 (x, y, w, h)
        """
        x, y = self.to_view_point(rect.x, rect.y)
        x2, y2 = self.to_view_point(rect.right, rect.bottom)
        return (x, y, x2 - x, y2 - y)


class RegionAnalyzer:
    """区域分析器

    无状态，可在工作线程中复用。取色逻辑委托给 :class:`ImageQuantizer`。
    """

    def __init__(self, quantizer: ImageQuantizer | None = None) -> None:
        """初始化分析器

        Args:
            quantizer: 取色量化器，为空时新建一个
        """
        self._quantizer = quantizer or ImageQuantizer()

    @property
    def quantizer(self) -> ImageQuantizer:
        """内部使用的量化器"""
        return self._quantizer

    def crop(self, image: Image.Image, rect: RegionRect) -> Image.Image:
        """按区域裁剪图片

        Args:
            image: 原图（PIL）
            rect: 图片坐标下的矩形

        Returns:
            Image.Image: 裁剪结果
        """
        safe_rect = rect.clamp(image.size)
        return image.crop((safe_rect.left, safe_rect.top, safe_rect.right, safe_rect.bottom))

    def analyze(
        self,
        image: Image.Image,
        rects: list[RegionRect],
        count: int = 5,
        algorithm: str | None = None,
        skip_invalid: bool = True
    ) -> list[RegionResult]:
        """批量分析多个区域

        Args:
            image: 原图（PIL）
            rects: 待分析的区域列表（图片坐标）
            count: 每个区域取几种主色
            algorithm: 取色算法，默认使用量化器配置
            skip_invalid: 是否跳过过小的无效区域

        Returns:
            list[RegionResult]: 分析结果，顺序与输入一致（跳过项不出现）
        """
        if image is None:
            return []

        results: list[RegionResult] = []
        image_area = float(image.size[0] * image.size[1]) or 1.0

        for index, rect in enumerate(rects, start=1):
            if skip_invalid and not rect.is_valid(image.size):
                logger.warning(f"区域 {index} 过小，已跳过: {rect}")
                continue

            cropped = self.crop(image, rect)
            palette = self._quantizer.extract_palette(cropped, count=count, algorithm=algorithm)
            weights = self._quantizer.palette_weights(cropped, palette) if palette else []
            thumbnail = self._make_thumbnail(cropped)
            average = self._quantizer.average_color(cropped)

            results.append(RegionResult(
                index=len(results) + 1,
                rect=rect.clamp(image.size),
                palette=palette,
                weights=weights,
                thumbnail=thumbnail,
                area_ratio=rect.area / image_area,
                average_color=average
            ))

        return results

    @staticmethod
    def _make_thumbnail(image: Image.Image, size: int = 64) -> Image.Image:
        """生成区域缩略图（用于列表展示）

        Args:
            image: 裁剪后的区域图
            size: 缩略图最长边

        Returns:
            Image.Image: 缩略图
        """
        thumb = image.copy()
        thumb.thumbnail((size, size), Image.BILINEAR)
        return thumb
