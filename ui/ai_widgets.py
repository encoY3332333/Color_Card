"""AI 扩展功能的公共界面组件

本模块把三个 AI 界面（提示词配色、区域分析、色彩评价）共用的零件集中管理：

- :class:`AIWorker`           把耗时操作放到工作线程，避免界面卡死
- :class:`AISettingsDialog`   接口配置对话框（地址/密钥/模型 + 连通性测试）
- :class:`ColorSwatch`        单个颜色卡片（色块 + HEX + 复制）
- :class:`PaletteStrip`       一排色卡
- :class:`ScoreRing`          评分圆环
- :class:`ScoreBar`           分项得分条
- :class:`ImageDropCanvas`    支持拖拽/打开图片的画布
- :class:`RegionCanvas`       可拖框选区域的画布（FR-08 核心交互）
- :class:`RegionListCard`     区域列表中的一项
"""

from __future__ import annotations

# 标准库导入
import os
from typing import Any, Callable

# 第三方库导入
from PIL import Image
from PySide6.QtCore import QPoint, QRect, QRectF, Qt, QThread, Signal
from PySide6.QtGui import (
    QColor, QFont, QFontMetrics, QImage, QKeyEvent, QMouseEvent, QPainter,
    QPainterPath, QPen, QPixmap
)
from PySide6.QtWidgets import (
    QApplication, QFileDialog, QFrame, QHBoxLayout, QLabel,
    QSizePolicy, QVBoxLayout, QWidget
)
from qfluentwidgets import (
    BodyLabel, CaptionLabel, FluentIcon, InfoBar, InfoBarPosition, LineEdit,
    PasswordLineEdit, PrimaryPushButton, PushButton, StrongBodyLabel,
    TransparentToolButton, isDarkTheme, qconfig
)

# 项目模块导入
from adapter import AIClient, AISettings, load_settings, save_settings
from adapter.settings_store import PROVIDER_PRESETS
from core.color import rgb_to_hex, rgb_to_hsb
from core.logger import get_logger, log_user_action
from core.region_analyzer import RegionRect, ViewTransform
from utils.theme_colors import get_accent_color, get_border_color, get_canvas_empty_bg_color

logger = get_logger("ai_widgets")

# 统一的圆角与间距，与主程序视觉规范保持一致
RADIUS = 6
GAP = 8


def copy_to_clipboard(text: str) -> None:
    """把文本写入系统剪贴板

    Args:
        text: 待复制文本
    """
    clipboard = QApplication.clipboard()
    if clipboard is not None:
        clipboard.setText(text)


def pil_to_qimage(image: Image.Image) -> QImage:
    """PIL 图片 → QImage（RGB888）

    Args:
        image: PIL 图片

    Returns:
        QImage: Qt 图片对象
    """
    if image.mode != 'RGB':
        image = image.convert('RGB')
    data = image.tobytes('raw', 'RGB')
    qimage = QImage(data, image.width, image.height, image.width * 3, QImage.Format.Format_RGB888)
    # QImage 不持有 data 的所有权，必须 copy 一份，否则会被 Python 回收
    return qimage.copy()


# ==================== 工作线程 ====================
class AIWorker(QThread):
    """通用后台任务线程

    把任意可调用对象放到子线程执行，结果与异常通过信号回到主线程。
    """

    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self, task: Callable[[], Any], parent=None) -> None:
        """初始化

        Args:
            task: 无参可调用对象
            parent: 父对象
        """
        super().__init__(parent)
        self._task = task

    def run(self) -> None:
        """线程入口"""
        try:
            result = self._task()
        except Exception as error:
            logger.error(f"后台任务失败: {error}", exc_info=True)
            self.failed.emit(str(error) or error.__class__.__name__)
            return
        self.finished_ok.emit(result)


# ==================== 设置对话框 ====================
def create_settings_dialog(parent) -> QWidget:
    """构造 AI 设置对话框（工厂函数）

    对话框内容：服务商预设、接口地址、密钥、模型名、超时时间，
    以及"测试连接"与"保存"按钮。

    Args:
        parent: 父窗口

    Returns:
        QWidget: 已配置好的对话框实例（调用 ``exec()`` 显示）
    """
    from dialogs.base_frameless_dialog import BaseFramelessDialog
    from qfluentwidgets import ComboBox, SpinBox

    class _Dialog(BaseFramelessDialog):
        """AI 接口设置对话框"""

        def __init__(self, parent=None):
            super().__init__(parent)
            self.setWindowTitle('AI 接口设置')
            self.setFixedSize(540, 470)
            self._test_worker: AIWorker | None = None
            self._setup_title_bar()
            self._update_styles()
            self._setup_ui()
            self._load_current()

        def _setup_ui(self):
            """构建界面"""
            layout = QVBoxLayout(self)
            layout.setContentsMargins(24, 48, 24, 20)
            layout.setSpacing(8)

            tip = CaptionLabel('支持任意 OpenAI 兼容接口（DeepSeek、通义千问、智谱、Kimi、Ollama 等）。'
                               '不填则全部功能使用本地规则引擎，可离线演示。')
            tip.setWordWrap(True)
            layout.addWidget(tip)

            layout.addWidget(StrongBodyLabel('服务商预设'))
            self.provider_combo = ComboBox(self)
            self.provider_combo.addItem('自定义')
            for preset in PROVIDER_PRESETS:
                self.provider_combo.addItem(preset['name'])
            self.provider_combo.currentIndexChanged.connect(self._on_provider_changed)
            layout.addWidget(self.provider_combo)

            layout.addWidget(StrongBodyLabel('接口地址 Base URL'))
            self.base_url_edit = LineEdit(self)
            self.base_url_edit.setPlaceholderText('https://api.deepseek.com/v1')
            layout.addWidget(self.base_url_edit)

            layout.addWidget(StrongBodyLabel('API Key'))
            self.api_key_edit = PasswordLineEdit(self)
            self.api_key_edit.setPlaceholderText('sk-...')
            layout.addWidget(self.api_key_edit)

            row = QHBoxLayout()
            row.setSpacing(10)
            model_box = QVBoxLayout()
            model_box.addWidget(StrongBodyLabel('模型名称'))
            self.model_edit = LineEdit(self)
            self.model_edit.setPlaceholderText('deepseek-chat')
            model_box.addWidget(self.model_edit)
            row.addLayout(model_box, 2)

            timeout_box = QVBoxLayout()
            timeout_box.addWidget(StrongBodyLabel('超时(秒)'))
            self.timeout_spin = SpinBox(self)
            self.timeout_spin.setRange(5, 120)
            self.timeout_spin.setValue(20)
            timeout_box.addWidget(self.timeout_spin)
            row.addLayout(timeout_box, 1)
            layout.addLayout(row)

            self.status_label = CaptionLabel('')
            self.status_label.setWordWrap(True)
            layout.addWidget(self.status_label)
            layout.addStretch(1)

            buttons = QHBoxLayout()
            buttons.addStretch(1)
            self.test_button = PushButton('测试连接', self)
            self.test_button.clicked.connect(self._on_test)
            self.save_button = PrimaryPushButton('保存', self)
            self.save_button.clicked.connect(self._on_save)
            cancel_button = PushButton('取消', self)
            cancel_button.clicked.connect(self.close)
            buttons.addWidget(self.test_button)
            buttons.addWidget(cancel_button)
            buttons.addWidget(self.save_button)
            layout.addLayout(buttons)

        def _load_current(self):
            """载入现有配置"""
            settings = load_settings()
            self.base_url_edit.setText(settings.base_url)
            self.api_key_edit.setText(settings.api_key)
            self.model_edit.setText(settings.model)
            self.timeout_spin.setValue(settings.timeout)

            for index, preset in enumerate(PROVIDER_PRESETS, start=1):
                if preset['base_url'].rstrip('/') == settings.base_url.rstrip('/'):
                    self.provider_combo.setCurrentIndex(index)
                    break

        def _on_provider_changed(self, index: int):
            """选择预设服务商时自动填地址与模型"""
            if index <= 0:
                return
            preset = PROVIDER_PRESETS[index - 1]
            self.base_url_edit.setText(preset['base_url'])
            self.model_edit.setText(preset['model'])

        def _collect(self) -> AISettings:
            """从控件收集配置

            Returns:
                AISettings: 配置对象
            """
            return AISettings(
                base_url=self.base_url_edit.text().strip(),
                api_key=self.api_key_edit.text().strip(),
                model=self.model_edit.text().strip(),
                timeout=int(self.timeout_spin.value()),
                temperature=0.7
            )

        def _on_save(self):
            """保存配置"""
            settings = self._collect()
            if not settings.is_ready():
                self.status_label.setText('地址、密钥、模型三项都需要填写才能启用在线模式。')
                return
            if save_settings(settings):
                log_user_action('ai_settings_save', {'base_url': settings.base_url, 'model': settings.model})
                InfoBar.success(
                    title='已保存',
                    content='AI 接口配置已写入本地配置文件。',
                    orient=Qt.Orientation.Horizontal,
                    isClosable=True,
                    position=InfoBarPosition.TOP,
                    duration=2500,
                    parent=self
                )
                self.close()
            else:
                self.status_label.setText('保存失败，请检查配置目录是否可写。')

        def _on_test(self):
            """测试连接（在工作线程执行）"""
            settings = self._collect()
            if not settings.is_ready():
                self.status_label.setText('请先填写地址、密钥与模型名称。')
                return

            self.test_button.setEnabled(False)
            self.status_label.setText('正在连接…')

            client = AIClient(settings)

            def task():
                return client.test_connection()

            self._test_worker = AIWorker(task, self)
            self._test_worker.finished_ok.connect(self._on_test_finished)
            self._test_worker.failed.connect(lambda msg: self._on_test_finished((False, msg)))
            self._test_worker.start()

        def _on_test_finished(self, result):
            """测试完成回调

            Args:
                result: (是否成功, 提示文本)
            """
            ok, message = result if isinstance(result, tuple) else (False, str(result))
            self.test_button.setEnabled(True)
            self.status_label.setText(message)

    return _Dialog(parent)


def wait_for_pending_workers(parent: QWidget, timeout_ms: int = 3000) -> None:
    """等待指定控件下的后台任务结束（退出程序前调用）

    Args:
        parent: 父控件（通常是主窗口）
        timeout_ms: 最长等待时间
    """
    for worker in parent.findChildren(AIWorker):
        if worker.isRunning():
            worker.wait(timeout_ms)


# ==================== 色卡 ====================
class ColorSwatch(QWidget):
    """单个颜色卡片

    上方色块，下方 HEX 与复制按钮；点击色块也可复制。
    """

    clicked = Signal(str)

    def __init__(self, rgb: tuple[int, int, int], index: int = 0, parent=None) -> None:
        """初始化

        Args:
            rgb: 颜色
            index: 序号（显示在左上角）
            parent: 父对象
        """
        super().__init__(parent)
        self._rgb = rgb
        self._index = index
        self._style_sheet_for_theme()
        qconfig.themeChangedFinished.connect(self._on_theme_changed)

    def _on_theme_changed(self):
        """主题变化时重绘"""
        self._style_sheet_for_theme()
        self.update()

    def _style_sheet_for_theme(self):
        """应用随主题变化的样式"""
        border = get_border_color()
        text = '#E6E6E6' if isDarkTheme() else '#1F1F1F'
        self._text_color = text
        self.setStyleSheet(f"""
            QWidget#swatchBody {{
                border: 1px solid {border};
                border-radius: {RADIUS}px;
                background: transparent;
            }}
        """)

    def set_color(self, rgb: tuple[int, int, int], index: int = 0) -> None:
        """更新颜色

        Args:
            rgb: 新颜色
            index: 序号
        """
        self._rgb = rgb
        self._index = index
        self.update()

    def paintEvent(self, event):
        """绘制色块、序号与 HEX"""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        rect = self.rect().adjusted(1, 1, -1, -1)
        path = QPainterPath()
        path.addRoundedRect(QRectF(rect), RADIUS, RADIUS)

        color = QColor(*self._rgb)
        painter.fillPath(path, color)

        # 边框（浅色色块需要描边才看得清）
        border = QColor(get_border_color())
        painter.setPen(QPen(border, 1))
        painter.drawPath(path)

        # 序号徽标
        if self._index:
            badge_size = 20
            badge_rect = QRectF(6, 6, badge_size, badge_size)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(0, 0, 0, 120))
            painter.drawEllipse(badge_rect)
            painter.setPen(QColor(255, 255, 255))
            font = QFont(self.font())
            font.setPointSize(9)
            font.setBold(True)
            painter.setFont(font)
            painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, str(self._index))

        # 高度太小时只显示色块，避免文字挤压
        if rect.height() < 56:
            return

        # HEX 文本：按背景明暗自动取黑/白
        h, s, v = rgb_to_hsb(*self._rgb)
        text_color = QColor(20, 20, 20) if v > 62 else QColor(245, 245, 245)
        font = QFont(self.font())
        font.setPointSize(9)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(text_color)
        hex_text = rgb_to_hex(*self._rgb)
        painter.drawText(
            QRectF(0, rect.bottom() - 24, rect.width(), 20),
            Qt.AlignmentFlag.AlignCenter,
            hex_text
        )

    def mouseReleaseEvent(self, event: QMouseEvent):
        """点击复制 HEX"""
        if event.button() == Qt.MouseButton.LeftButton:
            hex_text = rgb_to_hex(*self._rgb)
            copy_to_clipboard(hex_text)
            self.clicked.emit(hex_text)
        super().mouseReleaseEvent(event)


class PaletteStrip(QWidget):
    """一排等宽色卡

    通过 :meth:`set_colors` 整体刷新；数量变化时自动重建子控件。
    """

    color_clicked = Signal(str)

    def __init__(self, parent=None, min_height: int = 96) -> None:
        """初始化

        Args:
            parent: 父对象
            min_height: 最小高度
        """
        super().__init__(parent)
        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(GAP)
        self._swatches: list[ColorSwatch] = []
        self._colors: list[tuple[int, int, int]] = []
        self._min_height = min_height
        self.setMinimumHeight(min_height)

    def set_colors(self, colors: list[tuple[int, int, int]]) -> None:
        """设置颜色列表

        Args:
            colors: RGB 列表
        """
        self._colors = list(colors)

        # 数量一致时原地更新，避免布局抖动
        if len(colors) == len(self._swatches):
            for index, (swatch, rgb) in enumerate(zip(self._swatches, colors), start=1):
                swatch.set_color(rgb, index)
            return

        for swatch in self._swatches:
            self._layout.removeWidget(swatch)
            swatch.deleteLater()
        self._swatches.clear()

        for index, rgb in enumerate(colors, start=1):
            swatch = ColorSwatch(rgb, index, self)
            swatch.setMinimumHeight(self._min_height)
            swatch.clicked.connect(self.color_clicked)
            self._layout.addWidget(swatch, 1)
            self._swatches.append(swatch)

    def clear(self) -> None:
        """清空所有色卡"""
        self.set_colors([])

    def hex_list(self) -> list[str]:
        """当前所有颜色的 HEX 列表

        Returns:
            list[str]: HEX 列表
        """
        return [rgb_to_hex(*rgb) for rgb in self._colors]


# ==================== 评分组件 ====================
class ScoreRing(QWidget):
    """评分圆环（0~100）"""

    def __init__(self, parent=None) -> None:
        """初始化"""
        super().__init__(parent)
        self._total = 0.0
        self._level = ''
        self.setMinimumSize(160, 160)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

    def set_score(self, total: float, level: str) -> None:
        """设置分数

        Args:
            total: 总分
            level: 评级文字
        """
        self._total = float(total)
        self._level = level
        self.update()

    def paintEvent(self, event):
        """绘制圆环"""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        side = min(self.width(), self.height())
        ring_rect = QRectF((self.width() - side) / 2 + 10, (self.height() - side) / 2 + 10, side - 20, side - 20)

        # 底环
        base_color = QColor(get_border_color())
        pen = QPen(base_color, 10)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.drawArc(ring_rect, 0, 360 * 16)

        # 进度环：分数越高越偏绿色
        ratio = max(0.0, min(1.0, self._total / 100.0))
        if self._total >= 88:
            color = QColor('#4CAF50')
        elif self._total >= 78:
            color = QColor('#4C8DFF')
        elif self._total >= 66:
            color = QColor('#FFB020')
        else:
            color = QColor('#E5484D')
        pen = QPen(color, 10)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        # Qt 角度以 1/16 度为单位，逆时针；这里从 90° 开始顺时针画
        painter.drawArc(ring_rect, 90 * 16, -int(ratio * 360 * 16))

        # 中央分数
        font = QFont(self.font())
        font.setPointSize(28)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QColor('#4C8DFF') if isDarkTheme() else QColor('#1F1F1F'))
        painter.drawText(
            QRectF(ring_rect.x(), ring_rect.y() + ring_rect.height() * 0.24, ring_rect.width(), ring_rect.height() * 0.36),
            Qt.AlignmentFlag.AlignCenter,
            f"{self._total:.1f}"
        )

        font.setPointSize(11)
        font.setBold(False)
        painter.setFont(font)
        painter.setPen(QColor('#8A8A8A'))
        painter.drawText(
            QRectF(ring_rect.x(), ring_rect.y() + ring_rect.height() * 0.60, ring_rect.width(), 24),
            Qt.AlignmentFlag.AlignCenter,
            self._level or '未评价'
        )


class ScoreBar(QWidget):
    """分项得分条：名称 + 进度条 + 数值"""

    def __init__(self, name: str, parent=None) -> None:
        """初始化

        Args:
            name: 分项名称
            parent: 父对象
        """
        super().__init__(parent)
        self._value = 0.0
        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(8)

        self._name_label = BodyLabel(name, self)
        self._name_label.setFixedWidth(76)

        self._bar = _MiniBar(self)

        self._value_label = CaptionLabel('--', self)
        self._value_label.setFixedWidth(46)
        self._value_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self._layout.addWidget(self._name_label)
        self._layout.addWidget(self._bar, 1)
        self._layout.addWidget(self._value_label)

    def set_value(self, value: float) -> None:
        """更新分数

        Args:
            value: 0~100
        """
        self._value = max(0.0, min(100.0, float(value)))
        self._bar.set_value(self._value)
        self._value_label.setText(f"{self._value:.0f}")


class _MiniBar(QWidget):
    """细长进度条（自绘，避免额外样式表）"""

    def __init__(self, parent=None) -> None:
        """初始化"""
        super().__init__(parent)
        self._value = 0.0
        self.setFixedHeight(8)

    def set_value(self, value: float) -> None:
        """设置进度"""
        self._value = max(0.0, min(100.0, float(value)))
        self.update()

    def paintEvent(self, event):
        """绘制"""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        radius = self.height() / 2

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(get_border_color()))
        painter.drawRoundedRect(QRectF(self.rect()), radius, radius)

        if self._value <= 0:
            return

        filled = QRectF(0, 0, self.width() * self._value / 100.0, self.height())
        painter.setBrush(QColor(get_accent_color()))
        painter.drawRoundedRect(filled, radius, radius)


# ==================== 图片画布 ====================
class ImageDropCanvas(QWidget):
    """支持拖拽与打开图片的画布

    只负责显示（按"适应窗口"缩放），不处理选区逻辑，供三个界面复用。
    """

    image_loaded = Signal(str)

    def __init__(self, parent=None, empty_text: str = '拖入图片，或点击下方按钮打开') -> None:
        """初始化

        Args:
            parent: 父对象
            empty_text: 空状态提示文字
        """
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setMinimumSize(240, 200)
        self._empty_text = empty_text
        self._pil_image: Image.Image | None = None
        self._pixmap: QPixmap | None = None
        self._image_path = ''
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    # ==================== 对外接口 ====================
    @property
    def pil_image(self) -> Image.Image | None:
        """当前图片（PIL）"""
        return self._pil_image

    @property
    def image_path(self) -> str:
        """当前图片路径"""
        return self._image_path

    def has_image(self) -> bool:
        """是否已载入图片"""
        return self._pil_image is not None

    def clear_image(self) -> None:
        """清空图片"""
        self._pil_image = None
        self._pixmap = None
        self._image_path = ''
        self.update()

    def load_from_path(self, path: str) -> bool:
        """从文件载入图片

        Args:
            path: 图片路径

        Returns:
            bool: 是否成功
        """
        try:
            image = Image.open(path)
            image.load()
        except Exception as error:
            logger.error(f"载入图片失败: path={path}, error={error}")
            InfoBar.error(
                title='无法打开图片',
                content=str(error),
                orient=Qt.Orientation.Horizontal,
                isClosable=True,
                position=InfoBarPosition.TOP,
                duration=3000,
                parent=self
            )
            return False

        self.set_image(image, path)
        return True

    def set_image(self, image: Image.Image, path: str = '') -> None:
        """直接设置 PIL 图片

        Args:
            image: PIL 图片
            path: 图片来源路径（可为空）
        """
        self._pil_image = image.convert('RGB')
        self._pixmap = QPixmap.fromImage(pil_to_qimage(self._pil_image))
        self._image_path = path
        self.update()
        self.image_loaded.emit(path)

    def open_dialog(self) -> None:
        """弹出文件选择框"""
        from utils import get_default_image_directory, get_last_directory, set_last_directory

        start_dir = get_last_directory('ai_image', get_default_image_directory())
        path, _ = QFileDialog.getOpenFileName(
            self, '选择图片', start_dir,
            '图片文件 (*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff)'
        )
        if not path:
            return
        set_last_directory('ai_image', os.path.dirname(path))
        self.load_from_path(path)

    def view_transform(self) -> ViewTransform:
        """当前显示区域的坐标换算器

        Returns:
            ViewTransform: 换算器
        """
        if self._pil_image is None:
            return ViewTransform()
        return ViewTransform.fit(self._pil_image.size, (self.width(), self.height()))

    # ==================== 绘制 ====================
    def paintEvent(self, event):
        """绘制背景、图片与空状态"""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        # 背景
        painter.fillRect(self.rect(), QColor(get_canvas_empty_bg_color()))

        if self._pixmap is None or self._pixmap.isNull():
            painter.setPen(QColor('#8A8A8A'))
            font = QFont(self.font())
            font.setPointSize(11)
            painter.setFont(font)
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._empty_text)
            return

        transform = self.view_transform()
        target = QRectF(
            transform.offset_x, transform.offset_y,
            self._pil_image.width * transform.scale,
            self._pil_image.height * transform.scale
        )
        painter.drawPixmap(target, self._pixmap, QRectF(self._pixmap.rect()))
        self.paint_overlay(painter, transform)

    def paint_overlay(self, painter: QPainter, transform: ViewTransform) -> None:
        """绘制附加图层（子类覆盖）

        Args:
            painter: 画笔
            transform: 坐标换算器
        """

    # ==================== 拖拽 ====================
    def dragEnterEvent(self, event):
        """接受图片文件拖入"""
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        """处理拖入的图片文件"""
        for url in event.mimeData().urls():
            path = url.toLocalFile()
            if path and os.path.isfile(path):
                self.load_from_path(path)
                event.acceptProposedAction()
                return


class RegionCanvas(ImageDropCanvas):
    """区域框选画布（FR-08）

    交互约定：

    - 在图片上按住左键拖动 → 新建一个矩形选区；
    - 单击已有选区 → 选中该选区；
    - 右键 → 删除所在选区 / 清空全部；
    - 选中后按 Delete → 删除该选区。

    选区以**图片原始像素坐标**存储，缩放窗口不会改变分析结果。
    """

    region_added = Signal(object)       # RegionRect
    region_selected = Signal(int)       # 选区索引（-1 表示取消选中）
    region_removed = Signal(int)        # 选区索引
    regions_cleared = Signal()

    def __init__(self, parent=None) -> None:
        """初始化"""
        super().__init__(parent, empty_text='拖入图片，然后按住鼠标左键框选要分析的区域')
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._regions: list[RegionRect] = []
        self._selected = -1
        self._dragging = False
        self._drag_start = QPoint()
        self._drag_current = QPoint()

    # ==================== 选区管理 ====================
    @property
    def regions(self) -> list[RegionRect]:
        """当前所有选区（图片坐标）"""
        return list(self._regions)

    @property
    def selected_index(self) -> int:
        """当前选中索引"""
        return self._selected

    def clear_regions(self) -> None:
        """清空全部选区"""
        if not self._regions:
            return
        self._regions.clear()
        self._selected = -1
        self.update()
        self.regions_cleared.emit()

    def remove_region(self, index: int) -> None:
        """删除指定选区

        Args:
            index: 选区索引
        """
        if not (0 <= index < len(self._regions)):
            return
        self._regions.pop(index)
        self._selected = min(index, len(self._regions) - 1)
        self.update()
        self.region_removed.emit(index)

    def select_region(self, index: int) -> None:
        """选中指定选区

        Args:
            index: 选区索引
        """
        self._selected = index if 0 <= index < len(self._regions) else -1
        self.update()
        self.region_selected.emit(self._selected)

    def set_image(self, image: Image.Image, path: str = '') -> None:
        """载入新图片时清空旧选区

        Args:
            image: PIL 图片
            path: 图片来源路径
        """
        self._regions.clear()
        self._selected = -1
        super().set_image(image, path)
        self.regions_cleared.emit()

    # ==================== 鼠标交互 ====================
    def _hit_test(self, pos: QPoint) -> int:
        """判断画布坐标落在哪个选区内（后画的优先）

        Args:
            pos: 画布坐标

        Returns:
            int: 选区索引，未命中返回 -1
        """
        transform = self.view_transform()
        for index in range(len(self._regions) - 1, -1, -1):
            x, y, w, h = transform.to_view_rect(self._regions[index])
            if QRectF(x, y, w, h).contains(pos):
                return index
        return -1

    def mousePressEvent(self, event: QMouseEvent):
        """按下：选中或开始拖框"""
        if not self.has_image():
            return

        if event.button() == Qt.MouseButton.RightButton:
            index = self._hit_test(event.position().toPoint())
            self._show_context_menu(event, index)
            return

        if event.button() != Qt.MouseButton.LeftButton:
            return

        clicked = self._hit_test(event.position().toPoint())
        if clicked >= 0:
            self.select_region(clicked)
            return

        self._dragging = True
        self._drag_start = event.position().toPoint()
        self._drag_current = self._drag_start
        self.update()

    def mouseMoveEvent(self, event: QMouseEvent):
        """移动：更新临时选框"""
        if not self._dragging:
            return
        self._drag_current = event.position().toPoint()
        self.update()

    def mouseReleaseEvent(self, event: QMouseEvent):
        """松开：生成选区"""
        if not self._dragging or event.button() != Qt.MouseButton.LeftButton:
            return

        self._dragging = False
        start = self._drag_start
        end = event.position().toPoint()
        width = abs(end.x() - start.x())
        height = abs(end.y() - start.y())

        # 拖动距离太小视为单击，不创建选区
        if width < 12 or height < 12:
            self.update()
            return

        view_rect = QRect(
            min(start.x(), end.x()), min(start.y(), end.y()),
            width, height
        )
        image_rect = self.view_transform().to_image_rect(
            (view_rect.x(), view_rect.y(), view_rect.width(), view_rect.height())
        )

        if not image_rect.is_valid(self._pil_image.size):
            InfoBar.warning(
                title='区域太小',
                content='请框选稍大一些的区域，过小的区域取色没有参考价值。',
                orient=Qt.Orientation.Horizontal,
                isClosable=True,
                position=InfoBarPosition.TOP,
                duration=2200,
                parent=self
            )
            self.update()
            return

        self._regions.append(image_rect)
        self._selected = len(self._regions) - 1
        self.update()
        self.region_added.emit(image_rect)
        self.region_selected.emit(self._selected)

    def keyPressEvent(self, event: QKeyEvent):
        """Delete 删除选中选区"""
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace) and self._selected >= 0:
            self.remove_region(self._selected)
            return
        super().keyPressEvent(event)

    def _show_context_menu(self, event: QMouseEvent, index: int):
        """右键菜单

        Args:
            event: 鼠标事件
            index: 命中的选区索引
        """
        from PySide6.QtWidgets import QMenu

        menu = QMenu(self)
        if index >= 0:
            menu.addAction(f'删除区域 {index + 1}', lambda: self.remove_region(index))
        menu.addAction('清空全部区域', self.clear_regions)
        menu.addSeparator()
        menu.addAction('打开图片…', self.open_dialog)
        menu.exec(event.globalPosition().toPoint())

    # ==================== 绘制覆盖层 ====================
    def paint_overlay(self, painter: QPainter, transform: ViewTransform) -> None:
        """绘制所有选区、序号与正在拖动的选框

        Args:
            painter: 画笔
            transform: 坐标换算器
        """
        accent = QColor(get_accent_color())
        font = QFont(self.font())
        font.setPointSize(9)
        font.setBold(True)

        for index, rect in enumerate(self._regions):
            x, y, w, h = transform.to_view_rect(rect)
            view_rect = QRectF(x, y, w, h)
            selected = index == self._selected

            fill = QColor(accent)
            fill.setAlpha(52 if selected else 26)
            painter.fillRect(view_rect, fill)

            # 先画白色外描边再画强调色，保证在任意底图上都看得清
            style = Qt.PenStyle.SolidLine if selected else Qt.PenStyle.DashLine
            painter.setBrush(Qt.BrushStyle.NoBrush)

            halo = QPen(QColor(255, 255, 255, 235))
            halo.setWidth(3 if selected else 3)
            halo.setStyle(style)
            painter.setPen(halo)
            painter.drawRect(view_rect)

            line = QPen(accent)
            line.setWidth(2 if selected else 1)
            line.setStyle(style)
            painter.setPen(line)
            painter.drawRect(view_rect)

            self._draw_badge(painter, view_rect.topLeft(), str(index + 1), font, accent)

        if self._dragging:
            drag_rect = QRectF(
                QPoint(min(self._drag_start.x(), self._drag_current.x()),
                       min(self._drag_start.y(), self._drag_current.y())),
                QPoint(max(self._drag_start.x(), self._drag_current.x()),
                       max(self._drag_start.y(), self._drag_current.y()))
            ).normalized()
            painter.setPen(QPen(QColor(255, 255, 255, 235), 3, Qt.PenStyle.DashLine))
            painter.setBrush(QColor(accent.red(), accent.green(), accent.blue(), 30))
            painter.drawRect(drag_rect)
            painter.setPen(QPen(accent, 1, Qt.PenStyle.DashLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(drag_rect)

    @staticmethod
    def _draw_badge(painter: QPainter, top_left, text: str, font: QFont, color: QColor) -> None:
        """在选区左上角画序号徽标

        Args:
            painter: 画笔
            top_left: 选区左上角
            text: 文本
            font: 字体
            color: 底色
        """
        painter.setFont(font)
        metrics = QFontMetrics(font)
        size = max(18, metrics.height() + 2)
        badge = QRectF(top_left.x(), top_left.y() - size - 2, size, size)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        painter.drawRoundedRect(badge, 4, 4)

        painter.setPen(QColor(255, 255, 255))
        painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, text)


# ==================== 区域列表项 ====================
class RegionListCard(QFrame):
    """区域列表中的一项：缩略图 + 编号 + 主色 + 面积"""

    clicked = Signal(int)
    delete_requested = Signal(int)

    def __init__(self, index: int, result, parent=None) -> None:
        """初始化

        Args:
            index: 区域索引（从 0 开始）
            result: :class:`core.region_analyzer.RegionResult`
            parent: 父对象
        """
        super().__init__(parent)
        self._index = index
        self._result = result
        self._selected = False
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(78)
        self._build_ui()
        self._apply_style()

    def _build_ui(self):
        """构建子控件"""
        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(10)

        self._thumb_label = QLabel(self)
        self._thumb_label.setFixedSize(56, 56)
        self._thumb_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        if self._result.thumbnail is not None:
            pixmap = QPixmap.fromImage(pil_to_qimage(self._result.thumbnail))
            self._thumb_label.setPixmap(
                pixmap.scaled(56, 56, Qt.AspectRatioMode.KeepAspectRatio,
                              Qt.TransformationMode.SmoothTransformation)
            )

        text_box = QVBoxLayout()
        text_box.setSpacing(2)
        title = BodyLabel(f"区域 {self._index + 1}", self)
        title.setStyleSheet('font-weight: 600;')
        subtitle = CaptionLabel(
            f"{len(self._result.palette)} 色 · 占图 {self._result.area_ratio * 100:.1f}%", self
        )
        hex_label = CaptionLabel(' '.join(self._result.palette_hex()[:3]), self)
        text_box.addWidget(title)
        text_box.addWidget(subtitle)
        text_box.addWidget(hex_label)

        self._delete_button = TransparentToolButton(FluentIcon.DELETE, self)
        self._delete_button.setToolTip('删除该区域')
        self._delete_button.clicked.connect(lambda: self.delete_requested.emit(self._index))

        layout.addWidget(self._thumb_label)
        layout.addLayout(text_box, 1)
        layout.addWidget(self._delete_button)

    def set_selected(self, selected: bool) -> None:
        """设置选中态

        Args:
            selected: 是否选中
        """
        self._selected = selected
        self._apply_style()

    def _apply_style(self):
        """应用随主题与选中态变化的样式"""
        accent = get_accent_color()
        border = get_border_color()
        if self._selected:
            self.setStyleSheet(
                f"RegionListCard {{ border: 1px solid {accent}; border-radius: {RADIUS}px; }}"
            )
        else:
            self.setStyleSheet(
                f"RegionListCard {{ border: 1px solid {border}; border-radius: {RADIUS}px; }}"
            )

    def mouseReleaseEvent(self, event: QMouseEvent):
        """点击选中"""
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self._index)
        super().mouseReleaseEvent(event)
