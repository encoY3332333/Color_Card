"""AI 图片色彩质量评价界面（FR-09）

界面组成部分：

- 左侧：图片画布（可拖入/打开，也接受区域分析界面"送过来"的分析结果）；
- 右侧：综合评分圆环 + 五个分项得分条 + 点评文本框 + 复制报告按钮。

评分全部由 :class:`core.quality_evaluator.QualityEvaluator` 在本地算出，
配置了 AI 接口时可以额外请求一段自然语言点评；未配置时使用规则文案，
并明确标注为"规则点评"，不冒充模型输出。
"""

from __future__ import annotations

# 标准库导入
import os

# 第三方库导入
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QHBoxLayout, QSplitter, QVBoxLayout, QWidget
)
from qfluentwidgets import (
    CaptionLabel, FluentIcon, InfoBar, InfoBarPosition, PrimaryPushButton,
    PushButton, SmoothScrollArea, StrongBodyLabel, TextBrowser, isDarkTheme, qconfig
)

# 项目模块导入
from adapter import AIClient
from core.logger import get_logger, log_user_action
from core.quality_evaluator import QualityEvaluator, QualityScore
from utils.theme_colors import (
    get_border_color, get_dialog_bg_color, get_secondary_text_color, get_text_color
)
from .ai_widgets import (
    AIWorker, ImageDropCanvas, PaletteStrip, ScoreBar, ScoreRing,
    copy_to_clipboard, create_settings_dialog
)

logger = get_logger("ai_quality")


class AIQualityInterface(QWidget):
    """色彩质量评价界面"""

    def __init__(self, parent=None) -> None:
        """初始化"""
        super().__init__(parent)
        self._evaluator = QualityEvaluator()
        self._score: QualityScore | None = None
        self._image_name = ''
        self._worker: AIWorker | None = None
        self._comment_worker: AIWorker | None = None
        self._settings_dialog = None
        # 从其他界面接收"图片 + 主色"时，抑制 canvas 载图触发的自动整图评价
        self._suppress_auto_evaluate = False

        self._build_ui()

    # ==================== 界面 ====================
    def _build_ui(self):
        """构建界面"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 16, 24, 16)
        layout.setSpacing(10)

        header = QHBoxLayout()
        title = StrongBodyLabel('AI 图片色彩质量评价', self)
        title.setStyleSheet('font-size: 18px;')
        tip = CaptionLabel('从和谐度、对比度、丰富度、平衡度、饱和度五个维度打分并给出改进建议', self)
        header.addWidget(title)
        header.addWidget(tip)
        header.addStretch(1)
        self.settings_button = PushButton(FluentIcon.SETTING, 'AI 设置', self)
        self.settings_button.clicked.connect(self._open_settings)
        header.addWidget(self.settings_button)
        layout.addLayout(header)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.setHandleWidth(10)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(self._build_canvas_panel())
        splitter.addWidget(self._build_score_panel())
        splitter.setSizes([620, 420])
        layout.addWidget(splitter, 1)

    def _build_canvas_panel(self) -> QWidget:
        """左侧图片区

        Returns:
            QWidget: 面板
        """
        container = QWidget(self)
        box = QVBoxLayout(container)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(8)

        toolbar = QHBoxLayout()
        toolbar.setSpacing(8)
        self.open_button = PushButton(FluentIcon.FOLDER, '打开图片', container)
        self.open_button.clicked.connect(self._on_open_image)
        self.evaluate_button = PrimaryPushButton(FluentIcon.SPEED_HIGH, '开始评价', container)
        self.evaluate_button.clicked.connect(self._evaluate_current)
        self.info_label = CaptionLabel('拖入图片或点击"打开图片"开始', container)
        toolbar.addWidget(self.open_button)
        toolbar.addWidget(self.evaluate_button)
        toolbar.addWidget(self.info_label)
        toolbar.addStretch(1)
        box.addLayout(toolbar)

        self.canvas = ImageDropCanvas(container, empty_text='拖入图片，或点击"打开图片"\n评价会基于整图主色计算')
        self.canvas.image_loaded.connect(self._on_image_loaded)
        box.addWidget(self.canvas, 1)

        return container

    def _build_score_panel(self) -> QWidget:
        """右侧评分与点评

        Returns:
            QWidget: 面板
        """
        container = QWidget(self)
        container.setMinimumWidth(380)
        box = QVBoxLayout(container)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(10)

        score_row = QHBoxLayout()
        score_row.addStretch(1)
        self.score_ring = ScoreRing(container)
        score_row.addWidget(self.score_ring)
        score_row.addStretch(1)
        box.addLayout(score_row)

        # 本次评价所依据的主色（让用户清楚分数是按哪几块颜色算出来的）
        palette_header = QHBoxLayout()
        palette_header.addWidget(CaptionLabel('评价用主色', container))
        palette_header.addStretch(1)
        box.addLayout(palette_header)
        self.palette_strip = PaletteStrip(container, min_height=34)
        box.addWidget(self.palette_strip)

        self.bars: dict[str, ScoreBar] = {}
        for name in ('和谐度', '对比度', '色彩丰富度', '色彩平衡', '饱和度控制'):
            bar = ScoreBar(name, container)
            box.addWidget(bar)
            self.bars[name] = bar

        comment_header = QHBoxLayout()
        comment_header.addWidget(StrongBodyLabel('点评', container))
        self.comment_source_label = CaptionLabel('', container)
        comment_header.addWidget(self.comment_source_label)
        comment_header.addStretch(1)
        self.ai_comment_button = PushButton(FluentIcon.ROBOT, '让 AI 点评', container)
        self.ai_comment_button.clicked.connect(self._request_ai_comment)
        self.ai_comment_button.setEnabled(False)
        comment_header.addWidget(self.ai_comment_button)
        self.copy_button = PushButton(FluentIcon.COPY, '复制报告', container)
        self.copy_button.clicked.connect(self._copy_report)
        self.copy_button.setEnabled(False)
        comment_header.addWidget(self.copy_button)
        box.addLayout(comment_header)

        self.comment_browser = TextBrowser(container)
        self.comment_browser.setPlaceholderText('评价完成后，这里会给出总体评价、主要问题与改进建议')
        self._apply_comment_style()
        qconfig.themeChangedFinished.connect(self._apply_comment_style)
        box.addWidget(self.comment_browser, 1)

        return container

    def _apply_comment_style(self):
        """点评框跟随主题配色（深色模式下避免白底刺眼）"""
        background = get_dialog_bg_color().name()
        self.comment_browser.setStyleSheet(f'''
            TextBrowser {{
                border: 1px solid {get_border_color().name()};
                border-radius: 6px;
                background-color: {background};
                color: {get_text_color().name()};
                padding: 8px;
            }}
        ''')

    # ==================== 图片与评价 ====================
    def _on_open_image(self):
        """打开图片"""
        self.canvas.open_dialog()

    def _on_image_loaded(self, path: str):
        """图片载入后自动评价

        Args:
            path: 图片路径
        """
        if self._suppress_auto_evaluate:
            return
        self._image_name = os.path.basename(path) if path else '剪贴板图片'
        self._evaluate_current()

    def _evaluate_current(self):
        """评价当前图片（整图 → 自动取色）"""
        if not self.canvas.has_image():
            InfoBar.warning(
                title='还没有图片',
                content='请先打开或拖入一张图片。',
                orient=Qt.Orientation.Horizontal,
                isClosable=True,
                position=InfoBarPosition.TOP,
                duration=2200,
                parent=self
            )
            return

        image = self.canvas.pil_image
        self.evaluate_button.setEnabled(False)
        self.info_label.setText('正在计算…')

        evaluator = self._evaluator

        def task():
            return evaluator.evaluate(image)

        self._worker = AIWorker(task, self)
        self._worker.finished_ok.connect(self._on_evaluated)
        self._worker.failed.connect(self._on_evaluate_failed)
        self._worker.start()

    def set_analysis(
        self,
        image,
        palette: list[tuple[int, int, int]],
        weights: list[float] | None = None,
        image_name: str = ''
    ) -> None:
        """接收其他界面送来的图片与主色

        Args:
            image: PIL 图片
            palette: 待评价的主色
            weights: 面积占比
            image_name: 图片来源名称
        """
        if image is None:
            return

        self._suppress_auto_evaluate = True
        self.canvas.set_image(image, '')
        self._suppress_auto_evaluate = False
        self._image_name = image_name or '区域分析结果'

        evaluator = self._evaluator
        self.info_label.setText('正在计算…')
        self.evaluate_button.setEnabled(False)

        def task():
            return evaluator.evaluate(image, palette=palette, weights=weights)

        self._worker = AIWorker(task, self)
        self._worker.finished_ok.connect(self._on_evaluated)
        self._worker.failed.connect(self._on_evaluate_failed)
        self._worker.start()

    def _on_evaluated(self, score: QualityScore):
        """评价完成

        Args:
            score: 评价结果
        """
        self.evaluate_button.setEnabled(True)
        self._score = score

        if score.total <= 0:
            self.info_label.setText('评价失败')
            return

        self.score_ring.set_score(score.total, score.level)
        self.palette_strip.set_colors(score.palette)
        for name, value in score.sub_scores():
            bar = self.bars.get(name)
            if bar is not None:
                bar.set_value(value)

        self.comment_browser.setPlainText(self._evaluator.local_comment(score))
        self.comment_source_label.setText('规则点评')
        self.comment_source_label.setStyleSheet(f'color: {get_secondary_text_color()};')
        self.copy_button.setEnabled(True)
        self.ai_comment_button.setEnabled(AIClient().is_ready())
        self.info_label.setText(
            f'{self._image_name}  ·  综合 {score.total} 分（{score.level}）  ·  {score.elapsed_ms:.0f} ms'
        )

        log_user_action('ai_quality_evaluate', {
            'image': self._image_name,
            'total': score.total,
            'level': score.level
        }, 'success')

    def _on_evaluate_failed(self, message: str):
        """评价失败

        Args:
            message: 错误信息
        """
        self.evaluate_button.setEnabled(True)
        self.info_label.setText('评价失败')
        InfoBar.error(
            title='评价失败',
            content=message,
            orient=Qt.Orientation.Horizontal,
            isClosable=True,
            position=InfoBarPosition.TOP,
            duration=4000,
            parent=self
        )

    # ==================== 点评 ====================
    def _request_ai_comment(self):
        """请求模型点评"""
        if self._score is None:
            return

        client = AIClient()
        if not client.is_ready():
            InfoBar.warning(
                title='未配置 AI 接口',
                content='在「AI 设置」中填写接口信息后即可使用模型点评。',
                orient=Qt.Orientation.Horizontal,
                isClosable=True,
                position=InfoBarPosition.TOP,
                duration=3000,
                parent=self
            )
            return

        self.ai_comment_button.setEnabled(False)
        self.comment_source_label.setText('AI 正在点评…')

        evaluator = self._evaluator
        score = self._score

        def task():
            return evaluator.ai_comment(score, client)

        self._comment_worker = AIWorker(task, self)
        self._comment_worker.finished_ok.connect(self._on_comment_ready)
        self._comment_worker.failed.connect(self._on_comment_failed)
        self._comment_worker.start()

    def _on_comment_ready(self, text: str):
        """模型点评返回

        Args:
            text: 点评文本
        """
        self.ai_comment_button.setEnabled(True)
        if not text:
            self.comment_source_label.setText('AI 未返回内容，已保留规则点评')
            return
        self.comment_browser.setPlainText(text)
        self.comment_source_label.setText('AI 点评')

    def _on_comment_failed(self, message: str):
        """模型点评失败

        Args:
            message: 错误信息
        """
        self.ai_comment_button.setEnabled(True)
        self.comment_source_label.setText('AI 点评失败，已保留规则点评')
        logger.warning(f"AI 点评失败: {message}")

    def _copy_report(self):
        """复制完整报告"""
        if self._score is None:
            return
        report = self._evaluator.build_report_text(self._score, self._image_name)
        copy_to_clipboard(report)
        InfoBar.success(
            title='已复制',
            content='完整评价报告已复制到剪贴板，可直接粘贴进测试报告或论文。',
            orient=Qt.Orientation.Horizontal,
            isClosable=True,
            position=InfoBarPosition.TOP,
            duration=2500,
            parent=self
        )

    def _open_settings(self):
        """打开 AI 设置"""
        self._settings_dialog = create_settings_dialog(self.window())
        self._settings_dialog.exec()
        self.ai_comment_button.setEnabled(self._score is not None and AIClient().is_ready())
