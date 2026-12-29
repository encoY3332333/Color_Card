"""提示词生成配色界面（FR-07）

交互流程：输入一段中文/英文描述 → 选择颜色数量 → 生成 → 查看色卡与配色说明
→ 复制 HEX 或保存到配色管理。

生成逻辑在 :class:`core.theme_generator.PromptThemeGenerator` 中：
配置了 AI 接口时走大模型，否则（或请求失败时）自动降级到本地色彩语义词库，
界面上会用标签明确标出本次结果的来源，避免把规则结果说成是模型生成的。
"""

from __future__ import annotations

# 标准库导入
import uuid
from datetime import datetime

# 第三方库导入
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget
)
from qfluentwidgets import (
    CaptionLabel, ComboBox, FluentIcon, InfoBar, InfoBarPosition, PrimaryPushButton,
    ProgressBar, PushButton, StrongBodyLabel, TextEdit, TransparentToolButton,
    isDarkTheme, qconfig
)

# 项目模块导入
from core import get_color_info, get_config_manager
from core.logger import get_logger, log_user_action
from core.theme_generator import PromptThemeGenerator
from dialogs import EditPaletteDialog
from utils import tr
from utils.theme_colors import get_accent_color, get_border_color, get_secondary_text_color
from .ai_widgets import AIWorker, PaletteStrip, copy_to_clipboard, create_settings_dialog

logger = get_logger("ai_prompt")

# 示例提示词：覆盖不同语义方向，方便一键体验
EXAMPLE_PROMPTS = [
    '温暖的落日海滩，适合旅行海报',
    '赛博朋克风格的科技发布会',
    '极简冷静的医疗数据看板',
    '森林里的手冲咖啡店，自然质朴',
]

# 数量选项
COUNT_OPTIONS = [3, 4, 5, 6]


class AIPromptInterface(QWidget):
    """提示词生成配色界面"""

    def __init__(self, parent=None) -> None:
        """初始化"""
        super().__init__(parent)
        self._generator = PromptThemeGenerator()
        self._worker: AIWorker | None = None
        self._result = None
        self._settings_dialog = None

        self._build_ui()
        qconfig.themeChangedFinished.connect(self._apply_theme)
        self._apply_theme()
        self._update_source_badge()

    # ==================== 界面 ====================
    def _build_ui(self):
        """构建界面"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 16, 24, 16)
        layout.setSpacing(12)

        layout.addLayout(self._build_header())
        layout.addWidget(self._build_input_area())
        layout.addLayout(self._build_toolbar())
        layout.addWidget(self._build_result_area(), 1)

    def _build_header(self):
        """标题行：标题 + 来源标识 + 设置按钮

        Returns:
            QHBoxLayout: 布局
        """
        row = QHBoxLayout()
        row.setSpacing(10)

        title = StrongBodyLabel(tr('ai.prompt.title', '提示词生成配色'), self)
        title.setStyleSheet('font-size: 18px;')

        self.source_label = CaptionLabel('离线规则引擎', self)
        self.source_label.setToolTip('未配置 AI 接口时使用本地色彩语义词库生成，结果同样可复现')

        self.settings_button = TransparentToolButton(FluentIcon.SETTING, self)
        self.settings_button.setToolTip('配置 AI 接口')
        self.settings_button.clicked.connect(self._open_settings)

        row.addWidget(title)
        row.addWidget(self.source_label)
        row.addStretch(1)
        row.addWidget(self.settings_button)
        return row

    def _build_input_area(self) -> QWidget:
        """输入区：提示词文本框 + 示例按钮

        Returns:
            QWidget: 输入区
        """
        container = QWidget(self)
        box = QVBoxLayout(container)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(8)

        self.prompt_edit = TextEdit(container)
        self.prompt_edit.setPlaceholderText(
            '用一句话描述你想要的氛围、场景或品牌调性，例如：温暖复古的胶片感，适合咖啡馆秋日促销'
        )
        self.prompt_edit.setFixedHeight(84)
        box.addWidget(self.prompt_edit)

        examples_row = QHBoxLayout()
        examples_row.setSpacing(8)
        hint = CaptionLabel('示例：', container)
        examples_row.addWidget(hint)
        for text in EXAMPLE_PROMPTS:
            button = PushButton(text, container)
            button.setStyleSheet('font-size: 12px;')
            button.clicked.connect(lambda _checked=False, value=text: self.prompt_edit.setPlainText(value))
            examples_row.addWidget(button)
        examples_row.addStretch(1)
        box.addLayout(examples_row)

        return container

    def _build_toolbar(self):
        """工具行：数量选择 + 生成按钮

        Returns:
            QHBoxLayout: 布局
        """
        row = QHBoxLayout()
        row.setSpacing(10)

        row.addWidget(CaptionLabel('颜色数量', self))
        self.count_combo = ComboBox(self)
        for count in COUNT_OPTIONS:
            self.count_combo.addItem(f'{count} 色', userData=count)
        self.count_combo.setCurrentIndex(2)
        self.count_combo.setFixedWidth(96)
        row.addWidget(self.count_combo)

        self.generate_button = PrimaryPushButton(FluentIcon.ROBOT, '生成配色', self)
        self.generate_button.clicked.connect(self._on_generate)
        row.addWidget(self.generate_button)

        self.progress = ProgressBar(self)
        self.progress.setRange(0, 0)  # 不确定进度
        self.progress.setFixedWidth(120)
        self.progress.hide()
        row.addWidget(self.progress)

        self.status_label = CaptionLabel('', self)
        row.addWidget(self.status_label)
        row.addStretch(1)
        return row

    def _build_result_area(self) -> QWidget:
        """结果区：主题名 + 色卡 + 说明 + 操作按钮

        Returns:
            QWidget: 结果区
        """
        container = QWidget(self)
        box = QVBoxLayout(container)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(10)

        head_row = QHBoxLayout()
        head_row.setSpacing(8)
        self.theme_label = QLabel('等待生成', container)
        self.theme_label.setStyleSheet('font-size: 16px; font-weight: 600;')
        self.scheme_label = CaptionLabel('', container)
        head_row.addWidget(self.theme_label)
        head_row.addWidget(self.scheme_label)
        head_row.addStretch(1)

        self.copy_button = PushButton(FluentIcon.COPY, '复制全部 HEX', container)
        self.copy_button.clicked.connect(self._copy_all)
        self.save_button = PushButton(FluentIcon.HEART, '保存到配色管理', container)
        self.save_button.clicked.connect(self._save_to_palette)
        self.copy_button.setEnabled(False)
        self.save_button.setEnabled(False)
        head_row.addWidget(self.copy_button)
        head_row.addWidget(self.save_button)
        box.addLayout(head_row)

        self.palette_strip = PaletteStrip(container, min_height=120)
        box.addWidget(self.palette_strip)

        box.addWidget(StrongBodyLabel('配色说明', container))
        self.description_label = QLabel('生成后会在这里给出配色思路与使用建议。', container)
        self.description_label.setWordWrap(True)
        self.description_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.description_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.description_label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        box.addWidget(self.description_label, 1)

        return container

    # ==================== 主题 ====================
    def _apply_theme(self):
        """应用随主题变化的样式"""
        secondary = get_secondary_text_color()
        border = get_border_color()
        self.source_label.setStyleSheet(f'color: {secondary};')
        self.scheme_label.setStyleSheet(f'color: {secondary};')
        self.description_label.setStyleSheet(
            f'color: {"#E6E6E6" if isDarkTheme() else "#333333"};'
        )
        self.theme_label.setStyleSheet(
            f'font-size: 16px; font-weight: 600; color: {"#E6E6E6" if isDarkTheme() else "#1F1F1F"};'
        )

    def _update_source_badge(self):
        """刷新"在线/离线"标识"""
        online = self._generator.is_online()
        if online:
            self.source_label.setText('AI 在线生成')
            self.source_label.setStyleSheet(f'color: {get_accent_color()};')
        else:
            self.source_label.setText('离线规则引擎（未配置 AI 接口）')
            self.source_label.setStyleSheet(f'color: {get_secondary_text_color()};')

    def _open_settings(self):
        """打开接口设置对话框"""
        self._settings_dialog = create_settings_dialog(self.window())
        self._settings_dialog.exec()
        # 配置可能已变化，重建生成器以读取新的接口参数
        self._generator = PromptThemeGenerator()
        self._update_source_badge()

    # ==================== 生成 ====================
    def _on_generate(self):
        """点击生成"""
        prompt = self.prompt_edit.toPlainText().strip()
        if not prompt:
            InfoBar.warning(
                title='还缺一句描述',
                content='先写下你想要的氛围或场景，例如"温暖的落日海滩"。',
                orient=Qt.Orientation.Horizontal,
                isClosable=True,
                position=InfoBarPosition.TOP,
                duration=2500,
                parent=self
            )
            return

        count = self.count_combo.currentData() or 5
        self._set_busy(True)
        self.status_label.setText('正在生成…')

        def task():
            return self._generator.generate(prompt, count)

        self._worker = AIWorker(task, self)
        self._worker.finished_ok.connect(self._on_generated)
        self._worker.failed.connect(self._on_generate_failed)
        self._worker.start()

    def _set_busy(self, busy: bool):
        """切换忙碌状态

        Args:
            busy: 是否忙碌
        """
        self.generate_button.setEnabled(not busy)
        if busy:
            self.progress.show()
        else:
            self.progress.hide()

    def _on_generated(self, result):
        """生成完成

        Args:
            result: :class:`core.theme_generator.ThemeResult`
        """
        self._set_busy(False)
        if result is None or not result.colors:
            self.status_label.setText('没有生成有效配色')
            return

        self._result = result
        self.theme_label.setText(result.theme_name)
        self.scheme_label.setText(f'{result.scheme_label} · {len(result.colors)} 色')
        self.palette_strip.set_colors(result.colors)
        self.description_label.setText(result.description)
        self.copy_button.setEnabled(True)
        self.save_button.setEnabled(True)

        source_text = 'AI 生成' if result.source == 'ai' else '本地规则生成'
        elapsed_text = '<1 ms' if result.elapsed_ms < 1 else f'{result.elapsed_ms:.0f} ms'
        self.status_label.setText(f'{source_text} · {elapsed_text}')

        if result.fallback_reason and '未配置' not in result.fallback_reason:
            InfoBar.warning(
                title='已自动降级到本地规则',
                content=result.fallback_reason,
                orient=Qt.Orientation.Horizontal,
                isClosable=True,
                position=InfoBarPosition.TOP,
                duration=4000,
                parent=self
            )

        log_user_action('ai_prompt_generate', {
            'prompt': result.prompt,
            'count': len(result.colors),
            'source': result.source,
            'elapsed_ms': round(result.elapsed_ms, 1)
        }, 'success')

    def _on_generate_failed(self, message: str):
        """生成失败（理论上不会走到，生成器内部已降级）

        Args:
            message: 错误信息
        """
        self._set_busy(False)
        self.status_label.setText('生成失败')
        InfoBar.error(
            title='生成失败',
            content=message,
            orient=Qt.Orientation.Horizontal,
            isClosable=True,
            position=InfoBarPosition.TOP,
            duration=4000,
            parent=self
        )

    # ==================== 输出 ====================
    def _copy_all(self):
        """复制全部 HEX"""
        if not self._result:
            return
        text = ', '.join(self._result.hex_list())
        copy_to_clipboard(text)
        self.status_label.setText('已复制全部 HEX')

    def _save_to_palette(self):
        """保存到配色管理（收藏）"""
        if not self._result:
            return

        colors = [get_color_info(r, g, b) for r, g, b in self._result.colors]
        palette_data = {'name': self._result.theme_name, 'colors': colors}

        dialog = EditPaletteDialog(
            default_name=self._result.theme_name,
            palette_data=palette_data,
            parent=self.window()
        )
        if dialog.exec() != EditPaletteDialog.DialogCode.Accepted:
            return

        data = dialog.get_palette_data()
        if not data:
            return

        favorite_data = {
            'id': str(uuid.uuid4()),
            'name': data['name'],
            'colors': data['colors'],
            'created_at': datetime.now().isoformat(),
            'source': 'ai_prompt',
        }

        config_manager = get_config_manager()
        try:
            config_manager.add_favorite(favorite_data)
            config_manager.save()
        except Exception as error:
            logger.error(f"保存配色失败: {error}", exc_info=True)
            InfoBar.error(
                title='保存失败',
                content=str(error),
                orient=Qt.Orientation.Horizontal,
                isClosable=True,
                position=InfoBarPosition.TOP,
                duration=3000,
                parent=self
            )
            return

        window = self.window()
        if hasattr(window, 'refresh_palette_management'):
            window.refresh_palette_management()

        log_user_action('ai_prompt_save', {'name': data['name'], 'count': len(data['colors'])}, 'success')
        InfoBar.success(
            title='已保存',
            content=f"配色「{data['name']}」已加入配色管理。",
            orient=Qt.Orientation.Horizontal,
            isClosable=True,
            position=InfoBarPosition.TOP,
            duration=2500,
            parent=self
        )

    def update_texts(self):
        """语言切换时刷新静态文案（预留）"""
        self._update_source_badge()
