"""图片局部框选多区域色彩分析界面（FR-08）

布局：左侧为可框选的图片画布，右侧为区域列表与操作区。

交互细节：

- 框选一个区域后**立即**分析该区域并出现在右侧列表，整个过程不需要点按钮；
- 同一张图片可以框选任意多次，每个区域独立取色、独立保存；
- 选中区域后可以单独保存到配色管理，也可以把整张图 + 当前主色送到
  「AI 色彩质量评价」界面继续评价（通过主窗口的界面注册表取到目标页面）。
"""

from __future__ import annotations

# 标准库导入
import os
import uuid
from datetime import datetime

# 第三方库导入
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QHBoxLayout, QLabel, QSplitter, QVBoxLayout, QWidget
)
from qfluentwidgets import (
    CaptionLabel, ComboBox, FluentIcon, InfoBar, InfoBarPosition, PrimaryPushButton,
    PushButton, SmoothScrollArea, StrongBodyLabel, TransparentToolButton, qconfig
)

# 项目模块导入
from core import get_color_info, get_config_manager
from core.logger import get_logger, log_user_action
from core.region_analyzer import RegionAnalyzer, RegionRect, RegionResult
from dialogs import EditPaletteDialog
from utils.theme_colors import get_border_color
from .ai_widgets import AIWorker, RegionCanvas, RegionListCard

logger = get_logger("ai_region")

# 每个区域提取的主色数量选项
COUNT_OPTIONS = [3, 4, 5, 6]


class AIRegionInterface(QWidget):
    """区域色彩分析界面"""

    def __init__(self, parent=None) -> None:
        """初始化"""
        super().__init__(parent)
        self._analyzer = RegionAnalyzer()
        self._results: list[RegionResult] = []
        self._selected_index = -1
        self._worker: AIWorker | None = None

        self._build_ui()

    def _apply_list_style(self):
        """列表区跟随主题（避免深色模式下出现白底）"""
        self.scroll_area.setStyleSheet(f'''
            SmoothScrollArea {{
                border: 1px solid {get_border_color().name()};
                border-radius: 6px;
                background-color: transparent;
            }}
            SmoothScrollArea > QWidget > QWidget {{ background-color: transparent; }}
        ''')

    # ==================== 界面 ====================
    def _build_ui(self):
        """构建界面"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 16, 24, 16)
        layout.setSpacing(10)

        header = QHBoxLayout()
        title = StrongBodyLabel('图片局部框选分析', self)
        title.setStyleSheet('font-size: 18px;')
        tip = CaptionLabel('在图片上按住左键拖出矩形即可分析；可重复框选多个区域，分别保存', self)
        header.addWidget(title)
        header.addWidget(tip)
        header.addStretch(1)
        layout.addLayout(header)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.setHandleWidth(10)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(self._build_canvas_panel())
        splitter.addWidget(self._build_side_panel())
        splitter.setSizes([720, 340])
        layout.addWidget(splitter, 1)

    def _build_canvas_panel(self) -> QWidget:
        """左侧：画布 + 工具栏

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
        self.clear_button = PushButton(FluentIcon.DELETE, '清空选区', container)
        self.clear_button.clicked.connect(self._on_clear_regions)
        self.info_label = CaptionLabel('未载入图片', container)

        toolbar.addWidget(self.open_button)
        toolbar.addWidget(self.clear_button)
        toolbar.addWidget(self.info_label)
        toolbar.addStretch(1)
        box.addLayout(toolbar)

        self.canvas = RegionCanvas(container)
        self.canvas.region_added.connect(self._on_region_added)
        self.canvas.region_selected.connect(self._on_region_selected)
        self.canvas.region_removed.connect(self._on_region_removed)
        self.canvas.regions_cleared.connect(self._on_regions_cleared)
        self.canvas.image_loaded.connect(self._on_image_loaded)
        box.addWidget(self.canvas, 1)

        return container

    def _build_side_panel(self) -> QWidget:
        """右侧：区域列表与操作

        Returns:
            QWidget: 面板
        """
        container = QWidget(self)
        container.setMinimumWidth(300)
        box = QVBoxLayout(container)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(8)

        # 取色数量
        count_row = QHBoxLayout()
        count_row.addWidget(CaptionLabel('每区主色数', container))
        self.count_combo = ComboBox(container)
        for count in COUNT_OPTIONS:
            self.count_combo.addItem(f'{count} 色', userData=count)
        self.count_combo.setCurrentIndex(2)
        self.count_combo.setFixedWidth(90)
        self.count_combo.currentIndexChanged.connect(self._on_count_changed)
        count_row.addWidget(self.count_combo)
        count_row.addStretch(1)
        box.addLayout(count_row)

        # 区域列表
        list_header = QHBoxLayout()
        self.list_title = StrongBodyLabel('分析结果（0）', container)
        list_header.addWidget(self.list_title)
        list_header.addStretch(1)
        self.analyze_button = TransparentToolButton(FluentIcon.SYNC, container)
        self.analyze_button.setToolTip('重新分析全部区域')
        self.analyze_button.clicked.connect(self._analyze_all)
        list_header.addWidget(self.analyze_button)
        box.addLayout(list_header)

        self.scroll_area = SmoothScrollArea(container)
        self.scroll_area.setWidgetResizable(True)
        self._apply_list_style()
        qconfig.themeChangedFinished.connect(self._apply_list_style)
        self.list_container = QWidget()
        self.list_container.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, False)
        self.list_layout = QVBoxLayout(self.list_container)
        self.list_layout.setContentsMargins(8, 8, 8, 8)
        self.list_layout.setSpacing(6)
        self.empty_label = CaptionLabel('框选区域后，这里会显示每个区域的主色卡', self.list_container)
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_label.setWordWrap(True)
        self.list_layout.addWidget(self.empty_label)
        self.list_layout.addStretch(1)
        self.scroll_area.setWidget(self.list_container)
        box.addWidget(self.scroll_area, 1)

        # 底部操作
        self.save_button = PrimaryPushButton(FluentIcon.HEART, '保存选中区域', container)
        self.save_button.setEnabled(False)
        self.save_button.clicked.connect(self._save_selected)
        box.addWidget(self.save_button)

        self.evaluate_button = PushButton(FluentIcon.ROBOT, '送到 AI 色彩评价', container)
        self.evaluate_button.setEnabled(False)
        self.evaluate_button.setToolTip('把当前图片与选中区域的主色送到色彩质量评价界面')
        self.evaluate_button.clicked.connect(self._send_to_evaluator)
        box.addWidget(self.evaluate_button)

        return container

    # ==================== 图片 ====================
    def _on_open_image(self):
        """打开图片"""
        self.canvas.open_dialog()

    def _on_image_loaded(self, path: str):
        """图片载入完成

        Args:
            path: 图片路径
        """
        name = os.path.basename(path) if path else '剪贴板图片'
        image = self.canvas.pil_image
        size_text = f'{image.width}×{image.height}' if image else ''
        self.info_label.setText(f'{name}  {size_text}  · 已框选 0 个区域')
        self._results.clear()
        self._selected_index = -1
        self._rebuild_list()

    # ==================== 选区事件 ====================
    def _on_region_added(self, rect: RegionRect):
        """新增选区后立即分析

        Args:
            rect: 新增的选区（图片坐标）
        """
        if not self.canvas.has_image():
            return

        count = self.count_combo.currentData() or 5
        results = self._analyzer.analyze(self.canvas.pil_image, [rect], count=count)
        if not results:
            return

        result = results[0]
        result.index = len(self._results) + 1
        self._results.append(result)
        self._selected_index = len(self._results) - 1
        self._rebuild_list()
        self._update_info()
        log_user_action('ai_region_analyze', {
            'index': result.index,
            'area_ratio': round(result.area_ratio, 4),
            'colors': len(result.palette)
        }, 'success')

    def _on_region_selected(self, index: int):
        """选区被选中

        Args:
            index: 索引
        """
        self._selected_index = index
        self._refresh_selection()

    def _on_region_removed(self, index: int):
        """选区被删除

        Args:
            index: 被删除的索引
        """
        if 0 <= index < len(self._results):
            self._results.pop(index)
        # 重新编号，保持与画布上的徽标一致
        for order, result in enumerate(self._results, start=1):
            result.index = order
        self._selected_index = min(index, len(self._results) - 1)
        self._rebuild_list()
        self._update_info()

    def _on_regions_cleared(self):
        """选区全部清空"""
        self._results.clear()
        self._selected_index = -1
        self._rebuild_list()
        self._update_info()

    def _on_count_changed(self, _index: int):
        """主色数量变化时重算"""
        if self.canvas.has_image() and self.canvas.regions:
            self._analyze_all()

    # ==================== 分析 ====================
    def _analyze_all(self):
        """重新分析全部区域（工作线程）"""
        if not self.canvas.has_image() or not self.canvas.regions:
            return

        image = self.canvas.pil_image
        regions = self.canvas.regions
        count = self.count_combo.currentData() or 5

        self.analyze_button.setEnabled(False)
        self.info_label.setText('正在分析…')

        analyzer = self._analyzer

        def task():
            return analyzer.analyze(image, regions, count=count)

        self._worker = AIWorker(task, self)
        self._worker.finished_ok.connect(self._on_analyzed_all)
        self._worker.failed.connect(self._on_analyze_failed)
        self._worker.start()

    def _on_analyzed_all(self, results: list[RegionResult]):
        """全部区域分析完成

        Args:
            results: 结果列表
        """
        self.analyze_button.setEnabled(True)
        self._results = list(results or [])
        self._selected_index = 0 if self._results else -1
        self._rebuild_list()
        self._update_info()

    def _on_analyze_failed(self, message: str):
        """分析失败

        Args:
            message: 错误信息
        """
        self.analyze_button.setEnabled(True)
        self.info_label.setText('分析失败')
        InfoBar.error(
            title='分析失败',
            content=message,
            orient=Qt.Orientation.Horizontal,
            isClosable=True,
            position=InfoBarPosition.TOP,
            duration=4000,
            parent=self
        )

    # ==================== 列表渲染 ====================
    def _rebuild_list(self):
        """重建右侧区域列表"""
        # 清空旧项（保留末尾的弹簧）
        while self.list_layout.count() > 2:
            item = self.list_layout.takeAt(0)
            widget = item.widget()
            if widget is not None and widget is not self.empty_label:
                widget.deleteLater()

        self.empty_label.setVisible(not self._results)
        for position, result in enumerate(self._results):
            card = RegionListCard(position, result, self.list_container)
            card.clicked.connect(self._on_card_clicked)
            card.delete_requested.connect(self._on_card_deleted)
            self.list_layout.insertWidget(position, card)

        self.list_title.setText(f'分析结果（{len(self._results)}）')
        self._refresh_selection()

    def _refresh_selection(self):
        """同步选中态到列表与按钮"""
        for position in range(len(self._results)):
            item = self.list_layout.itemAt(position)
            if item is None:
                continue
            widget = item.widget()
            if isinstance(widget, RegionListCard):
                widget.set_selected(position == self._selected_index)

        has_selection = 0 <= self._selected_index < len(self._results)
        self.save_button.setEnabled(has_selection)
        self.evaluate_button.setEnabled(has_selection and self.canvas.has_image())

    def _on_card_clicked(self, index: int):
        """列表项点击 → 选中画布对应选区

        Args:
            index: 索引
        """
        self.canvas.select_region(index)
        self._selected_index = index
        self._refresh_selection()

    def _on_card_deleted(self, index: int):
        """列表项删除

        Args:
            index: 索引
        """
        self.canvas.remove_region(index)

    def _update_info(self):
        """更新顶部信息文字"""
        if self.canvas.has_image():
            image = self.canvas.pil_image
            self.info_label.setText(
                f'{image.width}×{image.height}  · 已框选 {len(self.canvas.regions)} 个区域'
            )
        else:
            self.info_label.setText('未载入图片')

    def _on_clear_regions(self):
        """清空选区按钮"""
        self.canvas.clear_regions()

    # ==================== 保存与联动 ====================
    def _save_selected(self):
        """保存选中区域的主色到配色管理"""
        if not (0 <= self._selected_index < len(self._results)):
            return

        result = self._results[self._selected_index]
        default_name = f'区域 {result.index} · 主色'
        colors = [get_color_info(r, g, b) for r, g, b in result.palette]
        if not colors:
            InfoBar.warning(
                title='没有可用颜色',
                content='该区域取色结果为空，请重新框选。',
                orient=Qt.Orientation.Horizontal,
                isClosable=True,
                position=InfoBarPosition.TOP,
                duration=2500,
                parent=self
            )
            return

        dialog = EditPaletteDialog(
            default_name=default_name,
            palette_data={'name': default_name, 'colors': colors},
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
            'source': 'ai_region',
        }

        config_manager = get_config_manager()
        try:
            config_manager.add_favorite(favorite_data)
            config_manager.save()
        except Exception as error:
            logger.error(f"保存区域配色失败: {error}", exc_info=True)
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

        log_user_action('ai_region_save', {'name': data['name'], 'count': len(data['colors'])}, 'success')
        InfoBar.success(
            title='已保存',
            content=f"配色「{data['name']}」已加入配色管理。",
            orient=Qt.Orientation.Horizontal,
            isClosable=True,
            position=InfoBarPosition.TOP,
            duration=2500,
            parent=self
        )

    def _send_to_evaluator(self):
        """把当前图片与选中区域主色送到色彩质量评价界面"""
        if not (0 <= self._selected_index < len(self._results)):
            return

        result = self._results[self._selected_index]
        window = self.window()

        try:
            evaluator_interface = window._get_interface('aiQuality')
        except Exception as error:
            logger.warning(f"无法跳转到质量评价界面: {error}")
            return

        evaluator_interface.set_analysis(
            image=self.canvas.pil_image,
            palette=list(result.palette),
            weights=list(result.weights),
            image_name=(f'{os.path.basename(self.canvas.image_path)} · 区域 {result.index}'
                        if self.canvas.image_path else f'区域 {result.index}')
        )
        window.switchTo(evaluator_interface)
