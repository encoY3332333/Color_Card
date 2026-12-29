"""图片色彩质量评价模块（FR-09）

评价思路：先用可复现的客观指标打分，再让大模型把指标翻译成人话。

五个子项（权重与设计文档一致）：

========  ======  ====================================================
子项      权重    含义
========  ======  ====================================================
和谐度 H  0.30    色相分布是否落在经典配色关系上（单色/类似/互补/三角）
对比度 D  0.25    主色之间的明度落差与 WCAG 对比度，决定层次与可读性
丰富度 Q  0.15    色相覆盖度与饱和度变化，过低会灰、过高会花
平衡度 B  0.15    主色的面积占比分布，是否有一个明确的视觉重心
饱和度 S  0.15    整体饱和度是否处于舒适区间，惩罚过饱和与灰蒙蒙
========  ======  ====================================================

总分 = 0.30H + 0.25D + 0.15Q + 0.15B + 0.15S，满分 100。
所有指标均可复现，不依赖网络；配置了大模型后可追加一段自然语言点评。
"""

from __future__ import annotations

# 标准库导入
import time
from dataclasses import dataclass, field

# 第三方库导入
import numpy as np
from PIL import Image

# 项目模块导入
from core.color import rgb_to_hsb, rgb_to_hex
from core.contrast import calculate_relative_luminance
from core.harmony import analyze_harmony
from core.image_quantizer import ImageQuantizer
from core.logger import get_logger

logger = get_logger("quality_evaluator")

# 各子项权重
WEIGHTS = {
    'harmony': 0.30,
    'contrast': 0.25,
    'richness': 0.15,
    'balance': 0.15,
    'saturation': 0.15,
}

# 评级门槛
LEVEL_EXCELLENT = 88
LEVEL_GOOD = 78
LEVEL_FAIR = 66


@dataclass
class QualityScore:
    """一次色彩质量评价的结果

    Attributes:
        total: 总分 0~100
        harmony: 和谐度得分
        contrast: 对比度得分
        richness: 丰富度得分
        balance: 平衡度得分
        saturation: 饱和度得分
        level: 评级文字
        metrics: 原始指标（便于在报告里给出具体数值）
        pros: 优点列表
        issues: 问题列表
        advice: 改进建议列表
        palette: 被评价的主色
        elapsed_ms: 评价耗时
    """

    total: float = 0.0
    harmony: float = 0.0
    contrast: float = 0.0
    richness: float = 0.0
    balance: float = 0.0
    saturation: float = 0.0
    level: str = ''
    metrics: dict = field(default_factory=dict)
    pros: list[str] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)
    advice: list[str] = field(default_factory=list)
    palette: list[tuple[int, int, int]] = field(default_factory=list)
    elapsed_ms: float = 0.0

    def sub_scores(self) -> list[tuple[str, float]]:
        """按固定顺序返回子项名称与分数（供界面画条）"""
        return [
            ('和谐度', self.harmony),
            ('对比度', self.contrast),
            ('色彩丰富度', self.richness),
            ('色彩平衡', self.balance),
            ('饱和度控制', self.saturation),
        ]

    @property
    def palette_hex(self) -> list[str]:
        """主色的 HEX 列表"""
        return [rgb_to_hex(r, g, b) for r, g, b in self.palette]


class QualityEvaluator:
    """图片色彩质量评价器"""

    def __init__(self, quantizer: ImageQuantizer | None = None) -> None:
        """初始化

        Args:
            quantizer: 取色量化器，为空时新建
        """
        self._quantizer = quantizer or ImageQuantizer()

    def evaluate(
        self,
        image: Image.Image,
        palette: list[tuple[int, int, int]] | None = None,
        weights: list[float] | None = None,
        count: int = 5
    ) -> QualityScore:
        """评价一张图片（或某个区域）的色彩质量

        Args:
            image: PIL 图片
            palette: 待评价的主色；为空时自动从图片提取
            weights: 各主色的面积占比；为空时自动计算
            count: 自动取色时的颜色数量

        Returns:
            QualityScore: 评价结果
        """
        started = time.perf_counter()
        if image is None:
            return QualityScore(level='无法评价')

        palette = self._normalize_palette(palette) or \
            list(self._quantizer.extract_palette(image, count=count))
        if not palette:
            return QualityScore(level='无法评价')

        weights = list(weights or self._quantizer.palette_weights(image, palette))
        stats = self._quantizer.color_stats(image)

        metrics = self._build_metrics(palette, weights, stats)
        harmony = self._score_harmony(palette)
        contrast = self._score_contrast(metrics)
        richness = self._score_richness(metrics)
        balance = self._score_balance(weights)
        saturation = self._score_saturation(metrics)

        total = round(
            harmony * WEIGHTS['harmony'] + contrast * WEIGHTS['contrast'] +
            richness * WEIGHTS['richness'] + balance * WEIGHTS['balance'] +
            saturation * WEIGHTS['saturation'], 1
        )

        score = QualityScore(
            total=total,
            harmony=round(harmony, 1),
            contrast=round(contrast, 1),
            richness=round(richness, 1),
            balance=round(balance, 1),
            saturation=round(saturation, 1),
            level=self._level_of(total),
            metrics=metrics,
            palette=palette,
            elapsed_ms=(time.perf_counter() - started) * 1000
        )
        score.pros, score.issues, score.advice = self._build_comments(score)
        return score

    @staticmethod
    def _normalize_palette(palette) -> list[tuple[int, int, int]]:
        """校验并规范化主色列表，过滤非法条目

        Args:
            palette: 可能来自界面或其他模块的主色列表

        Returns:
            list[tuple[int, int, int]]: 合法的主色
        """
        if not palette or isinstance(palette, (str, bytes)):
            return []
        normalized = []
        for color in palette:
            if isinstance(color, (tuple, list)) and len(color) == 3:
                try:
                    normalized.append(tuple(int(v) for v in color))
                except (TypeError, ValueError):
                    continue
        return normalized

    # ==================== 指标 ====================
    def _build_metrics(
        self,
        palette: list[tuple[int, int, int]],
        weights: list[float],
        stats: dict[str, float]
    ) -> dict:
        """汇总原始指标

        Args:
            palette: 主色
            weights: 面积占比
            stats: 图片色彩统计

        Returns:
            dict: 指标字典
        """
        luminances = [calculate_relative_luminance(color) for color in palette]
        brightest = max(luminances)
        darkest = min(luminances)
        wcag_ratio = (brightest + 0.05) / (darkest + 0.05)

        hsbs = [rgb_to_hsb(r, g, b) for r, g, b in palette]
        hues = [h for h, _s, _v in hsbs]
        saturations = [s for _h, s, _v in hsbs]

        # 主色相跨度（取两两最大距离）
        spread = 0.0
        for index, hue in enumerate(hues):
            for other in hues[index + 1:]:
                diff = abs(hue - other) % 360
                spread = max(spread, min(diff, 360 - diff))

        return {
            'wcag_ratio': round(wcag_ratio, 2),
            'luminance_min': round(darkest, 4),
            'luminance_max': round(brightest, 4),
            'hue_spread': round(spread, 1),
            'palette_saturation_mean': round(float(np.mean(saturations)), 1),
            'palette_saturation_std': round(float(np.std(saturations)), 1),
            'image_mean_saturation': round(stats['mean_saturation'] * 100, 1),
            'image_value_range': round(stats['value_range'] * 100, 1),
            'hue_coverage': round(stats['hue_coverage'] * 100, 1),
            'weight_max': round(max(weights) * 100, 1) if weights else 0.0,
            'weight_entropy': round(self._entropy(weights), 3) if weights else 0.0,
        }

    @staticmethod
    def _entropy(weights: list[float]) -> float:
        """归一化信息熵（0~1），衡量面积分布是否均衡

        Args:
            weights: 面积占比列表

        Returns:
            float: 归一化熵
        """
        values = [w for w in weights if w > 1e-6]
        if len(values) <= 1:
            return 0.0
        p = np.asarray(values, dtype=np.float64)
        p = p / p.sum()
        entropy = -float(np.sum(p * np.log(p))) / float(np.log(len(weights)))
        return max(0.0, min(1.0, entropy))

    # ==================== 打分 ====================
    @staticmethod
    def _score_harmony(palette: list[tuple[int, int, int]]) -> float:
        """和谐度：复用核心模块的配色关系判定

        Args:
            palette: 主色

        Returns:
            float: 0~100
        """
        colors = [{'hsb': rgb_to_hsb(r, g, b)} for r, g, b in palette]
        try:
            result = analyze_harmony(colors)
            score = float(result.get('score', 0))
        except Exception as error:  # 极端输入下的保护
            logger.warning(f"和谐度计算失败: {error}")
            score = 60.0
        return max(0.0, min(100.0, score))

    @staticmethod
    def _score_contrast(metrics: dict) -> float:
        """对比度：以 WCAG 对比度为骨架，结合整体明度跨度

        评分锚点：1.5 以下层次不足，4.5 达标，7 以上层次丰富，超过 15 会过硬。

        Args:
            metrics: 指标字典

        Returns:
            float: 0~100
        """
        ratio = metrics['wcag_ratio']
        if ratio < 1.5:
            base = 30 + (ratio - 1.0) / 0.5 * 25
        elif ratio < 4.5:
            base = 55 + (ratio - 1.5) / 3.0 * 30
        elif ratio <= 10.0:
            base = 85 + min(15.0, (ratio - 4.5) / 5.5 * 15)
        else:
            base = 100 - min(20.0, (ratio - 10.0) * 1.5)

        # 图片本身明度跨度太小，视觉上会"平"
        value_range = metrics['image_value_range']
        if value_range < 25:
            base -= (25 - value_range) * 0.6

        return max(0.0, min(100.0, base))

    @staticmethod
    def _score_richness(metrics: dict) -> float:
        """丰富度：色相覆盖度落在 40%~85% 最舒服

        Args:
            metrics: 指标字典

        Returns:
            float: 0~100
        """
        coverage = metrics['hue_coverage']
        if coverage < 25:
            score = 40 + coverage / 25 * 25          # 过灰
        elif coverage <= 85:
            score = 65 + (coverage - 25) / 60 * 35   # 舒适区间
        else:
            score = 100 - (coverage - 85) * 1.2      # 过花

        # 饱和度变化太小说明层次单一
        sat_std = metrics['palette_saturation_std']
        if sat_std < 8:
            score -= (8 - sat_std) * 1.5

        return max(0.0, min(100.0, score))

    @staticmethod
    def _score_balance(weights: list[float]) -> float:
        """平衡度：要有主次，但不能一片色压死

        理想区间：最大占比 35%~65%，归一化熵 0.55~0.95。

        Args:
            weights: 面积占比

        Returns:
            float: 0~100
        """
        if not weights:
            return 70.0

        dominant = max(weights)
        if dominant > 0.85:
            score = 100 - (dominant - 0.85) * 300     # 几乎单一颜色
        elif dominant < 0.20:
            score = 55 + dominant * 100               # 没有重心
        elif 0.30 <= dominant <= 0.70:
            score = 92.0
        else:
            score = 92 - abs(dominant - 0.5) * 60

        entropy = QualityEvaluator._entropy(weights)
        if entropy < 0.35:
            score -= (0.35 - entropy) * 40
        elif entropy > 0.97:
            score -= 6

        return max(0.0, min(100.0, score))

    @staticmethod
    def _score_saturation(metrics: dict) -> float:
        """饱和度控制：过饱和刺眼，过低发灰

        Args:
            metrics: 指标字典

        Returns:
            float: 0~100
        """
        mean_sat = metrics['image_mean_saturation']
        if mean_sat < 8:
            score = 45 + mean_sat / 8 * 30            # 灰蒙蒙
        elif mean_sat <= 75:
            score = 75 + (mean_sat - 8) / 67 * 25     # 舒适
        else:
            score = 100 - (mean_sat - 75) * 1.8       # 过饱和

        return max(0.0, min(100.0, score))

    @staticmethod
    def _level_of(total: float) -> str:
        """总分 → 评级

        Args:
            total: 总分

        Returns:
            str: 评级文字
        """
        if total >= LEVEL_EXCELLENT:
            return '优秀'
        if total >= LEVEL_GOOD:
            return '良好'
        if total >= LEVEL_FAIR:
            return '中等'
        return '待改进'

    # ==================== 点评 ====================
    def _build_comments(self, score: QualityScore) -> tuple[list[str], list[str], list[str]]:
        """根据子项得分生成优点、问题与建议

        Args:
            score: 评价结果

        Returns:
            tuple: (优点列表, 问题列表, 建议列表)
        """
        metrics = score.metrics
        pros: list[str] = []
        issues: list[str] = []
        advice: list[str] = []

        if score.harmony >= 80:
            pros.append(f"配色关系清晰，主色相跨度为 {metrics['hue_spread']}°，整体观感统一。")
        elif score.harmony < 65:
            issues.append(f"色相关系较松散（跨度 {metrics['hue_spread']}°），缺少可识别的配色逻辑。")
            advice.append("尝试收敛到单色系或类似色，对比色只保留一种作为点缀。")

        if score.contrast >= 80:
            pros.append(f"明暗层次充足，主色间 WCAG 对比度 {metrics['wcag_ratio']}:1，文字与背景区分度高。")
        elif score.contrast < 60:
            issues.append(f"明暗落差不足（{metrics['wcag_ratio']}:1），画面容易发闷，文字可读性有风险。")
            advice.append("增加一个深色（明度 30% 以下）或浅色（明度 90% 以上）拉开层次。")

        if score.richness >= 75:
            pros.append(f"色相覆盖 {metrics['hue_coverage']}%，色彩丰富但不过分张扬。")
        elif score.richness < 55:
            issues.append("色彩过于集中，画面偏灰或偏单调。")
            advice.append("补充一个邻近色相作过渡，或提高点缀色的饱和度。")

        if score.balance >= 80:
            pros.append(f"主色占比 {metrics['weight_max']}%，视觉重心明确且留有余地。")
        elif score.balance < 60:
            issues.append("色彩面积分配失衡，某一种颜色占据过多画面。")
            advice.append("把主色控制在画面 40%~60%，其余颜色作为辅助与点缀。")

        if score.saturation >= 80:
            pros.append("整体饱和度处于舒适区间，久看不累。")
        elif score.saturation < 60:
            issues.append(f"平均饱和度 {metrics['image_mean_saturation']}%，偏高或偏低都会削弱质感。")
            advice.append("给高饱和色降 10%~15%，或用低饱和色做背景缓冲。")

        if not issues:
            issues.append('未发现明显问题，可作为成品配色使用。')
        if not advice:
            advice.append('可在此基础上做明度微调，适配深色模式。')

        return pros[:4], issues[:4], advice[:4]

    def build_report_text(self, score: QualityScore, image_name: str = '') -> str:
        """生成可直接复制的文字报告

        Args:
            score: 评价结果
            image_name: 图片来源名称

        Returns:
            str: 报告文本
        """
        lines = [
            '色彩质量评价报告',
            f"图片：{image_name or '未命名'}",
            f"综合得分：{score.total} / 100（{score.level}）",
            '',
            '一、分项得分',
        ]
        for name, value in score.sub_scores():
            lines.append(f"  {name}：{value}")

        lines.extend(['', '二、主色'])
        for index, hex_value in enumerate(score.palette_hex, start=1):
            lines.append(f"  {index}. {hex_value}")

        lines.extend(['', '三、优点'])
        lines.extend(f"  - {item}" for item in score.pros)

        lines.extend(['', '四、问题'])
        lines.extend(f"  - {item}" for item in score.issues)

        lines.extend(['', '五、改进建议'])
        lines.extend(f"  - {item}" for item in score.advice)

        lines.extend([
            '',
            '六、关键指标',
            f"  WCAG 对比度：{score.metrics['wcag_ratio']}:1",
            f"  主色相跨度：{score.metrics['hue_spread']}°",
            f"  色相覆盖度：{score.metrics['hue_coverage']}%",
            f"  平均饱和度：{score.metrics['image_mean_saturation']}%",
            f"  主色最大占比：{score.metrics['weight_max']}%",
        ])
        return '\n'.join(lines)

    # ==================== AI 点评 ====================
    def build_comment_messages(self, score: QualityScore) -> list[dict[str, str]]:
        """构造"让模型点评"的消息

        Args:
            score: 评价结果

        Returns:
            list[dict[str, str]]: OpenAI 消息
        """
        system = (
            "你是一名色彩顾问，面向设计师给出具体的、可执行的点评。"
            "语气专业但不生硬，不要空话。输出纯文本，分三段：总体评价、主要问题、改进建议，"
            "每段 2~3 句，总字数不超过 220 字，不要使用 Markdown 标题符号。"
        )
        metrics = score.metrics
        user = (
            f"这是一张图片的主色（HEX）：{', '.join(score.palette_hex)}。\n"
            f"客观指标：综合得分 {score.total}，和谐度 {score.harmony}，对比度 {score.contrast}，"
            f"丰富度 {score.richness}，平衡度 {score.balance}，饱和度控制 {score.saturation}；"
            f"WCAG 对比度 {metrics['wcag_ratio']}:1，色相跨度 {metrics['hue_spread']}°，"
            f"平均饱和度 {metrics['image_mean_saturation']}%，主色最大占比 {metrics['weight_max']}%。\n"
            "请据此点评这张图在配色上的优缺点，并给出 2~3 条具体改进动作。"
        )
        return [
            {'role': 'system', 'content': system},
            {'role': 'user', 'content': user},
        ]

    def ai_comment(self, score: QualityScore, client) -> str:
        """请求模型生成点评（失败时返回空串，由界面回退到规则文案）

        Args:
            score: 评价结果
            client: :class:`adapter.AIClient` 实例

        Returns:
            str: 点评文本
        """
        from adapter.response_parser import parse_comment

        if client is None or not client.is_ready():
            return ''
        try:
            raw = client.request_chat(self.build_comment_messages(score), json_mode=False, max_tokens=600)
        except Exception as error:
            logger.warning(f"AI 点评失败，使用规则文案: {error}")
            return ''
        return parse_comment(raw)

    def local_comment(self, score: QualityScore) -> str:
        """本地规则生成的点评（无网络时的默认文本）

        Args:
            score: 评价结果

        Returns:
            str: 点评文本
        """
        overall = (
            f"这张图的配色综合得分 {score.total} 分，属于「{score.level}」。"
            f"其中和谐度 {score.harmony}、对比度 {score.contrast}，"
            f"{'整体结构是成立的' if score.total >= LEVEL_GOOD else '基础结构还需要打磨'}。"
        )
        problem = '主要问题：' + '；'.join(score.issues)
        suggestion = '改进建议：' + '；'.join(score.advice)
        return '\n\n'.join([overall, problem, suggestion])
