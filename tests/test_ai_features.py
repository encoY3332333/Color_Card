"""AI 扩展功能的单元测试

覆盖三个新增需求（FR-07 / FR-08 / FR-09）的核心算法，以及适配层的容错逻辑。
全部用例不依赖 Qt 界面，可在 CI 里直接跑：

    python -m pytest tests/test_ai_features.py -v

注意：涉及图片的用例会在内存里合成小图，避免引用仓库里的大文件。
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from adapter.response_parser import (
    ResponseParseError,
    extract_json,
    normalize_hex,
    parse_theme,
)
from adapter.settings_store import AISettings
from core.image_quantizer import ImageQuantizer
from core.quality_evaluator import QualityEvaluator
from core.region_analyzer import RegionAnalyzer, RegionRect, ViewTransform
from core.theme_generator import LocalThemeEngine, PromptThemeGenerator


# ==================== 测试素材 ====================
@pytest.fixture()
def split_image() -> Image.Image:
    """左右两色的测试图（方便验证区域取色是否取对位置）"""
    array = np.zeros((200, 400, 3), dtype=np.uint8)
    array[:, :200] = (220, 70, 40)      # 左半：橙红
    array[:, 200:] = (30, 90, 200)      # 右半：蓝
    return Image.fromarray(array)


# ==================== FR-07 提示词语义映射 ====================
class TestLocalThemeEngine:
    """离线配色引擎"""

    def test_warm_prompt_hits_warm_hue(self):
        engine = LocalThemeEngine()
        result = engine.generate('温暖的落日海滩', count=5)
        assert len(result.colors) == 5
        assert result.source == 'offline'
        # 主色应落在暖色区间（0~60°）
        from core.color import rgb_to_hsb
        hue = rgb_to_hsb(*result.colors[0])[0]
        assert 0 <= hue <= 60, f'主色相 {hue} 不在暖色区间'
        assert '落日' in result.theme_name or '暖' in result.theme_name

    def test_count_is_clamped(self):
        engine = LocalThemeEngine()
        assert len(engine.generate('测试', count=1).colors) >= 3
        assert len(engine.generate('测试', count=99).colors) <= 6

    def test_same_prompt_is_stable(self):
        engine = LocalThemeEngine()
        first = engine.generate('赛博朋克 电竞 直播间', count=5)
        second = engine.generate('赛博朋克 电竞 直播间', count=5)
        assert first.colors == second.colors, '相同提示词应得到相同结果（便于截图与复现）'

    def test_different_prompt_differs(self):
        engine = LocalThemeEngine()
        warm = engine.generate('温暖的日落', count=5)
        cool = engine.generate('冰冷的深海', count=5)
        assert warm.colors != cool.colors

    def test_explicit_hex_is_respected(self, ):
        engine = LocalThemeEngine()
        result = engine.generate('#FF6B35 品牌主色', count=5)
        assert (255, 107, 53) in result.colors
        assert result.scheme == 'custom'

    def test_colors_are_valid_rgb(self):
        engine = LocalThemeEngine()
        result = engine.generate('极简冷静的医疗看板', count=6)
        assert len(result.colors) == 6
        for r, g, b in result.colors:
            assert 0 <= r <= 255 and 0 <= g <= 255 and 0 <= b <= 255

    def test_generator_falls_back_without_api(self, monkeypatch):
        """没有配置接口时必须走离线分支，且不抛异常"""
        generator = PromptThemeGenerator()
        monkeypatch.setattr(generator, 'is_online', lambda: False)
        result = generator.generate('森林里的咖啡馆', count=5)
        assert result.source == 'offline'
        assert len(result.colors) == 5


# ==================== FR-08 区域分析 ====================
class TestRegionAnalyzer:
    """区域裁剪、坐标换算与取色"""

    def test_crop_uses_image_coordinates(self, split_image):
        analyzer = RegionAnalyzer()
        left = analyzer.crop(split_image, RegionRect(0, 0, 200, 200))
        right = analyzer.crop(split_image, RegionRect(200, 0, 200, 200))
        assert left.size == (200, 200)
        assert right.size == (200, 200)
        assert analyzer.quantizer.average_color(left)[0] > 180   # 偏红
        assert analyzer.quantizer.average_color(right)[2] > 150  # 偏蓝

    def test_analyze_returns_palette_per_region(self, split_image):
        analyzer = RegionAnalyzer()
        results = analyzer.analyze(split_image, [RegionRect(0, 0, 200, 200), RegionRect(200, 0, 200, 200)])
        assert len(results) == 2
        assert results[0].palette and results[1].palette
        # 左区域主色应比右区域更红
        assert results[0].dominant[0] > results[1].dominant[0]

    def test_invalid_small_region_is_skipped(self, split_image):
        analyzer = RegionAnalyzer()
        results = analyzer.analyze(split_image, [RegionRect(0, 0, 2, 2)])
        assert results == []

    def test_rect_clamp(self, split_image):
        rect = RegionRect(-50, -50, 500, 500).clamp(split_image.size)
        assert rect.left == 0 and rect.top == 0
        assert rect.right <= split_image.width
        assert rect.bottom <= split_image.height

    def test_view_transform_roundtrip(self):
        transform = ViewTransform.fit((1000, 500), (500, 500), margin=0)
        rect = RegionRect(100, 50, 200, 100)
        view = transform.to_view_rect(rect)
        back = transform.to_image_rect(view)
        assert back.x == pytest.approx(rect.x, abs=1)
        assert back.width == pytest.approx(rect.width, abs=1)

    def test_view_transform_preserves_aspect(self):
        transform = ViewTransform.fit((800, 400), (400, 400), margin=0)
        assert transform.scale == pytest.approx(0.5)
        assert transform.offset_y == pytest.approx(100)  # 上下留白


# ==================== FR-09 质量评价 ====================
class TestQualityEvaluator:
    """评分范围、确定性与点评生成"""

    def test_score_within_range(self, split_image):
        evaluator = QualityEvaluator()
        score = evaluator.evaluate(split_image)
        assert 0 <= score.total <= 100
        for name, value in score.sub_scores():
            assert 0 <= value <= 100, f'{name} 超出范围：{value}'

    def test_deterministic(self, split_image):
        evaluator = QualityEvaluator()
        first = evaluator.evaluate(split_image)
        second = evaluator.evaluate(split_image)
        assert first.total == second.total

    def test_monochrome_image_scores_low_harmony(self):
        evaluator = QualityEvaluator()
        flat = Image.new('RGB', (300, 300), (128, 128, 128))
        score = evaluator.evaluate(flat)
        # 纯灰图没有色彩层次，对比度与丰富度都应偏低
        assert score.contrast < 70
        assert score.richness < 70

    def test_comments_are_generated(self, split_image):
        evaluator = QualityEvaluator()
        score = evaluator.evaluate(split_image)
        assert score.pros and score.issues and score.advice
        report = evaluator.build_report_text(score, 'unit-test.png')
        assert '色彩质量评价报告' in report
        assert str(score.total) in report

    def test_palette_can_be_injected(self, split_image):
        """评价外部传入的主色（区域分析的结果）"""
        evaluator = QualityEvaluator()
        score = evaluator.evaluate(split_image, palette=[(220, 70, 40), (30, 90, 200)], weights=[0.5, 0.5])
        assert score.palette == [(220, 70, 40), (30, 90, 200)]


# ==================== 适配层 ====================
class TestResponseParser:
    """模型输出容错"""

    def test_plain_json(self):
        raw = '{"theme_name": "暖阳", "description": "说明", "colors": ["#E8733A", "#F2C078"]}'
        parsed = parse_theme(raw, 2)
        assert parsed['colors'] == ['#E8733A', '#F2C078']

    def test_json_in_code_fence(self):
        raw = '```json\n{"theme_name": "冷夜", "colors": ["#123456"]}\n```'
        parsed = parse_theme(raw)
        assert parsed['colors'] == ['#123456']

    def test_json_with_chatter(self):
        raw = '好的，这是配色方案：{"name": "森林", "colors": ["#2E7D32", "#A5D6A7"]} 希望你喜欢'
        parsed = parse_theme(raw)
        assert parsed['name'] == '森林'
        assert len(parsed['colors']) == 2

    def test_rgb_notation_is_normalized(self):
        raw = '{"colors": ["rgb(255, 107, 53)", "ff6b35", "#abc"]}'
        parsed = parse_theme(raw)
        assert parsed['colors'][0] == '#FF6B35'
        assert '#AABBCC' in parsed['colors']

    def test_missing_colors_raises(self):
        with pytest.raises(ResponseParseError):
            parse_theme('{"theme_name": "空"}')

    def test_extract_json_nested(self):
        data = extract_json('前言 {"a": {"b": [1, 2]}, "c": 3} 后记')
        assert data['a']['b'] == [1, 2]

    def test_normalize_hex(self):
        assert normalize_hex('#e86a33') == '#E86A33'
        assert normalize_hex('e86a33') == '#E86A33'
        assert normalize_hex('#FFF') == '#FFFFFF'
        assert normalize_hex('not-a-color') is None


class TestImageQuantizer:
    """取色量化器"""

    def test_extract_palette_on_two_color_image(self, split_image):
        quantizer = ImageQuantizer()
        palette = quantizer.extract_palette(split_image, count=5)
        assert palette
        assert any(c[0] > 150 for c in palette), '应包含红色'
        assert any(c[2] > 120 for c in palette), '应包含蓝色'

    def test_weights_sum_to_one(self, split_image):
        quantizer = ImageQuantizer()
        palette = quantizer.extract_palette(split_image, count=4)
        weights = quantizer.palette_weights(split_image, palette)
        assert sum(weights) == pytest.approx(1.0, abs=1e-6)

    def test_prepare_downscales(self):
        quantizer = ImageQuantizer()
        big = Image.new('RGB', (2000, 1000), (10, 20, 30))
        prepared = quantizer.prepare(big)
        assert max(prepared.size) <= 400


class TestAISettings:
    """配置对象"""

    def test_ready_requires_all_fields(self):
        assert not AISettings().is_ready()
        assert not AISettings(base_url='http://x', api_key='k').is_ready()
        assert AISettings(base_url='http://x', api_key='k', model='m').is_ready()

    def test_endpoint_normalization(self):
        settings = AISettings(base_url='https://api.deepseek.com/v1/', api_key='k', model='m')
        assert settings.chat_endpoint() == 'https://api.deepseek.com/v1/chat/completions'
        already = AISettings(base_url='https://x/v1/chat/completions', api_key='k', model='m')
        assert already.chat_endpoint() == 'https://x/v1/chat/completions'
