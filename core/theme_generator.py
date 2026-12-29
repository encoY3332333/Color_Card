"""提示词生成配色模块（FR-07）

两级生成策略，保证"有网用模型、没网也能演示"：

1. **在线模式**：把用户的自然语言提示词交给大模型（OpenAI 兼容接口），
   要求返回结构化 JSON（主题名、说明、颜色列表），再经校验与补齐；
2. **离线模式**：内置中文/英文色彩语义词库，把提示词映射到色相、彩度、
   明度与配色类型，用规则算法生成成组配色。

无论走哪条路径，最终都返回统一的 :class:`ThemeResult`，界面无需关心来源。

色相命名与配色类型说明见模块内的 ``HUE_NAMES`` 与 ``SCHEME_NAMES``。
"""

from __future__ import annotations

# 标准库导入
import hashlib
import math
import re
import time
from dataclasses import dataclass, field

# 项目模块导入
from core.color import hsb_to_rgb, rgb_to_hsb, rgb_to_hex
from core.logger import get_logger

logger = get_logger("theme_generator")

# 一组配色里任意两色的最小 RGB 曼哈顿距离（低于该值视为"看起来是同一个颜色"）
MIN_COLOR_DISTANCE = 48

# 支持的配色类型（与核心模块的算法命名保持一致）
SCHEME_NAMES = {
    'monochromatic': '单色系',
    'analogous': '类似色',
    'complementary': '互补色',
    'split_complementary': '分裂互补',
    'triadic': '三角色',
}

# 色相命名区间：[(上界角度, 名称), ...]
HUE_NAMES: list[tuple[int, str]] = [
    (10, '正红'), (20, '朱红'), (35, '橙'), (48, '琥珀'), (58, '黄'),
    (70, '黄绿'), (90, '草绿'), (150, '翠绿'), (175, '青绿'), (190, '青色'),
    (210, '天蓝'), (240, '宝蓝'), (260, '群青'), (280, '蓝紫'), (300, '紫'),
    (320, '品红'), (340, '玫红'), (355, '粉红'), (360, '正红'),
]


def hue_name(hue: float) -> str:
    """把色相角度翻译成中文色名

    Args:
        hue: 色相角度 0~360

    Returns:
        str: 色名，如 "橙"、"宝蓝"
    """
    value = float(hue) % 360.0
    for upper, name in HUE_NAMES:
        if value < upper:
            return name
    return '正红'


@dataclass
class ThemeResult:
    """一次配色生成的结果

    Attributes:
        prompt: 用户输入的提示词
        theme_name: 主题名称
        description: 配色说明
        colors: RGB 颜色列表
        scheme: 配色类型（见 ``SCHEME_NAMES`` 的键）
        source: ``'ai'`` 或 ``'offline'``
        elapsed_ms: 生成耗时
        fallback_reason: 在线生成失败降级时的原因（供界面提示）
    """

    prompt: str
    theme_name: str
    description: str
    colors: list[tuple[int, int, int]] = field(default_factory=list)
    scheme: str = 'analogous'
    source: str = 'offline'
    elapsed_ms: float = 0.0
    fallback_reason: str = ''

    def hex_list(self) -> list[str]:
        """颜色列表的 HEX 表示"""
        return [rgb_to_hex(r, g, b) for r, g, b in self.colors]

    @property
    def scheme_label(self) -> str:
        """配色类型的中文名"""
        return SCHEME_NAMES.get(self.scheme, '自定义')


# ==================== 离线语义词库 ====================
@dataclass
class MoodEntry:
    """一条色彩语义

    Attributes:
        keywords: 触发词（中英文均可）
        name: 主题名
        hue: 基准色相
        saturation: 基准饱和度 0~100
        value: 基准明度 0~100
        scheme: 推荐配色类型
        scene: 适用场景描述
    """

    keywords: tuple[str, ...]
    name: str
    hue: float
    saturation: float
    value: float
    scheme: str
    scene: str


# 词库覆盖日常设计里最常出现的描述，命中即按语义生成
MOOD_LIBRARY: list[MoodEntry] = [
    MoodEntry(('温暖', '暖', '阳光', '落日', '夕阳', '黄昏', '沙滩', '橙', 'warm', 'sunset'),
               '落日暖沙', 24, 78, 88, 'analogous', '活动页、旅行主题、餐饮宣传'),
    MoodEntry(('海洋', '海', '深海', '清凉', '夏天', '夏日', '水', 'ocean', 'sea', 'summer'),
               '夏日海岸', 198, 72, 78, 'analogous', '夏季促销、饮品、清爽类产品'),
    MoodEntry(('森林', '自然', '植物', '草', '绿', 'forest', 'nature', 'green'),
               '林间绿意', 138, 48, 62, 'analogous', '环保、健康、有机食品'),
    MoodEntry(('科技', '未来', '赛博', '霓虹', 'tech', 'cyber', 'neon', '电子'),
               '赛博夜空', 268, 82, 72, 'split_complementary', '科技产品、发布会、游戏'),
    MoodEntry(('专业', '商务', '稳重', '企业', 'business', 'corporate', '金融'),
               '商务深蓝', 216, 58, 46, 'monochromatic', '企业官网、财报、B 端产品'),
    MoodEntry(('高级', '轻奢', '优雅', '莫兰迪', '灰调', 'elegant', 'luxury', '素雅'),
               '莫兰迪灰调', 30, 18, 76, 'monochromatic', '美妆、家居、时装'),
    MoodEntry(('复古', '怀旧', '胶片', '老', 'retro', 'vintage'),
               '胶片复古', 32, 46, 62, 'split_complementary', '文创、音乐、怀旧主题'),
    MoodEntry(('少女', '甜美', '可爱', '粉色', 'cute', 'pink', 'sweet'),
               '甜心粉调', 338, 46, 90, 'analogous', '母婴、甜品、社交活动'),
    MoodEntry(('热烈', '激情', '活力', '运动', '红色', 'energy', 'sport', 'passion'),
               '活力燃橙', 8, 84, 84, 'complementary', '运动品牌、促销、直播'),
    MoodEntry(('冷静', '极简', '简约', '性冷淡', 'minimal', 'clean', 'cold'),
               '极简冷白', 210, 10, 94, 'monochromatic', '作品集、文档、工具类产品'),
    MoodEntry(('咖啡', '大地', '棕色', '木质', 'coffee', 'earth', 'wood'),
               '咖啡大地', 28, 40, 46, 'analogous', '咖啡馆、烘焙、手作品牌'),
    MoodEntry(('梦幻', '星光', '紫', 'dream', 'purple', 'magic'),
               '梦幻星紫', 282, 44, 82, 'analogous', '美妆、活动页、插画'),
    MoodEntry(('清晨', '薄雾', '淡雅', 'morning', 'mist'),
               '清晨薄雾', 192, 26, 92, 'analogous', '阅读类、健康类、生活记录'),
    MoodEntry(('秋', '枫叶', '丰收', 'autumn', 'maple'),
               '秋日枫糖', 18, 66, 74, 'analogous', '秋季活动、食品、服饰'),
    MoodEntry(('冬', '雪', '冰', 'winter', 'snow', 'ice'),
               '冬日冰蓝', 204, 22, 94, 'monochromatic', '冬季主题、护肤、清洁'),
    MoodEntry(('国潮', '传统', '东方', '青花', 'chinese', 'oriental'),
               '东方青花', 214, 62, 58, 'complementary', '国风文创、节庆海报'),
    MoodEntry(('警戒', '警示', '安全', 'warning', 'alert'),
               '安全警示', 42, 92, 96, 'complementary', '提示信息、安全类界面'),
    MoodEntry(('医疗', '健康', '医院', 'medical', 'health'),
               '医疗洁净', 186, 42, 88, 'analogous', '医疗、健康管理'),
    MoodEntry(('游戏', '电竞', '像素', 'game', 'esports'),
               '电竞幻彩', 288, 88, 78, 'split_complementary', '游戏界面、直播封面'),
    MoodEntry(('校园', '青春', '活力橙', 'campus', 'youth'),
               '校园青春', 36, 76, 92, 'triadic', '校园活动、学生社团'),
]

# 提示词中直接出现的颜色词 → 色相（用于词库未命中时兜底）
DIRECT_HUE_WORDS: dict[str, float] = {
    '红': 0, '橙': 28, '黄': 52, '绿': 132, '青': 186, '蓝': 216,
    '紫': 282, '粉': 338, '棕': 28, '灰': 0, '黑': 0, '白': 0,
    'red': 0, 'orange': 28, 'yellow': 52, 'green': 132,
    'cyan': 186, 'blue': 216, 'purple': 282, 'pink': 338,
}

# 明暗倾向词：影响生成结果整体明度
DARK_WORDS = ('暗', '深色', '夜', '黑', 'dark', 'night', 'moody')
LIGHT_WORDS = ('亮', '浅色', '明亮', '白', 'light', 'bright', 'pastel')

# 提示词中直接出现的十六进制颜色
HEX_TOKEN = re.compile(r'#([0-9a-fA-F]{6})\b|#([0-9a-fA-F]{3})\b')


class LocalThemeEngine:
    """离线配色引擎

    把提示词解析成"色相 + 彩度 + 明度 + 配色类型"，再用规则算法展开成色卡。
    相同提示词输出稳定（以提示词哈希作为随机种子），便于截图与答辩演示。
    """

    def generate(self, prompt: str, count: int = 5) -> ThemeResult:
        """离线生成配色

        Args:
            prompt: 用户提示词
            count: 颜色数量 3~6

        Returns:
            ThemeResult: 生成结果
        """
        started = time.perf_counter()
        count = max(3, min(6, int(count)))
        text = (prompt or '').strip()

        explicit = self._extract_explicit_colors(text)
        if explicit:
            colors = self._expand_from_seed(explicit, count)
            theme_name = '自定义色组'
            description = (
                f"提示词中包含 {len(explicit)} 个指定颜色，已以其为锚点扩展为 {count} 色："
                f"保留原色并按明度、彩度阶梯补齐，保证既有识别度又能直接用于界面排版。"
            )
            return ThemeResult(
                prompt=text, theme_name=theme_name, description=description,
                colors=colors, scheme='custom',
                elapsed_ms=(time.perf_counter() - started) * 1000
            )

        moods = self._match_moods(text)
        primary = moods[0] if moods else self._default_mood(text)

        hue = primary.hue
        saturation = primary.saturation
        value = primary.value
        scheme = primary.scheme

        # 明暗倾向修正
        if any(word in text.lower() for word in DARK_WORDS):
            value = max(26, value - 26)
        if any(word in text.lower() for word in LIGHT_WORDS):
            value = min(96, value + 12)

        seed = int(hashlib.md5(text.encode('utf-8')).hexdigest()[:8], 16)
        colors = self._build_colors(hue, saturation, value, scheme, count, seed)

        theme_name = primary.name
        if len(moods) > 1:
            suffix = moods[1].name if len(moods[1].name) <= 4 else moods[1].name[:3]
            theme_name = f"{moods[0].name}·{suffix}"

        description = self._build_description(text, theme_name, primary, colors, scheme)
        return ThemeResult(
            prompt=text, theme_name=theme_name, description=description,
            colors=colors, scheme=scheme,
            elapsed_ms=(time.perf_counter() - started) * 1000
        )

    # ==================== 解析 ====================
    @staticmethod
    def _extract_explicit_colors(text: str) -> list[tuple[int, int, int]]:
        """抽取提示词中写明的十六进制颜色

        Args:
            text: 提示词

        Returns:
            list[tuple[int, int, int]]: RGB 列表（最多 4 个）
        """
        colors: list[tuple[int, int, int]] = []
        for match in HEX_TOKEN.finditer(text):
            six, three = match.group(1), match.group(2)
            hex_value = six or ''.join(ch * 2 for ch in three)
            rgb = (int(hex_value[0:2], 16), int(hex_value[2:4], 16), int(hex_value[4:6], 16))
            if rgb not in colors:
                colors.append(rgb)
            if len(colors) >= 4:
                break
        return colors

    def _match_moods(self, text: str) -> list[MoodEntry]:
        """按关键词命中度排序语义条目

        命中越长、命中次数越多得分越高；同分时保持词库顺序（常用语义靠前）。

        Args:
            text: 提示词

        Returns:
            list[MoodEntry]: 得分降序的条目（最多 3 条）
        """
        lowered = text.lower()
        scored: list[tuple[float, int, MoodEntry]] = []
        for order, entry in enumerate(MOOD_LIBRARY):
            score = 0.0
            for keyword in entry.keywords:
                key = keyword.lower()
                if key and key in lowered:
                    score += len(key) * (2 if len(key) >= 2 else 1)
            if score > 0:
                scored.append((score, -order, entry))

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [entry for _score, _order, entry in scored[:3]]

    def _default_mood(self, text: str) -> MoodEntry:
        """词库未命中时的兜底语义

        先看是否直接写了颜色词，否则按"中性清爽"处理。

        Args:
            text: 提示词

        Returns:
            MoodEntry: 兜底语义
        """
        lowered = text.lower()
        for word, hue in DIRECT_HUE_WORDS.items():
            if word in lowered:
                return MoodEntry(('',), f"{hue_name(hue)}主题", hue, 52, 78, 'analogous', '通用设计场景')
        return MoodEntry(('',), '中性清爽', 208, 34, 82, 'analogous', '通用设计场景')

    # ==================== 生成 ====================
    @staticmethod
    def _build_colors(
        hue: float,
        saturation: float,
        value: float,
        scheme: str,
        count: int,
        seed: int
    ) -> list[tuple[int, int, int]]:
        """按配色类型展开成色卡

        结构固定为五个角色，多退少补：

        - 主色：基准色相与饱和度，承担视觉重心；
        - 辅助色：主色相邻色相，明度略高；
        - 点缀色：按配色类型取对比色相，饱和度最高；
        - 深色：主色降明度，用于文字/背景；
        - 浅色：主色低饱和高明度，用于留白与分区。

        Args:
            hue: 基准色相
            saturation: 基准饱和度
            value: 基准明度
            scheme: 配色类型
            count: 期望颜色数
            seed: 随机种子（影响微小的明度抖动）

        Returns:
            list[tuple[int, int, int]]: RGB 列表
        """
        # 用种子做 ±4° 的细微抖动，让同一语义的不同提示词略有差异
        jitter = ((seed % 9) - 4) * 0.8
        base_hue = (hue + jitter) % 360

        # 点缀色按配色类型取对比色相；单色方案改用明度差拉开层次
        if scheme == 'monochromatic':
            accent_hue, accent_v, accent_s = base_hue, max(18.0, value * 0.60), saturation
        else:
            accent_offset = {
                'analogous': 34.0,
                'complementary': 180.0,
                'split_complementary': 150.0,
                'triadic': 120.0,
            }.get(scheme, 32.0)
            accent_hue, accent_v, accent_s = base_hue + accent_offset, value, saturation

        # 角色化配色：主色 → 深色 → 浅色 → 辅助 → 点缀
        # 深色与浅色优先占位：一组可用配色必须有明暗两端，否则文字与底色无从取舍
        roles = [
            (base_hue, saturation, value),
            (base_hue, max(14.0, saturation * 0.55), max(14.0, value * 0.30)),
            (base_hue, max(6.0, saturation * 0.10), 96.0),
            (base_hue + 16, max(18.0, saturation - 16), min(96.0, value + 10)),
            (accent_hue, min(94.0, accent_s + 6), accent_v),
        ]

        colors: list[tuple[int, int, int]] = []
        for h, s, v in roles[:count]:
            r, g, b = hsb_to_rgb(h % 360, min(100.0, max(0.0, s)), min(100.0, max(0.0, v)))
            rgb = (int(r), int(g), int(b))
            if all(sum(abs(a - b2) for a, b2 in zip(rgb, existing)) > MIN_COLOR_DISTANCE
                   for existing in colors):
                colors.append(rgb)

        # 去重后数量可能不足，用相邻明度补齐
        attempt = 0
        while len(colors) < count and attempt < 16:
            step = (attempt + 1) * 9
            h = (base_hue + (18 if attempt % 2 else -18)) % 360
            s = max(10.0, min(100.0, saturation - attempt * 4))
            v = max(14.0, min(97.0, value + (step if attempt % 3 else -step)))
            r, g, b = hsb_to_rgb(h, s, v)
            rgb = (int(r), int(g), int(b))
            if all(sum(abs(a - b2) for a, b2 in zip(rgb, existing)) > MIN_COLOR_DISTANCE
                   for existing in colors):
                colors.append(rgb)
            attempt += 1

        # 极端情况仍不足则直接补明度阶梯，保证数量与视觉差异
        ladder = 8
        while len(colors) < count and ladder <= 90:
            r, g, b = hsb_to_rgb(base_hue, max(10.0, saturation * 0.8), float(ladder))
            colors.append((int(r), int(g), int(b)))
            ladder += 16

        return colors[:count]

    @staticmethod
    def _expand_from_seed(seeds: list[tuple[int, int, int]], count: int) -> list[tuple[int, int, int]]:
        """以用户指定的颜色为锚点补齐色卡

        Args:
            seeds: 锚点颜色
            count: 目标数量

        Returns:
            list[tuple[int, int, int]]: 补齐后的颜色
        """
        colors = list(seeds[:count])
        # 明度阶梯：同色相上依次取"更暗 → 更亮"的多个台阶，保证补齐后仍有层次
        ladders = [(0.62, 0.75), (1.20, 0.85), (0.42, 0.55), (1.34, 0.60),
                   (0.78, 1.00), (1.12, 0.35), (0.52, 0.30), (1.45, 0.18)]
        index = 0
        while len(colors) < count and index < 24:
            source = seeds[index % len(seeds)]
            value_factor, saturation_factor = ladders[index % len(ladders)]
            # 第二个锚点起轮换色相偏移，避免多条锚点时颜色扎堆
            hue_shift = 0.0 if index < len(ladders) else (index // len(ladders)) * 20.0

            h, s, v = rgb_to_hsb(*source)
            v2 = max(8.0, min(98.0, v * value_factor))
            s2 = max(4.0, min(100.0, s * saturation_factor))
            r2, g2, b2 = hsb_to_rgb((h + hue_shift) % 360, s2, v2)
            candidate = (int(r2), int(g2), int(b2))
            if all(sum(abs(a - b) for a, b in zip(candidate, existing)) > MIN_COLOR_DISTANCE
                   for existing in colors):
                colors.append(candidate)
            index += 1

        return colors[:count]

    @staticmethod
    def _build_description(
        prompt: str,
        theme_name: str,
        mood: MoodEntry,
        colors: list[tuple[int, int, int]],
        scheme: str
    ) -> str:
        """生成配色说明文字

        说明由"语义来源 + 色相说明 + 使用建议"三段组成，便于直接写进设计文档。

        Args:
            prompt: 提示词
            theme_name: 主题名
            mood: 命中的语义
            colors: 颜色列表
            scheme: 配色类型

        Returns:
            str: 说明文字
        """
        hsbs = [rgb_to_hsb(r, g, b) for r, g, b in colors]
        main_hue = hsbs[0][0] if hsbs else mood.hue
        light_count = sum(1 for _h, _s, v in hsbs if v >= 85)
        dark_count = sum(1 for _h, _s, v in hsbs if v <= 40)

        pieces = [
            f"依据提示词「{prompt}」解析出语义标签「{mood.name}」，"
            f"主色相落在{hue_name(main_hue)}区间，配色类型为{SCHEME_NAMES.get(scheme, '自定义')}。",
            f"整体明度{'偏高' if light_count >= 2 else '偏低' if dark_count >= 2 else '适中'}，"
            f"适合{mood.scene}等场景。"
        ]
        if len(colors) >= 3:
            pieces.append(
                f"建议以 {rgb_to_hex(*colors[0])} 作为主视觉色，"
                f"{rgb_to_hex(*colors[1])}、{rgb_to_hex(*colors[2])} 作为辅助与点缀，"
                f"{rgb_to_hex(*colors[-1])} 用于留白或分区，深浅搭配保证文字可读性。"
            )
        return ''.join(pieces)


# ==================== 在线生成器 ====================
class PromptThemeGenerator:
    """提示词 → 配色生成器（在线优先，离线兜底）"""

    def __init__(self, client=None) -> None:
        """初始化

        Args:
            client: :class:`adapter.AIClient` 实例；为空时在生成时按需创建
        """
        self._client = client
        self._local = LocalThemeEngine()

    @property
    def client(self):
        """延迟获取 AI 客户端"""
        if self._client is None:
            from adapter.ai_client import AIClient
            self._client = AIClient()
        return self._client

    def is_online(self) -> bool:
        """当前是否具备在线生成条件

        Returns:
            bool: 已配置 API 时为 True
        """
        try:
            return self.client.is_ready()
        except Exception as error:  # 配置读取异常不应影响界面
            logger.warning(f"检查 AI 配置失败: {error}")
            return False

    def build_messages(self, prompt: str, count: int) -> list[dict[str, str]]:
        """构造请求消息

        Args:
            prompt: 用户提示词
            count: 颜色数量

        Returns:
            list[dict[str, str]]: OpenAI 格式消息
        """
        system = (
            "你是一名资深配色设计师，擅长把文字描述转成可直接落地的配色方案。"
            f"请根据用户描述生成 {count} 个十六进制颜色，并且只输出 JSON，不要输出任何解释文字。"
            "JSON 结构为："
            '{"theme_name": "4~8字的中文主题名", '
            '"description": "80字以内的配色说明，指出主色、辅助色、点缀色与适用场景", '
            '"colors": ["#RRGGBB", "..."]}。'
            f"要求：colors 恰好 {count} 个；颜色之间要有明度与彩度层次；"
            "至少包含一个深色（明度低于 40%）和一个浅色（明度高于 85%）；"
            "避免出现两个几乎相同的颜色。"
        )
        user = f"提示词：{prompt}\n颜色数量：{count}"
        return [
            {'role': 'system', 'content': system},
            {'role': 'user', 'content': user},
        ]

    def generate(self, prompt: str, count: int = 5, prefer_online: bool = True) -> ThemeResult:
        """生成配色

        Args:
            prompt: 用户提示词
            count: 颜色数量 3~6
            prefer_online: 是否优先使用大模型

        Returns:
            ThemeResult: 生成结果（失败时自动降级为离线结果，并带上 fallback_reason）
        """
        count = max(3, min(6, int(count)))
        text = (prompt or '').strip()
        started = time.perf_counter()

        if prefer_online and self.is_online():
            try:
                return self._generate_online(text, count, started)
            except Exception as error:  # 任何在线异常都降级，保证有结果
                logger.warning(f"在线配色生成失败，降级为本地规则: {error}")
                result = self._local.generate(text, count)
                result.source = 'offline'
                result.fallback_reason = str(error)
                result.elapsed_ms = (time.perf_counter() - started) * 1000
                return result

        result = self._local.generate(text, count)
        result.elapsed_ms = (time.perf_counter() - started) * 1000
        if not result.fallback_reason and prefer_online:
            result.fallback_reason = '未配置 AI 接口，使用本地色彩规则生成'
        return result

    def _generate_online(self, prompt: str, count: int, started: float) -> ThemeResult:
        """走大模型生成

        Args:
            prompt: 提示词
            count: 颜色数量
            started: 起始时间戳

        Returns:
            ThemeResult: 在线结果
        """
        from adapter.response_parser import hex_to_rgb, parse_theme

        raw = self.client.request_chat(self.build_messages(prompt, count), json_mode=True)
        parsed = parse_theme(raw, expected_count=count)

        colors = [hex_to_rgb(value) for value in parsed['colors']]
        colors = self._pad_colors(colors, count)

        return ThemeResult(
            prompt=prompt,
            theme_name=parsed['name'],
            description=parsed['description'],
            colors=colors,
            scheme=self._infer_scheme(colors),
            source='ai',
            elapsed_ms=(time.perf_counter() - started) * 1000
        )

    @staticmethod
    def _pad_colors(colors: list[tuple[int, int, int]], count: int) -> list[tuple[int, int, int]]:
        """校验并补齐模型返回的颜色

        Args:
            colors: 模型给出的颜色
            count: 目标数量

        Returns:
            list[tuple[int, int, int]]: 数量与去重都处理过的颜色
        """
        unique: list[tuple[int, int, int]] = []
        for color in colors:
            rgb = tuple(max(0, min(255, int(v))) for v in color[:3])
            if all(sum(abs(a - b) for a, b in zip(rgb, other)) > 8 for other in unique):
                unique.append(rgb)

        if len(unique) >= count:
            return unique[:count]

        return LocalThemeEngine._expand_from_seed(unique, count)

    @staticmethod
    def _infer_scheme(colors: list[tuple[int, int, int]]) -> str:
        """粗判配色类型（仅用于界面标签展示）

        Args:
            colors: 颜色列表

        Returns:
            str: 配色类型键
        """
        if len(colors) < 2:
            return 'monochromatic'
        hues = [rgb_to_hsb(r, g, b)[0] for r, g, b in colors]
        spread = 0.0
        for index, hue in enumerate(hues):
            for other in hues[index + 1:]:
                diff = abs(hue - other) % 360
                spread = max(spread, min(diff, 360 - diff))
        if spread <= 18:
            return 'monochromatic'
        if spread <= 60:
            return 'analogous'
        if 150 <= spread <= 210:
            return 'complementary'
        if 100 <= spread < 150:
            return 'triadic'
        return 'split_complementary'


def circular_mean_hue(hues: list[float], weights: list[float] | None = None) -> float:
    """色相环上的加权平均（避免 0°/360° 断裂）

    Args:
        hues: 色相列表
        weights: 权重列表，为空时等权

    Returns:
        float: 平均色相 0~360
    """
    if not hues:
        return 0.0
    weights = weights or [1.0] * len(hues)
    x = sum(math.cos(math.radians(h)) * w for h, w in zip(hues, weights))
    y = sum(math.sin(math.radians(h)) * w for h, w in zip(hues, weights))
    angle = math.degrees(math.atan2(y, x))
    return angle % 360.0
