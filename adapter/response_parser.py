"""大模型输出容错解析

实际测试中大模型返回的 JSON 常见三种"脏数据"：

1. 用 Markdown 代码块包裹（`````json ... `````）；
2. 前后带解释文字（"好的，为你设计了如下配色：{...}"）；
3. 少写字段、颜色写成 ``rgb(..)`` 或缺少 ``#``。

本模块把上述情况统一收敛成结构化的 Python 字典，解析失败时抛出
:class:`ResponseParseError`，由上层决定是否降级到本地规则引擎。
"""

from __future__ import annotations

# 标准库导入
import json
import re

# 十六进制颜色匹配：兼容 #RRGGBB / RRGGBB / #RGB
HEX_PATTERN = re.compile(r'#?\b([0-9a-fA-F]{6})\b|#?\b([0-9a-fA-F]{3})\b')

# rgb(r, g, b) 写法
RGB_PATTERN = re.compile(r'rgb\(\s*(\d{1,3})\s*,\s*(\d{1,3})\s*,\s*(\d{1,3})\s*\)', re.IGNORECASE)


class ResponseParseError(ValueError):
    """模型输出无法解析为预期结构"""


def _strip_code_fence(text: str) -> str:
    """去掉 Markdown 代码块围栏

    Args:
        text: 原始文本

    Returns:
        str: 去掉围栏后的文本
    """
    cleaned = text.strip()
    if cleaned.startswith('```'):
        # 去掉首行 ```json / ```
        first_newline = cleaned.find('\n')
        if first_newline != -1:
            cleaned = cleaned[first_newline + 1:]
        # 去掉结尾 ```
        if cleaned.rstrip().endswith('```'):
            cleaned = cleaned.rstrip()[:-3]
    return cleaned.strip()


def extract_json(text: str) -> dict:
    """从任意文本中提取第一个 JSON 对象

    Args:
        text: 模型返回的原始文本

    Returns:
        dict: 解析出的字典

    Raises:
        ResponseParseError: 找不到可解析的 JSON 对象
    """
    if not text or not text.strip():
        raise ResponseParseError("模型返回内容为空")

    cleaned = _strip_code_fence(text)

    # 先尝试整体解析
    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass

    # 再扫描文本中的每个 '{'，用 raw_decode 尝试解析（可正确处理嵌套）
    decoder = json.JSONDecoder()
    for index, char in enumerate(cleaned):
        if char != '{':
            continue
        try:
            data, _end = decoder.raw_decode(cleaned[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            return data

    raise ResponseParseError("未在模型输出中找到合法 JSON")


def normalize_hex(value: str) -> str | None:
    """把各种写法的颜色规范成 ``#RRGGBB``

    Args:
        value: 输入字符串，如 ``#e86a33``、``e86a33``、``#E86``

    Returns:
        str | None: 规范化后的颜色，无法识别时返回 None
    """
    if not isinstance(value, str):
        return None

    # 先处理 rgb(r, g, b)：否则 "rgb(255, 107, 53)" 里的 "255" 会被误认成三位十六进制
    rgb_match = RGB_PATTERN.search(value)
    if rgb_match:
        r, g, b = (min(255, max(0, int(v))) for v in rgb_match.groups())
        return f"#{r:02X}{g:02X}{b:02X}"

    match = HEX_PATTERN.search(value)
    if match:
        six, three = match.group(1), match.group(2)
        if six:
            return f"#{six.upper()}"
        if three:
            return f"#{three[0] * 2}{three[1] * 2}{three[2] * 2}".upper()

    return None


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    """``#RRGGBB`` → RGB 三元组

    Args:
        hex_color: 规范化后的颜色

    Returns:
        tuple[int, int, int]: RGB
    """
    value = hex_color.lstrip('#')
    return (int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16))


def parse_theme(text: str, expected_count: int = 5) -> dict:
    """解析"提示词 → 配色"的模型输出

    容错的字段名：``theme_name/name/title``、``description/desc/explanation``、
    ``colors/palette/hex``。

    Args:
        text: 模型返回文本
        expected_count: 期望颜色数量（仅用于提示，不做强制截断）

    Returns:
        dict: ``{'name': str, 'description': str, 'colors': list[str]}``，
            颜色为 ``#RRGGBB`` 形式

    Raises:
        ResponseParseError: 关键字段缺失或颜色一个都解析不出来
    """
    data = extract_json(text)

    name = ''
    for key in ('theme_name', 'name', 'title', '主题名称', '主题'):
        if isinstance(data.get(key), str) and data[key].strip():
            name = data[key].strip()
            break

    description = ''
    for key in ('description', 'desc', 'explanation', 'reason', '说明', '描述'):
        if isinstance(data.get(key), str) and data[key].strip():
            description = data[key].strip()
            break

    raw_colors = None
    for key in ('colors', 'palette', 'hex', 'color_list', '配色'):
        if isinstance(data.get(key), list):
            raw_colors = data[key]
            break

    colors: list[str] = []
    if isinstance(raw_colors, list):
        for item in raw_colors:
            candidate = item
            if isinstance(item, dict):
                # 兼容 [{"hex": "#fff", "name": "主色"}, ...]
                candidate = item.get('hex') or item.get('color') or item.get('value') or ''
            normalized = normalize_hex(candidate) if isinstance(candidate, str) else None
            if normalized and normalized not in colors:
                colors.append(normalized)

    if not colors:
        raise ResponseParseError("模型输出中没有可识别的颜色值")

    if not name:
        name = f"AI 配色 {len(colors)} 色"

    if not description:
        description = f"模型依据提示词生成的 {len(colors)} 色配色方案。"

    return {
        'name': name,
        'description': description,
        'colors': colors[:max(expected_count, 3)],
    }


def parse_comment(text: str) -> str:
    """解析模型的纯文本点评（去掉代码块与多余标题）

    Args:
        text: 模型返回文本

    Returns:
        str: 清洗后的点评文本
    """
    if not text:
        return ''
    cleaned = _strip_code_fence(text)
    # 去掉行首的 Markdown 标题井号，保留缩进列表
    cleaned = re.sub(r'^#{1,6}\s*', '', cleaned, flags=re.MULTILINE)
    return cleaned.strip()
