"""AI 适配层

把"大模型 HTTP 调用"与"业务逻辑"隔离开：

- :mod:`adapter.ai_client`      协议客户端，负责请求、超时、重试、错误归一化；
- :mod:`adapter.response_parser` 模型输出的容错解析（去掉 Markdown 代码块、提取 JSON）；
- :mod:`adapter.settings_store`  API 配置的读写（存放于用户配置目录，不入库）。

UI 与 core 只依赖本层的抽象接口，换模型供应商时不需要改动业务代码。
"""

from .ai_client import AIClient, AIClientError, AIConfigError
from .response_parser import ResponseParseError, extract_json, parse_comment, parse_theme
from .settings_store import AISettings, load_settings, save_settings

__all__ = [
    'AIClient',
    'AIClientError',
    'AIConfigError',
    'AISettings',
    'ResponseParseError',
    'extract_json',
    'load_settings',
    'parse_comment',
    'parse_theme',
    'save_settings',
]
