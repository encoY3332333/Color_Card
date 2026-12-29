"""AI 接口配置存储

配置项（JSON）保存在用户配置目录下，与主程序配置分离，便于单独清理：

::

    {
      "base_url": "https://api.deepseek.com/v1",
      "api_key": "sk-xxxx",
      "model": "deepseek-chat",
      "timeout": 20,
      "temperature": 0.7
    }

设计说明
--------
1. 只支持 OpenAI 兼容协议（``/chat/completions``），国内外主流厂商均提供该入口；
2. API Key 以明文保存到本地文件，权限随用户目录，不写日志、不上传；
3. 未配置 Key 时所有功能自动走本地规则引擎，保证离线可用。
"""

from __future__ import annotations

# 标准库导入
import json
from dataclasses import asdict, dataclass
from pathlib import Path

# 项目模块导入
from core.app_mode import get_config_dir
from core.logger import get_logger

logger = get_logger("ai_settings")

# 配置文件名称
SETTINGS_FILE_NAME = 'ai_settings.json'

# 常见 OpenAI 兼容服务商（供界面下拉选择）
PROVIDER_PRESETS: list[dict[str, str]] = [
    {'name': 'DeepSeek 深度求索', 'base_url': 'https://api.deepseek.com/v1', 'model': 'deepseek-chat'},
    {'name': '阿里云百炼（通义千问）', 'base_url': 'https://dashscope.aliyuncs.com/compatible-mode/v1', 'model': 'qwen-plus'},
    {'name': '智谱 GLM', 'base_url': 'https://open.bigmodel.cn/api/paas/v4', 'model': 'glm-4-flash'},
    {'name': '月之暗面 Kimi', 'base_url': 'https://api.moonshot.cn/v1', 'model': 'moonshot-v1-8k'},
    {'name': 'OpenAI', 'base_url': 'https://api.openai.com/v1', 'model': 'gpt-4o-mini'},
    {'name': '本地 Ollama', 'base_url': 'http://127.0.0.1:11434/v1', 'model': 'qwen2.5:7b'},
]


@dataclass
class AISettings:
    """AI 接口配置

    Attributes:
        base_url: OpenAI 兼容接口根地址（不含 /chat/completions）
        api_key: 访问密钥
        model: 模型名称
        timeout: 单次请求超时（秒）
        temperature: 采样温度，配色生成建议 0.7 左右
    """

    base_url: str = ''
    api_key: str = ''
    model: str = ''
    timeout: int = 20
    temperature: float = 0.7

    def is_ready(self) -> bool:
        """判断配置是否可用（三项必填齐全）

        Returns:
            bool: 是否可以发起真实请求
        """
        return bool(self.base_url.strip() and self.api_key.strip() and self.model.strip())

    def chat_endpoint(self) -> str:
        """拼出 chat/completions 完整地址

        Returns:
            str: 请求地址；``base_url`` 已包含 /chat/completions 时原样返回
        """
        base = self.base_url.strip().rstrip('/')
        if base.endswith('/chat/completions'):
            return base
        return f"{base}/chat/completions"


def _settings_path() -> Path:
    """获取配置文件路径

    Returns:
        Path: ``<配置目录>/ai_settings.json``
    """
    return Path(get_config_dir()) / SETTINGS_FILE_NAME


def load_settings() -> AISettings:
    """读取配置，文件不存在或损坏时返回空配置

    Returns:
        AISettings: 配置对象
    """
    path = _settings_path()
    if not path.exists():
        return AISettings()

    try:
        with open(path, 'r', encoding='utf-8') as file:
            data = json.load(file)
    except (OSError, json.JSONDecodeError) as error:
        logger.warning(f"读取 AI 配置失败，使用默认值: {error}")
        return AISettings()

    if not isinstance(data, dict):
        return AISettings()

    return AISettings(
        base_url=str(data.get('base_url', '')).strip(),
        api_key=str(data.get('api_key', '')).strip(),
        model=str(data.get('model', '')).strip(),
        timeout=int(data.get('timeout', 20) or 20),
        temperature=float(data.get('temperature', 0.7) or 0.7),
    )


def save_settings(settings: AISettings) -> bool:
    """保存配置

    Args:
        settings: 配置对象

    Returns:
        bool: 是否保存成功
    """
    path = _settings_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as file:
            json.dump(asdict(settings), file, ensure_ascii=False, indent=2)
        logger.info(f"AI 配置已保存: {path}")
        return True
    except OSError as error:
        logger.error(f"保存 AI 配置失败: {error}", exc_info=True)
        return False
