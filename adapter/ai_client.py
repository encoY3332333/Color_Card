"""OpenAI 兼容大模型客户端（适配器）

统一封装 HTTP 细节，向上层提供"给一段对话，拿回一段文本"的最小接口：

- 超时：默认 20s，可通过配置调整；
- 重试：网络错误、429、5xx 最多重试 2 次，指数退避（1s、2s）；
- 错误归一化：区分"配置错误（不可重试）"与"临时故障（可重试）"；
- 线程安全：每个实例持有独立 ``requests.Session``，可在工作线程中使用。

下游业务只关心两种异常：
:class:`AIConfigError`（用户需要去设置里填 Key）与
:class:`AIClientError`（网络/服务问题，可提示稍后再试或自动降级）。
"""

from __future__ import annotations

# 标准库导入
import time

# 第三方库导入
import requests

# 项目模块导入
from core.logger import get_logger
from .settings_store import AISettings, load_settings

logger = get_logger("ai_client")

# 重试次数上限（不含首次请求）
MAX_RETRIES = 2

# 退避基数（秒），第 n 次重试等待 n * BACKOFF_BASE
BACKOFF_BASE = 1.0


class AIConfigError(RuntimeError):
    """AI 配置缺失或非法（用户需修改设置）"""


class AIClientError(RuntimeError):
    """AI 请求失败

    Attributes:
        retryable: 是否属于可重试的临时故障
        status_code: HTTP 状态码（无响应时为 None）
    """

    def __init__(self, message: str, retryable: bool = False, status_code: int | None = None):
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code


class AIClient:
    """大模型客户端

    使用示例::

        client = AIClient()
        if client.is_ready():
            reply = client.chat_text("给我一个 5 色配色方案")
    """

    def __init__(
        self,
        settings: AISettings | None = None,
        session: requests.Session | None = None
    ) -> None:
        """初始化客户端

        Args:
            settings: 配置对象，为空时从本地读取
            session: 复用的 requests 会话（便于测试注入）
        """
        self._settings = settings or load_settings()
        self._session = session or requests.Session()
        self._last_elapsed_ms: float = 0.0

    # ==================== 属性 ====================
    @property
    def settings(self) -> AISettings:
        """当前配置"""
        return self._settings

    @property
    def last_elapsed_ms(self) -> float:
        """最近一次请求耗时（毫秒）"""
        return self._last_elapsed_ms

    def is_ready(self) -> bool:
        """判断是否已配置好可用的接口

        Returns:
            bool: 三项必填齐全时为 True
        """
        return self._settings.is_ready()

    # ==================== 请求 ====================
    def request_chat(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        json_mode: bool = True,
        max_tokens: int = 1024
    ) -> str:
        """发送一轮对话请求

        Args:
            messages: OpenAI 格式的消息列表
            temperature: 采样温度，为空时使用配置值
            json_mode: 是否请求 JSON 输出（部分服务商不支持，失败会自动去掉该参数）
            max_tokens: 输出上限

        Returns:
            str: 模型回复正文

        Raises:
            AIConfigError: 配置缺失
            AIClientError: 请求失败
        """
        if not self.is_ready():
            raise AIConfigError("尚未配置 AI 接口，请在「AI 设置」中填写接口地址、密钥与模型名称")

        payload = {
            'model': self._settings.model,
            'messages': messages,
            'temperature': self._settings.temperature if temperature is None else temperature,
            'max_tokens': max_tokens,
            'stream': False,
        }
        if json_mode:
            payload['response_format'] = {'type': 'json_object'}

        headers = {
            'Authorization': f"Bearer {self._settings.api_key}",
            'Content-Type': 'application/json',
        }

        last_error: AIClientError | None = None
        for attempt in range(MAX_RETRIES + 1):
            started = time.perf_counter()
            try:
                response = self._session.post(
                    self._settings.chat_endpoint(),
                    headers=headers,
                    json=payload,
                    timeout=self._settings.timeout
                )
            except requests.Timeout as error:
                last_error = AIClientError(f"请求超时（{self._settings.timeout}s）", retryable=True)
                logger.warning(f"AI 请求超时，第 {attempt + 1} 次: {error}")
            except requests.RequestException as error:
                last_error = AIClientError(f"网络异常：{error}", retryable=True)
                logger.warning(f"AI 请求网络异常，第 {attempt + 1} 次: {error}")
            else:
                self._last_elapsed_ms = (time.perf_counter() - started) * 1000
                content = self._handle_response(response, payload)
                if content is not None:
                    return content
                # response_format 不被支持时，去掉该参数重试一次
                if 'response_format' in payload and response.status_code in (400, 422):
                    payload.pop('response_format', None)
                    json_mode = False
                    continue
                last_error = last_error or AIClientError("未获得有效回复", retryable=True)

            if attempt < MAX_RETRIES:
                time.sleep(BACKOFF_BASE * (attempt + 1))

        raise last_error or AIClientError("AI 请求失败")

    def _handle_response(self, response: requests.Response, payload: dict) -> str | None:
        """解析 HTTP 响应

        Args:
            response: requests 响应对象
            payload: 请求体（用于判断是否需要去掉 response_format）

        Returns:
            str | None: 回复正文；需要"去掉 json 参数后重试"时返回 None

        Raises:
            AIConfigError: 密钥无效
            AIClientError: 其他错误
        """
        status = response.status_code

        if status == 200:
            try:
                data = response.json()
            except ValueError as error:
                raise AIClientError(f"响应不是合法 JSON：{error}", retryable=True) from error

            choices = data.get('choices') or []
            if not choices:
                raise AIClientError("响应中没有 choices 字段", retryable=True)

            message = choices[0].get('message') or {}
            content = message.get('content')
            if isinstance(content, list):
                # 少数服务商返回分段内容
                content = ''.join(part.get('text', '') for part in content if isinstance(part, dict))
            if not content or not str(content).strip():
                raise AIClientError("模型返回内容为空", retryable=True)
            return str(content)

        detail = self._extract_error_message(response)

        if status in (401, 403):
            raise AIConfigError(f"密钥无效或无权限（HTTP {status}）：{detail}")
        if status == 404:
            raise AIConfigError(f"接口地址不存在（HTTP 404），请检查 Base URL 是否包含 /v1：{detail}")
        if status == 429:
            raise AIClientError(f"请求过于频繁（HTTP 429）：{detail}", retryable=True, status_code=status)
        if status in (400, 422) and 'response_format' in payload:
            logger.info("服务商不支持 response_format，去掉该参数后重试")
            return None
        if status >= 500:
            raise AIClientError(f"服务端错误（HTTP {status}）：{detail}", retryable=True, status_code=status)

        raise AIClientError(f"请求失败（HTTP {status}）：{detail}", status_code=status)

    @staticmethod
    def _extract_error_message(response: requests.Response) -> str:
        """尽量从错误响应里挖出可读信息

        Args:
            response: requests 响应

        Returns:
            str: 错误信息
        """
        try:
            data = response.json()
        except ValueError:
            return (response.text or '').strip()[:200]

        if isinstance(data, dict):
            error = data.get('error')
            if isinstance(error, dict):
                return str(error.get('message') or error)[:200]
            if isinstance(error, str):
                return error[:200]
            if data.get('message'):
                return str(data['message'])[:200]
        return (response.text or '').strip()[:200]

    # ==================== 便捷方法 ====================
    def chat_text(self, prompt: str, system: str | None = None, json_mode: bool = False) -> str:
        """单轮文本请求

        Args:
            prompt: 用户输入
            system: 系统提示词
            json_mode: 是否要求 JSON 输出

        Returns:
            str: 模型回复
        """
        messages: list[dict[str, str]] = []
        if system:
            messages.append({'role': 'system', 'content': system})
        messages.append({'role': 'user', 'content': prompt})
        return self.request_chat(messages, json_mode=json_mode)

    def test_connection(self) -> tuple[bool, str]:
        """测试连接可用性（用于设置界面的"测试连接"按钮）

        Returns:
            tuple[bool, str]: (是否成功, 提示信息)
        """
        try:
            reply = self.chat_text("只回复两个字：可用", system="你是接口连通性测试助手。", json_mode=False)
        except AIConfigError as error:
            return False, str(error)
        except AIClientError as error:
            return False, str(error)
        except Exception as error:  # 兜底，避免异常弹到界面线程
            logger.error(f"测试连接出现未预期异常: {error}", exc_info=True)
            return False, f"未知错误：{error}"

        elapsed = self._last_elapsed_ms
        return True, f"连接成功（{elapsed:.0f} ms）：{reply[:40]}"
