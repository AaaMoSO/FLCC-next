"""hy-4 flash调用模块。

通过腾讯 TokenHub 的 OpenAI 兼容接口调用 ``hy4-flash``。
对外公开 ``call_hy4_flash``，直接返回完整的 API JSON 响应。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

__all__ = ["call_hy4_flash"]

_MODULE_DIR = Path(__file__).resolve().parent
_BASE_CONFIG_PATH = _MODULE_DIR / "基础配置.json"
_PRIORITY_CONFIG_PATH = _MODULE_DIR / "优先配置.json"


def _load_config() -> dict[str, Any]:
    """读取模块配置；存在优先配置时完整使用优先配置。"""
    config_path = (
        _PRIORITY_CONFIG_PATH
        if _PRIORITY_CONFIG_PATH.exists()
        else _BASE_CONFIG_PATH
    )
    try:
        with config_path.open("r", encoding="utf-8-sig") as config_file:
            config = json.load(config_file)
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"无法读取 hy-4 flash 配置文件：{config_path}") from exc

    if not isinstance(config, dict):
        raise ValueError("hy-4 flash 配置根节点必须是 JSON 对象")

    base_url = config.get("base_url")
    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("base_url 必须是非空字符串")

    api_key = config.get("api_key")
    if not isinstance(api_key, str) or not api_key.strip():
        raise ValueError("api_key 必须是非空字符串")

    model_name = config.get("model")
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model 必须是非空字符串")

    timeout_seconds = config.get("timeout_seconds", 120)
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or timeout_seconds <= 0
    ):
        raise ValueError("timeout_seconds 必须是大于 0 的数字")

    return {
        "base_url": base_url.strip(),
        "api_key": api_key.strip(),
        "model": model_name.strip(),
        "timeout_seconds": float(timeout_seconds),
    }


def call_hy4_flash(
    messages: list[dict[str, Any]],
    *,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    top_p: float | None = None,
    response_format: dict[str, Any] | None = None,
    timeout: float | None = None,
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """调用 hy4-flash，并返回 API 的完整 JSON 响应。

    Args:
        messages: OpenAI Chat Completions 格式的消息列表。
        model: 模型名；默认读取配置，当前为 ``hy4-flash``。
        temperature: 采样温度；为 None 时使用服务端默认值。
        max_tokens: 最大输出 token 数；为 None 时使用服务端默认值。
        top_p: 核采样参数；为 None 时使用服务端默认值。
        response_format: 响应格式，例如 ``{"type": "json_object"}``。
        timeout: 请求超时秒数；为 None 时读取配置。
        extra_body: 需要原样并入请求体的额外字段。

    Returns:
        API 返回的完整 JSON 对象，不额外包装 ``ok``、``data`` 或 ``error``。

    Raises:
        ValueError: 参数或配置不合法。
        RuntimeError: 网络错误、HTTP 错误或响应不是合法 JSON。
    """
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages 必须是非空消息列表")
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise ValueError(f"messages 第 {index} 项必须是对象")
        if not isinstance(message.get("role"), str) or not message["role"].strip():
            raise ValueError(f"messages 第 {index} 项缺少非空 role")
        if "content" not in message:
            raise ValueError(f"messages 第 {index} 项缺少 content")

    config = _load_config()
    model_name = model if model is not None else config["model"]
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model 必须是非空字符串")

    effective_timeout = timeout if timeout is not None else config["timeout_seconds"]
    if (
        isinstance(effective_timeout, bool)
        or not isinstance(effective_timeout, (int, float))
        or effective_timeout <= 0
    ):
        raise ValueError("timeout 必须是大于 0 的数字")

    payload: dict[str, Any] = {}
    if extra_body is not None:
        if not isinstance(extra_body, dict):
            raise ValueError("extra_body 必须是 JSON 对象")
        payload.update(extra_body)

    payload["model"] = model_name.strip()
    payload["messages"] = messages

    if temperature is not None:
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
            raise ValueError("temperature 必须是数字")
        payload["temperature"] = float(temperature)

    if max_tokens is not None:
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise ValueError("max_tokens 必须是大于等于 1 的整数")
        payload["max_tokens"] = max_tokens

    if top_p is not None:
        if isinstance(top_p, bool) or not isinstance(top_p, (int, float)):
            raise ValueError("top_p 必须是数字")
        payload["top_p"] = float(top_p)

    if response_format is not None:
        if not isinstance(response_format, dict):
            raise ValueError("response_format 必须是 JSON 对象")
        payload["response_format"] = response_format

    request_url = config["base_url"].rstrip("/") + "/chat/completions"
    request = Request(
        request_url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Accept": "application/json",
            "Authorization": f"Bearer {config['api_key']}",
            "Content-Type": "application/json; charset=utf-8",
            "User-Agent": "FLCC-next-hy4-flash/1.0",
        },
        method="POST",
    )

    try:
        with urlopen(request, timeout=float(effective_timeout)) as response:
            response_body = response.read()
    except HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"hy-4 flash API 返回 HTTP {exc.code}：{error_body}"
        ) from exc
    except URLError as exc:
        raise RuntimeError(f"无法连接 hy-4 flash API：{exc.reason}") from exc

    response_text = response_body.decode("utf-8")
    try:
        result = json.loads(response_text)
    except json.JSONDecodeError as exc:
        raise RuntimeError("hy-4 flash API 返回内容不是合法 JSON") from exc
    if not isinstance(result, dict):
        raise RuntimeError("hy-4 flash API 返回的 JSON 根节点必须是对象")
    return result
