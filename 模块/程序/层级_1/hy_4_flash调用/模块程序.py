"""hy-4 flash调用模块。

通过腾讯 TokenHub 的 OpenAI 兼容接口调用 ``hy4-flash``。
配置字段与 ``Deepseekv4.1flash调用`` 模块保持一致。
对外公开 ``call_hy4_flash``，直接返回完整的 API JSON 响应。
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

__all__ = ["call_hy4_flash"]

_MODULE_DIR = Path(__file__).resolve().parent
_BASE_CONFIG_PATH = _MODULE_DIR / "基础配置.json"
_PRIORITY_CONFIG_PATH = _MODULE_DIR / "优先配置.json"
_TIMEOUT_SECONDS = 120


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

    required_string_fields = (
        "api_url",
        "api_protocol",
        "model",
        "reasoning_effort",
        "image_detail",
    )
    invalid_fields = [
        key
        for key in required_string_fields
        if not isinstance(config.get(key), str) or not config[key].strip()
    ]
    if invalid_fields:
        raise ValueError(
            "以下配置缺失或不是非空字符串：" + ", ".join(invalid_fields)
        )

    api_key = config.get("api_key", "")
    if not isinstance(api_key, str):
        raise ValueError("api_key 必须是字符串")

    json_mode = config.get("json_mode", False)
    if not isinstance(json_mode, bool):
        raise ValueError("json_mode 必须是布尔值")

    return {
        "api_url": config["api_url"].strip(),
        "api_protocol": config["api_protocol"].strip(),
        "api_key": api_key.strip(),
        "model": config["model"].strip(),
        "reasoning_effort": config["reasoning_effort"].strip(),
        "image_detail": config["image_detail"].strip(),
        "json_mode": json_mode,
    }


def _apply_image_detail(
    messages: list[dict[str, Any]],
    image_detail: str,
) -> list[dict[str, Any]]:
    """给未显式指定 detail 的图片内容块补充配置中的图像质量。"""
    prepared = copy.deepcopy(messages)
    for message in prepared:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict) or block.get("type") != "image_url":
                continue
            image_value = block.get("image_url")
            if isinstance(image_value, dict) and "detail" not in image_value:
                image_value["detail"] = image_detail
    return prepared


def _parse_json_content(result: dict[str, Any]) -> dict[str, Any]:
    """将 JSON 模式下模型返回的文本 content 解析为字典。"""
    choices = result.get("choices")
    if not isinstance(choices, list):
        raise RuntimeError("JSON 模式已开启，但 API 响应缺少 choices 数组")

    parsed_output = False
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        message = choice.get("message")
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, dict):
            parsed_output = True
            continue
        if not isinstance(content, str):
            continue
        try:
            parsed_content = json.loads(content)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                "JSON 模式已开启，但模型输出无法解析为 JSON"
            ) from exc
        if not isinstance(parsed_content, dict):
            raise RuntimeError("JSON 模式已开启，但模型输出不是 JSON 对象")
        message["content"] = parsed_content
        parsed_output = True

    if not parsed_output:
        raise RuntimeError("JSON 模式已开启，但响应中未找到可解析的模型输出内容")
    return result


def call_hy4_flash(
    messages: list[dict[str, Any]],
    *,
    api_url: str | None = None,
    api_protocol: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    reasoning_effort: str | None = None,
    image_detail: str | None = None,
    json_mode: bool | None = None,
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
        api_url: API 基础地址；默认读取配置。
        api_protocol: API 协议；当前支持 ``openai-chat-completions``。
        api_key: API Key；默认读取配置。
        model: 模型名；默认读取配置，当前为 ``hy4-flash``。
        reasoning_effort: 推理等级；配置默认 ``none``，用于关闭思考。
        image_detail: 图片细节等级；配置默认 ``high``。
        json_mode: 是否启用 JSON 模式；默认读取配置。
        temperature: 采样温度；为 None 时使用服务端默认值。
        max_tokens: 最大输出 token 数；为 None 时使用服务端默认值。
        top_p: 核采样参数；为 None 时使用服务端默认值。
        response_format: 响应格式；显式传入时优先于 json_mode。
        timeout: 请求超时秒数；为 None 时使用模块默认值 120 秒。
        extra_body: 需要原样并入请求体的额外字段。

    Returns:
        API 返回的完整 JSON 对象，不额外包装 ``ok``、``data`` 或 ``error``。
        JSON 模式开启时，``choices[*].message.content`` 会解析为字典。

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
    settings = {
        "api_url": api_url if api_url is not None else config["api_url"],
        "api_protocol": (
            api_protocol
            if api_protocol is not None
            else config["api_protocol"]
        ),
        "api_key": api_key if api_key is not None else config["api_key"],
        "model": model if model is not None else config["model"],
        "reasoning_effort": (
            reasoning_effort
            if reasoning_effort is not None
            else config["reasoning_effort"]
        ),
        "image_detail": (
            image_detail
            if image_detail is not None
            else config["image_detail"]
        ),
        "json_mode": (
            json_mode if json_mode is not None else config["json_mode"]
        ),
    }

    required_string_fields = (
        "api_url",
        "api_protocol",
        "model",
        "reasoning_effort",
        "image_detail",
    )
    invalid_fields = [
        key
        for key in required_string_fields
        if not isinstance(settings[key], str) or not settings[key].strip()
    ]
    if invalid_fields:
        raise ValueError(
            "以下参数缺失或不是非空字符串：" + ", ".join(invalid_fields)
        )
    if not isinstance(settings["api_key"], str):
        raise ValueError("api_key 必须是字符串")
    if not isinstance(settings["json_mode"], bool):
        raise ValueError("json_mode 必须是布尔值")

    normalized_protocol = (
        settings["api_protocol"].strip().lower().replace("_", "-")
    )
    if normalized_protocol not in {
        "openai-chat-completions",
        "openai-chat",
        "chat-completions",
    }:
        raise ValueError(
            "hy-4 flash 当前仅支持 openai-chat-completions 协议，"
            f"实际为：{settings['api_protocol']!r}"
        )

    effective_timeout = timeout if timeout is not None else _TIMEOUT_SECONDS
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

    prepared_messages = _apply_image_detail(
        messages,
        settings["image_detail"].strip(),
    )
    payload["model"] = settings["model"].strip()
    payload["messages"] = prepared_messages
    payload["reasoning_effort"] = settings["reasoning_effort"].strip()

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
    elif settings["json_mode"]:
        payload["response_format"] = {"type": "json_object"}

    base_url = settings["api_url"].strip().rstrip("/")
    protocol_suffixes = ("/responses", "/chat/completions")
    if base_url.endswith(protocol_suffixes):
        raise ValueError(
            "api_url 应只填写 API 基础地址，不要包含 /responses 或 "
            "/chat/completions；协议端点会自动拼接"
        )
    request_url = base_url + "/chat/completions"

    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json; charset=utf-8",
        "User-Agent": "FLCC-next-hy4-flash/1.0",
    }
    effective_api_key = settings["api_key"].strip()
    if effective_api_key:
        headers["Authorization"] = f"Bearer {effective_api_key}"

    request = Request(
        request_url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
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
    if settings["json_mode"]:
        return _parse_json_content(result)
    return result
