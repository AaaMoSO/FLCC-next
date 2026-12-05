"""LLM 调用模块。

模块对外只暴露 ``call_LLM`` 一个可调用函数。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

__all__ = ["call_LLM"]

_BASE_CONFIG_PATH = Path(__file__).with_name("基础配置.json")
_PRIORITY_CONFIG_PATH = Path(__file__).with_name("优先配置.json")
_TIMEOUT_SECONDS = 120


def call_LLM(
    prompt: str,
    api_url: str | None = None,
    api_protocol: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    reasoning_effort: str | None = None,
    image_detail: str | None = None,
    json_mode: bool | None = None,
) -> Any:
    """调用 LLM，并返回 API 响应体的完整内容。

    Args:
        prompt: 必填提示词。
        api_url: API 基础地址，不包含 /responses 或 /chat/completions；
            具体端点由 api_protocol 在程序内部拼接。默认读取配置文件。
        api_protocol: API 协议，支持 ``openai-responses`` 和
            ``openai-chat-completions``；默认读取配置文件。
        api_key: API Key；默认读取优先配置，优先配置不存在时读取基础配置。
        model: 模型名；默认读取配置文件。
        reasoning_effort: 推理等级，例如 ``low``、``medium``、``high``；
            默认读取配置文件。
        image_detail: 图像细节等级，例如 ``auto``、``low``、``high``；
            默认读取配置文件。当前输入仅为纯文本，因此该字段暂不进入请求体，
            保留给后续多模态输入使用。
        json_mode: 是否启用 JSON 模式；默认读取配置文件。启用后会要求 API
            以 JSON 对象格式返回内容。

    Returns:
        API 返回的完整响应体。JSON 响应会解析为 Python 对象，非 JSON 响应
        则原样返回文本。

    Raises:
        ValueError: 输入参数或配置不合法，或 API 协议不受支持。
        RuntimeError: 配置文件读取失败或发生网络/API 错误。

    Authentication:
        API Key 默认读取配置文件的 ``api_key`` 字段。程序优先使用同目录下的
        ``优先配置.json``；该文件不存在时使用 ``基础配置.json``。配置为空且
        调用时未传入时，不发送 Authorization 请求头，便于连接无需鉴权的本地
        OpenAI 兼容服务。
    """
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt 必须是非空字符串")

    config_path = (
        _PRIORITY_CONFIG_PATH
        if _PRIORITY_CONFIG_PATH.exists()
        else _BASE_CONFIG_PATH
    )
    try:
        with config_path.open("r", encoding="utf-8-sig") as config_file:
            config = json.load(config_file)
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"无法读取配置文件：{config_path}") from exc

    if not isinstance(config, dict):
        raise ValueError("配置文件根节点必须是 JSON 对象")

    settings = {
        "api_url": api_url if api_url is not None else config.get("api_url"),
        "api_protocol": (
            api_protocol if api_protocol is not None else config.get("api_protocol")
        ),
        "api_key": api_key if api_key is not None else config.get("api_key"),
        "model": model if model is not None else config.get("model"),
        "reasoning_effort": (
            reasoning_effort
            if reasoning_effort is not None
            else config.get("reasoning_effort")
        ),
        "image_detail": (
            image_detail if image_detail is not None else config.get("image_detail")
        ),
        "json_mode": (
            json_mode if json_mode is not None else config.get("json_mode", False)
        ),
    }

    required_string_fields = (
        "api_url",
        "api_protocol",
        "model",
        "reasoning_effort",
        "image_detail",
    )
    missing_or_invalid = [
        key
        for key in required_string_fields
        if not isinstance(settings[key], str) or not settings[key].strip()
    ]
    if missing_or_invalid:
        raise ValueError(
            "以下配置缺失或不是非空字符串：" + ", ".join(missing_or_invalid)
        )
    if settings["api_key"] is not None and not isinstance(settings["api_key"], str):
        raise ValueError("api_key 必须是字符串")
    if not isinstance(settings["json_mode"], bool):
        raise ValueError("json_mode 必须是布尔值")

    normalized_protocol = (
        settings["api_protocol"].strip().lower().replace("_", "-")
    )
    if normalized_protocol in {"openai-responses", "responses"}:
        endpoint_path = "/responses"
        payload = {
            "model": settings["model"].strip(),
            "input": prompt,
            "reasoning": {"effort": settings["reasoning_effort"].strip()},
        }
        if settings["json_mode"]:
            payload["text"] = {"format": {"type": "json_object"}}
    elif normalized_protocol in {
        "openai-chat-completions",
        "openai-chat",
        "chat-completions",
    }:
        endpoint_path = "/chat/completions"
        payload = {
            "model": settings["model"].strip(),
            "messages": [{"role": "user", "content": prompt}],
            "reasoning_effort": settings["reasoning_effort"].strip(),
        }
        if settings["json_mode"]:
            payload["response_format"] = {"type": "json_object"}
    else:
        raise ValueError(
            "不支持的 api_protocol："
            f"{settings['api_protocol']!r}；请使用 openai-responses 或 "
            "openai-chat-completions"
        )

    base_url = settings["api_url"].strip().rstrip("/")
    protocol_suffixes = ("/responses", "/chat/completions")
    if base_url.endswith(protocol_suffixes):
        raise ValueError(
            "api_url 应只填写 API 基础地址，不要包含 /responses 或 "
            "/chat/completions；协议端点会根据 api_protocol 自动拼接"
        )
    request_url = base_url + endpoint_path

    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json; charset=utf-8",
        "User-Agent": "FLCC-next-LLM/1.0",
    }
    effective_api_key = settings["api_key"].strip() if settings["api_key"] else ""
    if effective_api_key:
        headers["Authorization"] = f"Bearer {effective_api_key}"

    request_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = Request(
        request_url,
        data=request_body,
        headers=headers,
        method="POST",
    )

    try:
        with urlopen(request, timeout=_TIMEOUT_SECONDS) as response:
            response_body = response.read()
    except HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"LLM API 返回 HTTP {exc.code}：{error_body}"
        ) from exc
    except URLError as exc:
        raise RuntimeError(f"无法连接 LLM API：{exc.reason}") from exc

    response_text = response_body.decode("utf-8")
    try:
        return json.loads(response_text)
    except json.JSONDecodeError:
        return response_text
