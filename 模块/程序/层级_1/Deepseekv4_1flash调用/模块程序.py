"""Deepseekv4.1flash调用模块。

默认使用 DeepSeek-V4.1-Flash（API 模型名 ``deepseek-flash``）。
模块对外暴露 ``call_LLM``、``Prompt_stitching`` 和 ``get_token_usage``
三个可调用函数。
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

__all__ = ["call_LLM", "Prompt_stitching", "get_token_usage"]

_BASE_CONFIG_PATH = Path(__file__).with_name("基础配置.json")
_PRIORITY_CONFIG_PATH = Path(__file__).with_name("优先配置.json")
_TIMEOUT_SECONDS = 120
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".gif", ".webp"}
_MARKDOWN_SUFFIXES = {".md", ".markdown"}


def call_LLM(
    prompt: str | list[dict[str, Any]],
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
        prompt: 必填提示词。可以是字符串，也可以是包含 text 和 image_url
            内容块的列表，后者通常由 ``Prompt_stitching`` 生成。
        api_url: API 基础地址，不包含 /responses 或 /chat/completions；
            具体端点由 api_protocol 在程序内部拼接。默认读取配置文件。
        api_protocol: API 协议，支持 ``openai-responses`` 和
            ``openai-chat-completions``；默认读取配置文件。
        api_key: API Key；默认读取优先配置，优先配置不存在时读取基础配置。
        model: 模型名；默认读取配置文件。
        reasoning_effort: 推理等级，例如 ``low``、``medium``、``high``；
            默认读取配置文件。
        image_detail: 图像细节等级，例如 ``auto``、``low``、``high``；
            默认读取配置文件。该值用于结构化提示词中的图像内容块。
        json_mode: 是否启用 JSON 模式；默认读取配置文件。启用后会要求 API
            以 JSON 对象格式返回内容。函数会把模型输出的 JSON 文本解析成
            字典，并放回响应中对应的文本字段。

    Returns:
        API 返回的完整响应体。API 响应体是 JSON 时解析为 Python 对象，
        非 JSON 时返回原始文本。启用 JSON 模式时，模型输出的 JSON 文本会
        被替换为解析后的字典。

    Raises:
        ValueError: 输入参数或配置不合法，或 API 协议不受支持。
        RuntimeError: 配置文件读取失败或发生网络/API 错误。

    Authentication:
        API Key 默认读取配置文件的 ``api_key`` 字段。程序优先使用同目录下的
        ``优先配置.json``；该文件不存在时使用 ``基础配置.json``。配置为空且
        调用时未传入时，不发送 Authorization 请求头，便于连接无需鉴权的本地
        OpenAI 兼容服务。
    """
    if isinstance(prompt, str):
        if not prompt.strip():
            raise ValueError("prompt 必须是非空字符串")
    elif isinstance(prompt, list):
        if not prompt:
            raise ValueError("prompt 内容块列表不能为空")
        for index, part in enumerate(prompt):
            if not isinstance(part, dict):
                raise ValueError(f"prompt 第 {index} 个内容块必须是对象")
            part_type = part.get("type")
            if part_type == "text":
                if not isinstance(part.get("text"), str):
                    raise ValueError(f"prompt 第 {index} 个文本块缺少字符串 text")
            elif part_type == "image_url":
                image_value = part.get("image_url")
                if not isinstance(image_value, dict):
                    raise ValueError(
                        f"prompt 第 {index} 个图像块缺少 image_url 对象"
                    )
                if not isinstance(image_value.get("url"), str) or not image_value["url"]:
                    raise ValueError(
                        f"prompt 第 {index} 个图像块缺少非空 url"
                    )
                detail = image_value.get("detail")
                if detail is not None and not isinstance(detail, str):
                    raise ValueError(
                        f"prompt 第 {index} 个图像块的 detail 必须是字符串"
                    )
            else:
                raise ValueError(
                    f"prompt 第 {index} 个内容块类型不支持：{part_type!r}"
                )
    else:
        raise ValueError("prompt 必须是字符串或内容块列表")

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
        if isinstance(prompt, str):
            response_input: Any = prompt
        else:
            content_parts: list[dict[str, Any]] = []
            for part in prompt:
                if part["type"] == "text":
                    content_parts.append(
                        {"type": "input_text", "text": part["text"]}
                    )
                else:
                    image_value = part["image_url"]
                    content_parts.append({
                        "type": "input_image",
                        "image_url": image_value["url"],
                        "detail": image_value.get(
                            "detail", settings["image_detail"]
                        ),
                    })
            response_input = [{"role": "user", "content": content_parts}]
        payload = {
            "model": settings["model"].strip(),
            "input": response_input,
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
        result = json.loads(response_text)
    except json.JSONDecodeError:
        if settings["json_mode"]:
            raise RuntimeError("JSON 模式已开启，但 API 响应体不是合法 JSON")
        return response_text

    if not settings["json_mode"]:
        return result
    if not isinstance(result, dict):
        raise RuntimeError("JSON 模式已开启，但 API 响应体不是 JSON 对象")

    parsed_output = False

    choices = result.get("choices")
    if isinstance(choices, list):
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            message = choice.get("message")
            if not isinstance(message, dict):
                continue
            content = message.get("content")
            if isinstance(content, dict):
                parsed_output = True
            elif isinstance(content, str):
                try:
                    parsed_content = json.loads(content)
                except json.JSONDecodeError as exc:
                    raise RuntimeError(
                        "JSON 模式已开启，但模型输出无法解析为 JSON"
                    ) from exc
                if not isinstance(parsed_content, dict):
                    raise RuntimeError(
                        "JSON 模式已开启，但模型输出不是 JSON 对象"
                    )
                message["content"] = parsed_content
                parsed_output = True

    output = result.get("output")
    if isinstance(output, list):
        for item in output:
            if not isinstance(item, dict):
                continue
            content_parts = item.get("content")
            if not isinstance(content_parts, list):
                continue
            for part in content_parts:
                if not isinstance(part, dict):
                    continue
                if part.get("type") != "output_text":
                    continue
                part_text = part.get("text")
                if isinstance(part_text, dict):
                    parsed_output = True
                elif isinstance(part_text, str):
                    try:
                        parsed_text = json.loads(part_text)
                    except json.JSONDecodeError as exc:
                        raise RuntimeError(
                            "JSON 模式已开启，但模型输出无法解析为 JSON"
                        ) from exc
                    if not isinstance(parsed_text, dict):
                        raise RuntimeError(
                            "JSON 模式已开启，但模型输出不是 JSON 对象"
                        )
                    part["text"] = parsed_text
                    parsed_output = True

    output_text = result.get("output_text")
    if isinstance(output_text, dict):
        parsed_output = True
    elif isinstance(output_text, str):
        try:
            parsed_text = json.loads(output_text)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                "JSON 模式已开启，但模型输出无法解析为 JSON"
            ) from exc
        if not isinstance(parsed_text, dict):
            raise RuntimeError(
                "JSON 模式已开启，但模型输出不是 JSON 对象"
            )
        result["output_text"] = parsed_text
        parsed_output = True

    if not parsed_output:
        raise RuntimeError(
            "JSON 模式已开启，但 API 响应中未找到可解析的模型输出文本"
        )
    return result

def _detect_usage_protocol(result: dict[str, Any]) -> str:
    """根据完整响应结构判断 Chat Completions 或 Responses 协议。"""
    object_name = result.get("object")
    if object_name in {"chat.completion", "chat.completion.chunk"}:
        return "chat-completions"
    if object_name == "response":
        return "responses"
    if isinstance(result.get("choices"), list):
        return "chat-completions"
    if isinstance(result.get("output"), list):
        return "responses"
    raise ValueError("无法从响应结构判断调用协议")


def _non_negative_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} 必须是非负整数")
    return value


def _cached_tokens(usage: dict[str, Any]) -> int:
    detail_fields = (
        "prompt_tokens_details",
        "input_tokens_details",
    )
    for detail_field in detail_fields:
        detail = usage.get(detail_field)
        if isinstance(detail, dict) and "cached_tokens" in detail:
            return _non_negative_int(
                detail["cached_tokens"],
                f"usage.{detail_field}.cached_tokens",
            )
    for field in ("prompt_cache_hit_tokens", "cached_tokens"):
        if field in usage:
            return _non_negative_int(usage[field], f"usage.{field}")
    return 0


def get_token_usage(result: dict[str, Any]) -> dict[str, int | float]:
    """从完整 LLM 响应中提取输入、输出 token 和缓存命中率。

    Args:
        result: ``call_LLM`` 返回的完整响应体。函数会自动识别
            Chat Completions 和 Responses 两种 usage 结构。

    Returns:
        包含三个字段的字典：

        - ``输入token``：输入 token 总数，包含缓存命中的 token。
        - ``输出token``：模型输出的 token 总数。
        - ``缓存命中率``：缓存命中 token 数 / 输入 token 数 × 100，
          以百分数形式返回并保留一位小数，范围 ``[0, 100]``；
          输入 token 为 0 时返回 ``0.0``。

    Raises:
        ValueError: 响应不是完整对象、协议无法判断、usage 缺失，或字段
            不是合法的非负整数。
    """
    if not isinstance(result, dict):
        raise ValueError("result 必须是 LLM 返回的完整 JSON 对象")

    protocol = _detect_usage_protocol(result)
    usage = result.get("usage")
    if not isinstance(usage, dict):
        raise ValueError("响应缺少 usage 对象")

    if protocol == "chat-completions":
        input_tokens = _non_negative_int(
            usage.get("prompt_tokens"),
            "usage.prompt_tokens",
        )
        output_tokens = _non_negative_int(
            usage.get("completion_tokens"),
            "usage.completion_tokens",
        )
    else:
        input_tokens = _non_negative_int(
            usage.get("input_tokens"),
            "usage.input_tokens",
        )
        output_tokens = _non_negative_int(
            usage.get("output_tokens"),
            "usage.output_tokens",
        )

    cached_tokens = _cached_tokens(usage)
    if cached_tokens > input_tokens:
        raise ValueError("缓存命中的 token 数不能大于输入 token 数")

    cache_hit_rate = (
        round(cached_tokens / input_tokens * 100, 1) if input_tokens else 0.0
    )
    return {
        "输入token": input_tokens,
        "输出token": output_tokens,
        "缓存命中率": cache_hit_rate,
    }


def _detect_image_mime(data: bytes) -> str:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    raise ValueError("不支持的图片格式；仅支持 JPEG、PNG、GIF、WebP")


def _load_image_detail() -> str:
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
    image_detail = config.get("image_detail")
    if not isinstance(image_detail, str) or not image_detail.strip():
        raise ValueError("image_detail 必须是非空字符串")
    return image_detail.strip()


def Prompt_stitching(items: list[Any]) -> list[dict[str, Any]]:
    """按顺序拼接文本、Markdown 文件和图片，生成可交给 call_LLM 的提示词。

    Args:
        items: 有序列表。元素可以是：
            - 普通字符串：作为文本内容；
            - Markdown 文件路径：读取文件内容并作为文本内容；
            - 图片文件路径：读取图片并转换成 image_url 内容块；
            - pathlib.Path 对象：按文件后缀识别为 Markdown 或图片。

    Returns:
        结构化提示词内容块列表。文本块使用 type=text，图片块使用
        type=image_url；相邻文本块之间会自动插入换行。

    Raises:
        TypeError: 列表元素类型不支持。
        ValueError: 列表为空、图片格式不支持或文件类型不支持。
        FileNotFoundError: 明确的图片或 Markdown 文件路径不存在。
        RuntimeError: 读取配置失败。
    """
    if not isinstance(items, list):
        raise TypeError("items 必须是列表")
    if not items:
        raise ValueError("items 不能为空列表")

    parts: list[dict[str, Any]] = []
    text_buffer: list[str] = []
    image_detail: str | None = None

    for index, item in enumerate(items):
        if isinstance(item, Path):
            path = item.expanduser()
            suffix = path.suffix.lower()
            explicit_path = True
        elif isinstance(item, str):
            candidate = Path(item).expanduser()
            suffix = candidate.suffix.lower()
            explicit_path = suffix in _IMAGE_SUFFIXES or suffix in _MARKDOWN_SUFFIXES
            if explicit_path:
                path = candidate
            elif candidate.is_file():
                raise ValueError(f"第 {index} 项文件类型不支持：{candidate.suffix!r}")
            else:
                text_buffer.append(item)
                continue
        else:
            raise TypeError(
                f"第 {index} 项类型不支持：{type(item).__name__}；"
                "仅支持字符串、Markdown 路径、图片路径或 Path"
            )

        if not path.is_file():
            raise FileNotFoundError(f"第 {index} 项文件不存在：{path}")

        if suffix in _MARKDOWN_SUFFIXES:
            try:
                text_buffer.append(path.read_text(encoding="utf-8-sig"))
            except UnicodeDecodeError as exc:
                raise ValueError(f"Markdown 文件不是 UTF-8 编码：{path}") from exc
            continue

        if suffix in _IMAGE_SUFFIXES:
            if text_buffer:
                parts.append({"type": "text", "text": "\n".join(text_buffer)})
                text_buffer.clear()
            image_data = path.read_bytes()
            mime = _detect_image_mime(image_data)
            if image_detail is None:
                image_detail = _load_image_detail()
            encoded = base64.b64encode(image_data).decode("ascii")
            parts.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:{mime};base64,{encoded}",
                    "detail": image_detail,
                },
            })
            continue

        raise ValueError(f"第 {index} 项文件类型不支持：{path.suffix!r}")

    if text_buffer:
        parts.append({"type": "text", "text": "\n".join(text_buffer)})
    if not parts:
        raise ValueError("没有生成任何提示词内容")
    return parts
