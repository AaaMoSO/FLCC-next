"""ASR 调用模块。

公开函数 ``transcribe_audio`` 接收一个本地音频文件，调用 DeepSeek 云端
语音识别接口并返回转写文本。
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import requests
import soundfile as sf

__all__ = ["transcribe_audio"]

_MODULE_DIR = Path(__file__).resolve().parent
_BASE_CONFIG_PATH = _MODULE_DIR / "基础配置.json"
_PRIORITY_CONFIG_PATH = _MODULE_DIR / "优先配置.json"

_MAX_FILE_BYTES = 8 * 1024 * 1024
_MAX_DURATION_SECONDS = 120.0
_WAV_SAMPLE_RATES = {
    8000,
    16000,
    22050,
    24000,
    32000,
    44100,
    48000,
}
_RETRY_STATUS_CODES = {429, 503, 504}


class _ASRError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _fail(code: str, message: str) -> dict[str, Any]:
    return {
        "ok": False,
        "data": {},
        "error": {"code": code, "message": message},
    }


def _ok(data: dict[str, Any]) -> dict[str, Any]:
    return {"ok": True, "data": data, "error": None}


def _load_config() -> dict[str, Any]:
    config_path = (
        _PRIORITY_CONFIG_PATH
        if _PRIORITY_CONFIG_PATH.exists()
        else _BASE_CONFIG_PATH
    )
    try:
        with config_path.open("r", encoding="utf-8-sig") as config_file:
            config = json.load(config_file)
    except (OSError, json.JSONDecodeError) as exc:
        raise _ASRError(
            "asr/config-error",
            f"无法读取 ASR 调用配置：{config_path}",
        ) from exc

    if not isinstance(config, dict):
        raise _ASRError("asr/invalid-config", "配置根节点必须是 JSON 对象")

    api_url = config.get("api_url")
    if not isinstance(api_url, str) or not api_url.strip():
        raise _ASRError("asr/invalid-config", "api_url 必须是非空字符串")

    api_key = config.get("api_key", "")
    if not isinstance(api_key, str):
        raise _ASRError("asr/invalid-config", "api_key 必须是字符串")

    connect_timeout_seconds = config.get("connect_timeout_seconds")
    if (
        isinstance(connect_timeout_seconds, bool)
        or not isinstance(connect_timeout_seconds, (int, float))
        or connect_timeout_seconds <= 0
    ):
        raise _ASRError(
            "asr/invalid-config",
            "connect_timeout_seconds 必须是大于 0 的数字",
        )

    read_timeout_seconds = config.get("read_timeout_seconds")
    if (
        isinstance(read_timeout_seconds, bool)
        or not isinstance(read_timeout_seconds, (int, float))
        or read_timeout_seconds <= 0
    ):
        raise _ASRError(
            "asr/invalid-config",
            "read_timeout_seconds 必须是大于 0 的数字",
        )

    max_attempts = config.get("max_attempts")
    if (
        isinstance(max_attempts, bool)
        or not isinstance(max_attempts, int)
        or max_attempts < 1
    ):
        raise _ASRError("asr/invalid-config", "max_attempts 必须是大于等于 1 的整数")

    retry_delay_ms = config.get("retry_delay_ms")
    if (
        isinstance(retry_delay_ms, bool)
        or not isinstance(retry_delay_ms, int)
        or retry_delay_ms < 0
    ):
        raise _ASRError(
            "asr/invalid-config",
            "retry_delay_ms 必须是大于等于 0 的整数",
        )

    return {
        "api_url": api_url.strip(),
        "api_key": api_key.strip(),
        "connect_timeout_seconds": float(connect_timeout_seconds),
        "read_timeout_seconds": float(read_timeout_seconds),
        "max_attempts": max_attempts,
        "retry_delay_ms": retry_delay_ms,
    }


def _validate_audio(audio_path: str | Path) -> tuple[Path, str]:
    path = Path(audio_path).expanduser()
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    if not path.is_file():
        raise _ASRError("asr/file-not-found", f"音频文件不存在：{path}")

    try:
        file_size = path.stat().st_size
    except OSError as exc:
        raise _ASRError("asr/file-error", f"无法读取音频文件信息：{path}") from exc
    if file_size <= 0:
        raise _ASRError("asr/empty-file", f"音频文件为空：{path}")
    if file_size > _MAX_FILE_BYTES:
        raise _ASRError(
            "asr/file-too-large",
            f"音频文件超过 8 MiB 限制：{file_size} bytes",
        )

    try:
        info = sf.info(path)
    except Exception as exc:
        raise _ASRError(
            "asr/invalid-audio",
            f"无法识别音频格式：{type(exc).__name__}: {exc}",
        ) from exc

    format_name = str(info.format).upper()
    subtype = str(info.subtype).upper()
    if format_name == "WAV":
        if subtype != "PCM_16":
            raise _ASRError(
                "asr/invalid-audio",
                f"WAV 必须是 16 位 PCM，当前为：{subtype}",
            )
        if int(info.samplerate) not in _WAV_SAMPLE_RATES:
            raise _ASRError(
                "asr/invalid-audio",
                f"WAV 采样率不支持：{info.samplerate}",
            )
        mime_type = "audio/wav"
    elif format_name == "OGG" and subtype == "OPUS":
        mime_type = "audio/ogg"
    else:
        raise _ASRError(
            "asr/invalid-audio",
            "只支持 16 位 PCM WAV 或 Ogg Opus 音频",
        )

    if int(info.channels) not in {1, 2}:
        raise _ASRError(
            "asr/invalid-audio",
            f"音频声道数必须是单声道或双声道，当前为：{info.channels}",
        )
    if not info.duration or float(info.duration) > _MAX_DURATION_SECONDS:
        raise _ASRError(
            "asr/audio-too-long",
            f"音频时长必须大于 0 且不超过 120 秒，当前为：{info.duration}",
        )
    return path, mime_type


def _http_error_code(status_code: int) -> str:
    return {
        400: "asr/invalid-audio",
        408: "asr/upload-timeout",
        413: "asr/file-too-large",
        429: "asr/rate-limited",
        503: "asr/service-busy",
        504: "asr/recognition-timeout",
    }.get(status_code, "asr/http-error")


def _parse_success(response: requests.Response) -> dict[str, Any]:
    try:
        payload = response.json()
    except ValueError as exc:
        raise _ASRError("asr/invalid-response", "ASR 响应不是合法 JSON") from exc
    if not isinstance(payload, dict):
        raise _ASRError("asr/invalid-response", "ASR 响应根节点不是 JSON 对象")

    text = payload.get("text")
    if not isinstance(text, str):
        raise _ASRError("asr/invalid-response", "ASR 响应缺少字符串 text 字段")

    duration_ms = payload.get("duration_ms")
    if isinstance(duration_ms, bool) or not isinstance(duration_ms, (int, float)):
        raise _ASRError("asr/invalid-response", "ASR 响应缺少数字 duration_ms 字段")

    request_id = payload.get("request_id")
    if request_id is not None and not isinstance(request_id, str):
        raise _ASRError("asr/invalid-response", "ASR 响应 request_id 必须是字符串")

    return _ok({
        "text": text,
        "request_id": request_id,
        "duration_ms": int(duration_ms),
        "empty": text.strip() == "",
    })


def transcribe_audio(audio_path: str | Path) -> dict[str, Any]:
    """把本地音频文件转写为文字。

    Args:
        audio_path: 本地音频文件路径。支持 16 位 PCM WAV 或 Ogg Opus，
            文件大小不超过 8 MiB，时长不超过 120 秒。

    Returns:
        统一结果字典。成功时 ``data`` 包含 ``text``、``request_id``、
        ``duration_ms``、``empty`` 和 ``耗时毫秒``；失败时 ``ok=False``，
        ``error`` 包含 ``code`` 和 ``message``。

    Raises:
        不主动向调用方抛出预期网络或 API 错误，统一在返回值中表达。
    """
    started = time.perf_counter()
    try:
        config = _load_config()
        path, mime_type = _validate_audio(audio_path)
        if not config["api_key"]:
            return _fail("asr/missing-api-key", "ASR 调用 api_key 未配置")

        last_error: dict[str, Any] | None = None
        for attempt in range(1, config["max_attempts"] + 1):
            try:
                with path.open("rb") as audio_file:
                    response = requests.post(
                        config["api_url"],
                        headers={
                            "Accept": "application/json",
                            "Authorization": f"Bearer {config['api_key']}",
                        },
                        files={
                            "file": (path.name, audio_file, mime_type),
                        },
                        timeout=(
                            config["connect_timeout_seconds"],
                            config["read_timeout_seconds"],
                        ),
                    )
            except requests.RequestException as exc:
                last_error = {
                    "code": "asr/network-error",
                    "message": f"{type(exc).__name__}: {exc}",
                }
                if attempt < config["max_attempts"]:
                    time.sleep(
                        config["retry_delay_ms"] * attempt / 1000
                    )
                    continue
                return _fail(last_error["code"], last_error["message"])

            if response.status_code == 200:
                result = _parse_success(response)
                result["data"]["耗时毫秒"] = round(
                    (time.perf_counter() - started) * 1000,
                    1,
                )
                return result

            code = _http_error_code(response.status_code)
            body = response.text.strip().replace("\n", " ")[:500]
            last_error = {
                "code": code,
                "message": f"HTTP {response.status_code}: {body}",
            }
            if (
                response.status_code in _RETRY_STATUS_CODES
                and attempt < config["max_attempts"]
            ):
                time.sleep(config["retry_delay_ms"] * attempt / 1000)
                continue
            return _fail(last_error["code"], last_error["message"])

        if last_error is None:
            return _fail("asr/internal-error", "语音识别未产生结果")
        return _fail(last_error["code"], last_error["message"])
    except _ASRError as exc:
        return _fail(exc.code, exc.message)
    except Exception as exc:
        return _fail(
            "asr/internal-error",
            f"{type(exc).__name__}: {exc}",
        )
