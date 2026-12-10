"""ASR 调用模块。

公开三个函数：线上 DeepSeek ASR、本地初始化、本地 transcribe.cpp 推理。
本地模型由初始化函数按配置加载到 CPU 内存或自动选择的 GPU 显存并常驻，
推理函数只负责调用已初始化的模型。
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import requests
import soundfile as sf
from scipy.signal import resample_poly

__all__ = [
    "initialize_local_asr",
    "transcribe_audio_local",
    "transcribe_audio_remote",
]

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

_LOCAL_CPP_MODEL: Any | None = None
_LOCAL_CPP_SESSION: Any | None = None
_LOCAL_CPP_INFO: dict[str, Any] | None = None
_LOCAL_DLL_HANDLE: Any | None = None
_LOCAL_CPP_LOCK = threading.Lock()
_NATIVE_OUTPUT_LOCK = threading.Lock()
_LOCAL_CPP_INFERENCE_LOCK = threading.Lock()


@contextmanager
def _suppress_native_output():
    """在文件描述符层面临时屏蔽 C/C++ 库的输出。"""
    with _NATIVE_OUTPUT_LOCK:
        sys.stdout.flush()
        sys.stderr.flush()
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        saved_stdout_fd = os.dup(1)
        saved_stderr_fd = os.dup(2)
        try:
            os.dup2(devnull_fd, 1)
            os.dup2(devnull_fd, 2)
            yield
        finally:
            os.dup2(saved_stdout_fd, 1)
            os.dup2(saved_stderr_fd, 2)
            os.close(saved_stdout_fd)
            os.close(saved_stderr_fd)
            os.close(devnull_fd)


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

    backend = config.get("backend", "remote")
    if not isinstance(backend, str) or backend.strip().lower() not in {"remote", "local"}:
        raise _ASRError(
            "asr/invalid-config",
            "backend 必须是 remote 或 local",
        )

    local_config = config.get("local")
    if not isinstance(local_config, dict):
        raise _ASRError("asr/invalid-config", "local 必须是 JSON 对象")

    local_model = local_config.get("model")
    if not isinstance(local_model, str) or not local_model.strip():
        raise _ASRError("asr/invalid-config", "local.model 必须是非空字符串")

    local_library = local_config.get("library")
    if not isinstance(local_library, str) or not local_library.strip():
        raise _ASRError("asr/invalid-config", "local.library 必须是非空字符串")

    local_cpu_mode = local_config.get("cpu_mode", False)
    if not isinstance(local_cpu_mode, bool):
        raise _ASRError("asr/invalid-config", "local.cpu_mode 必须是布尔值")

    local_language = local_config.get("language")
    if local_language is not None and not isinstance(local_language, str):
        raise _ASRError("asr/invalid-config", "local.language 必须是字符串或 null")

    local_prompt = local_config.get("prompt", "")
    if not isinstance(local_prompt, str):
        raise _ASRError("asr/invalid-config", "local.prompt 必须是字符串")

    local_vocabulary = local_config.get("vocabulary", [])
    if not isinstance(local_vocabulary, list):
        raise _ASRError("asr/invalid-config", "local.vocabulary 必须是字符串数组")
    for index, term in enumerate(local_vocabulary):
        if not isinstance(term, str) or not term.strip():
            raise _ASRError(
                "asr/invalid-config",
                f"local.vocabulary[{index}] 必须是非空字符串",
            )

    local_warmup = local_config.get("warmup", True)
    if not isinstance(local_warmup, bool):
        raise _ASRError("asr/invalid-config", "local.warmup 必须是布尔值")

    local_warmup_seconds = local_config.get("warmup_seconds", 1.0)
    if (
        isinstance(local_warmup_seconds, bool)
        or not isinstance(local_warmup_seconds, (int, float))
        or local_warmup_seconds <= 0
    ):
        raise _ASRError(
            "asr/invalid-config",
            "local.warmup_seconds 必须是大于 0 的数字",
        )

    local_n_threads = local_config.get("n_threads", 0)
    if (
        isinstance(local_n_threads, bool)
        or not isinstance(local_n_threads, int)
        or local_n_threads < 0
    ):
        raise _ASRError("asr/invalid-config", "local.n_threads 必须是大于等于 0 的整数")

    return {
        "api_url": api_url.strip(),
        "api_key": api_key.strip(),
        "connect_timeout_seconds": float(connect_timeout_seconds),
        "read_timeout_seconds": float(read_timeout_seconds),
        "max_attempts": max_attempts,
        "retry_delay_ms": retry_delay_ms,
        "backend": backend.strip().lower(),
        "local": {
            "model": local_model.strip(),
            "library": local_library.strip(),
            "cpu_mode": local_cpu_mode,
            "language": (
                local_language.strip()
                if isinstance(local_language, str) and local_language.strip()
                else None
            ),
            "prompt": local_prompt,
            "vocabulary": [term.strip() for term in local_vocabulary],
            "warmup": local_warmup,
            "warmup_seconds": float(local_warmup_seconds),
            "n_threads": local_n_threads,
        },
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


def _load_local_audio(audio_path: str | Path) -> tuple[Path, "np.ndarray", int]:
    path = Path(audio_path).expanduser()
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    if not path.is_file():
        raise _ASRError("asr/file-not-found", f"音频文件不存在：{path}")
    try:
        with sf.SoundFile(path) as audio_file:
            sample_rate = int(audio_file.samplerate)
            audio = audio_file.read(dtype="float32", always_2d=False)
    except Exception as exc:
        raise _ASRError(
            "asr/invalid-audio",
            f"无法读取音频文件：{type(exc).__name__}: {exc}",
        ) from exc

    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = np.asarray(audio, dtype=np.float32)
    if audio.size == 0:
        raise _ASRError("asr/invalid-audio", "音频为空")
    if sample_rate != 16000:
        divisor = __import__("math").gcd(sample_rate, 16000)
        audio = resample_poly(
            audio,
            16000 // divisor,
            sample_rate // divisor,
        ).astype(np.float32)
        sample_rate = 16000
    duration_ms = int(round(audio.size / sample_rate * 1000))
    return path, audio, duration_ms


def _list_gpu_devices(transcribe_cpp: Any) -> list[Any]:
    """按离散 GPU 优先、空闲显存从大到小排列可用 GPU 设备。"""
    devices: list[Any] = []
    for item in transcribe_cpp.backends():
        kind = str(getattr(item, "kind", "")).strip().lower()
        device_type = str(getattr(item, "device_type", "")).strip().lower()
        if not kind or kind == "cpu" or device_type == "cpu":
            continue
        devices.append(item)

    def sort_key(item: Any) -> tuple[int, float, str]:
        device_type = str(getattr(item, "device_type", "")).strip().lower()
        type_priority = 0 if device_type == "gpu" else 1 if device_type == "igpu" else 2
        memory_free = getattr(item, "memory_free", 0)
        if not isinstance(memory_free, (int, float)):
            memory_free = 0
        return (
            type_priority,
            -float(memory_free),
            str(getattr(item, "name", "")),
        )

    return sorted(devices, key=sort_key)


def initialize_local_asr() -> dict[str, Any]:
    """加载本地 transcribe.cpp 模型并预热。

    ``local.cpu_mode`` 为 True 时使用 CPU 内存；为 False 时自动选择
    可用 GPU 后端和设备并加载到显存。

    Returns:
        统一结果字典。成功时 ``data`` 包含模型、后端、设备和加载耗时；
        重复调用会直接返回已初始化的模型信息。
    """
    global _LOCAL_CPP_MODEL, _LOCAL_CPP_SESSION, _LOCAL_CPP_INFO, _LOCAL_DLL_HANDLE

    started = time.perf_counter()
    try:
        config = _load_config()
        local_config = config["local"]

        with _LOCAL_CPP_LOCK:
            if _LOCAL_CPP_MODEL is not None and _LOCAL_CPP_SESSION is not None:
                data = dict(_LOCAL_CPP_INFO or {})
                data["cached"] = True
                data["耗时毫秒"] = round((time.perf_counter() - started) * 1000, 1)
                return _ok(data)

            model_path = Path(local_config["model"]).expanduser()
            library_path = Path(local_config["library"]).expanduser()
            if not model_path.is_file():
                raise _ASRError(
                    "asr/local-model-error",
                    f"本地 GGUF 模型不存在：{model_path}",
                )
            if not library_path.is_file():
                raise _ASRError(
                    "asr/local-library-error",
                    f"transcribe.cpp 原生库不存在：{library_path}",
                )

            try:
                _LOCAL_DLL_HANDLE = os.add_dll_directory(str(library_path.parent))
            except (AttributeError, OSError):
                _LOCAL_DLL_HANDLE = None
            os.environ["TRANSCRIBE_LIBRARY"] = str(library_path.resolve())

            try:
                with _suppress_native_output():
                    import transcribe_cpp
                transcribe_cpp.set_log_callback(None)
            except Exception as exc:
                raise _ASRError(
                    "asr/local-dependency-error",
                    f"无法导入 transcribe_cpp：{type(exc).__name__}: {exc}",
                ) from exc

            model = None
            session = None
            backend = None
            device = None
            load_started = time.perf_counter()

            if local_config["cpu_mode"]:
                backend = "cpu"
                with _suppress_native_output():
                    model = transcribe_cpp.Model(
                        str(model_path),
                        backend=backend,
                        device=None,
                    )
            else:
                candidates = _list_gpu_devices(transcribe_cpp)
                if not candidates:
                    raise _ASRError(
                        "asr/local-device-error",
                        "没有检测到可用 GPU；如需改用内存加载，请将 "
                        "local.cpu_mode 设为 true",
                    )

                load_errors: list[str] = []
                for candidate in candidates:
                    candidate_backend = str(getattr(candidate, "kind", "")).strip().lower()
                    if not candidate_backend:
                        continue
                    try:
                        with _suppress_native_output():
                            model = transcribe_cpp.Model(
                                str(model_path),
                                backend=candidate_backend,
                                device=candidate,
                            )
                    except Exception as exc:
                        load_errors.append(
                            f"{candidate_backend}/"
                            f"{getattr(candidate, 'description', candidate)}: "
                            f"{type(exc).__name__}: {exc}"
                        )
                        model = None
                        continue
                    backend = candidate_backend
                    device = candidate
                    break

                if model is None:
                    detail = "；".join(load_errors) if load_errors else "没有可用的 GPU 后端"
                    raise _ASRError(
                        "asr/local-device-error",
                        f"GPU 模型加载失败：{detail}；如需改用内存加载，请将 "
                        "local.cpu_mode 设为 true",
                    )

            try:
                with _suppress_native_output():
                    session = model.session(n_threads=local_config["n_threads"])
                load_ms = round((time.perf_counter() - load_started) * 1000, 1)

                warmup_ms = 0.0
                if local_config["warmup"]:
                    samples = max(1600, int(16000 * local_config["warmup_seconds"]))
                    warmup_audio = np.zeros(samples, dtype=np.float32)
                    warmup_started = time.perf_counter()
                    try:
                        with _suppress_native_output():
                            session.run(warmup_audio)
                    except Exception as exc:
                        raise _ASRError(
                            "asr/local-warmup-error",
                            f"本地 ASR 预热失败：{type(exc).__name__}: {exc}",
                        ) from exc
                    warmup_ms = round((time.perf_counter() - warmup_started) * 1000, 1)
            except Exception:
                if session is not None:
                    try:
                        session.close()
                    except Exception:
                        pass
                if model is not None:
                    try:
                        model.close()
                    except Exception:
                        pass
                raise

            _LOCAL_CPP_MODEL = model
            _LOCAL_CPP_SESSION = session
            info = {
                "model": str(model_path.resolve()),
                "library": str(library_path.resolve()),
                "cpu_mode": local_config["cpu_mode"],
                "backend": backend,
                "device": (
                    "CPU"
                    if local_config["cpu_mode"]
                    else str(getattr(device, "description", backend))
                ),
                "device_id": None if device is None else getattr(device, "device_id", None),
                "model_load_ms": load_ms,
                "warmup": local_config["warmup"],
                "warmup_ms": warmup_ms,
                "cached": False,
                "耗时毫秒": round((time.perf_counter() - started) * 1000, 1),
            }
            _LOCAL_CPP_INFO = dict(info)
            return _ok(info)
    except _ASRError as exc:
        return _fail(exc.code, exc.message)
    except Exception as exc:
        return _fail(
            "asr/local-init-error",
            f"{type(exc).__name__}: {exc}",
        )


def transcribe_audio_local(audio_path: str | Path) -> dict[str, Any]:
    """使用已初始化的本地 transcribe.cpp 模型转写音频。

    本函数不负责加载模型。必须先调用 ``initialize_local_asr``。
    """
    started = time.perf_counter()
    try:
        config = _load_config()
        if _LOCAL_CPP_SESSION is None:
            raise _ASRError(
                "asr/local-not-initialized",
                "本地 ASR 尚未初始化，请先调用 initialize_local_asr()",
            )

        path, audio, duration_ms = _load_local_audio(audio_path)
        local_config = config["local"]
        with _LOCAL_CPP_INFERENCE_LOCK:
            with _suppress_native_output():
                result = _LOCAL_CPP_SESSION.run(
                    audio,
                    language=local_config["language"],
                    prompt=local_config["prompt"] or None,
                    vocabulary=local_config["vocabulary"] or None,
                )

        text = getattr(result, "text", None)
        if not isinstance(text, str):
            raise _ASRError("asr/local-inference-error", "本地 ASR 返回结果缺少 text")

        return _ok({
            "text": text,
            "request_id": None,
            "duration_ms": duration_ms,
            "empty": text.strip() == "",
            "language": getattr(result, "language", ""),
            "backend": "local",
            "engine": "transcribe_cpp",
            "model": local_config["model"],
            "path": str(path),
            "耗时毫秒": round((time.perf_counter() - started) * 1000, 1),
        })
    except _ASRError as exc:
        return _fail(exc.code, exc.message)
    except Exception as exc:
        return _fail(
            "asr/local-inference-error",
            f"{type(exc).__name__}: {exc}",
        )


def transcribe_audio_remote(audio_path: str | Path) -> dict[str, Any]:
    """调用 DeepSeek 云端 ASR 转写音频文件。"""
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
                result["data"]["backend"] = "remote"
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
