"""Qwen3.5 2B 本地模型调用模块。

公开函数：
- ``initialize_qwen35_2b``：加载模型并启动后台 llama-server，保持常驻。
- ``call_qwen35_2b``：直接调用已启动的本地服务，并返回模型原始响应。
"""

from __future__ import annotations

import atexit
import json
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import requests

__all__ = ["initialize_qwen35_2b", "call_qwen35_2b"]

_MODULE_DIR = Path(__file__).resolve().parent
_BASE_CONFIG_PATH = _MODULE_DIR / "基础配置.json"
_PRIORITY_CONFIG_PATH = _MODULE_DIR / "优先配置.json"

_SERVER_PROCESS: subprocess.Popen[bytes] | None = None
_SERVER_INFO: dict[str, Any] | None = None
_SERVER_LOCK = threading.Lock()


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
        raise RuntimeError(f"无法读取 Qwen3.5 2B 配置：{config_path}") from exc

    if not isinstance(config, dict):
        raise ValueError("Qwen3.5 2B 配置根节点必须是 JSON 对象")

    required_strings = (
        "llama_server",
        "model",
        "mmproj",
        "host",
        "device",
        "mmproj_device",
    )
    for key in required_strings:
        value = config.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} 必须是非空字符串")

    port = config.get("port")
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise ValueError("port 必须是 1 到 65535 的整数")

    for key, minimum in (
        ("context_size", 1),
        ("gpu_layers", 0),
        ("parallel", 1),
        ("image_min_tokens", 0),
        ("image_max_tokens", 1),
        ("startup_timeout_seconds", 1),
        ("request_timeout_seconds", 1),
    ):
        value = config.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{key} 必须是大于等于 {minimum} 的整数")

    if config["image_min_tokens"] > config["image_max_tokens"]:
        raise ValueError("image_min_tokens 不能大于 image_max_tokens")

    flash_attn = config.get("flash_attn")
    if not isinstance(flash_attn, bool):
        raise ValueError("flash_attn 必须是布尔值")

    return {
        "llama_server": config["llama_server"].strip(),
        "model": config["model"].strip(),
        "mmproj": config["mmproj"].strip(),
        "host": config["host"].strip(),
        "port": port,
        "context_size": config["context_size"],
        "gpu_layers": config["gpu_layers"],
        "device": config["device"].strip(),
        "mmproj_device": config["mmproj_device"].strip(),
        "flash_attn": flash_attn,
        "parallel": config["parallel"],
        "image_min_tokens": config["image_min_tokens"],
        "image_max_tokens": config["image_max_tokens"],
        "startup_timeout_seconds": config["startup_timeout_seconds"],
        "request_timeout_seconds": config["request_timeout_seconds"],
    }


def _base_url(config: dict[str, Any]) -> str:
    return f"http://{config['host']}:{config['port']}"


def _health_ok(config: dict[str, Any]) -> bool:
    try:
        response = requests.get(
            f"{_base_url(config)}/health",
            timeout=2,
        )
        return response.status_code == 200 and response.json().get("status") == "ok"
    except Exception:
        return False


def _tail(path: Path, lines: int = 20) -> str:
    try:
        content = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(content[-lines:])
    except OSError:
        return ""


def _shutdown_server() -> None:
    process = _SERVER_PROCESS
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()


atexit.register(_shutdown_server)


def initialize_qwen35_2b() -> dict[str, Any]:
    """加载 Qwen3.5 2B 模型并启动后台 llama-server。

    该函数会在当前 Python 进程生命周期内保持 llama-server 常驻。
    如果目标端口已有可用服务，则直接复用，不重复加载模型。
    """
    global _SERVER_PROCESS, _SERVER_INFO

    config = _load_config()
    with _SERVER_LOCK:
        if _SERVER_PROCESS is not None and _SERVER_PROCESS.poll() is None:
            if _health_ok(config):
                return dict(_SERVER_INFO or {})

        if _health_ok(config):
            _SERVER_INFO = {
                "pid": None,
                "base_url": _base_url(config),
                "model": config["model"],
                "context_size": config["context_size"],
                "image_min_tokens": config["image_min_tokens"],
                "image_max_tokens": config["image_max_tokens"],
                "reused": True,
            }
            return dict(_SERVER_INFO)

        llama_server = Path(config["llama_server"]).expanduser()
        model = Path(config["model"]).expanduser()
        mmproj = Path(config["mmproj"]).expanduser()
        if not llama_server.is_file():
            raise RuntimeError(f"llama-server 不存在：{llama_server}")
        if not model.is_file():
            raise RuntimeError(f"Qwen3.5 2B GGUF 模型不存在：{model}")
        if not mmproj.is_file():
            raise RuntimeError(f"mmproj 不存在：{mmproj}")

        log_dir = Path(tempfile.gettempdir()) / "flcc_qwen35_2b"
        log_dir.mkdir(parents=True, exist_ok=True)
        stdout_path = log_dir / "llama-server.out.log"
        stderr_path = log_dir / "llama-server.err.log"

        args = [
            str(llama_server),
            "-m",
            str(model),
            "--mmproj",
            str(mmproj),
            "--device",
            config["device"],
            "--mmproj-device",
            config["mmproj_device"],
            "-ngl",
            str(config["gpu_layers"]),
            "-c",
            str(config["context_size"]),
            "--parallel",
            str(config["parallel"]),
            "--image-min-tokens",
            str(config["image_min_tokens"]),
            "--image-max-tokens",
            str(config["image_max_tokens"]),
            "--host",
            config["host"],
            "--port",
            str(config["port"]),
            "--no-webui",
        ]
        if config["flash_attn"]:
            args.extend(["--flash-attn", "on"])

        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        with stdout_path.open("ab") as stdout_file, stderr_path.open("ab") as stderr_file:
            process = subprocess.Popen(
                args,
                cwd=str(llama_server.parent),
                stdout=stdout_file,
                stderr=stderr_file,
                creationflags=creationflags,
            )

        deadline = time.monotonic() + config["startup_timeout_seconds"]
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(
                    "llama-server 启动失败。\n"
                    f"{_tail(stderr_path)}"
                )
            if _health_ok(config):
                _SERVER_PROCESS = process
                _SERVER_INFO = {
                    "pid": process.pid,
                    "base_url": _base_url(config),
                    "model": str(model),
                    "context_size": config["context_size"],
                    "image_min_tokens": config["image_min_tokens"],
                    "image_max_tokens": config["image_max_tokens"],
                    "stdout_log": str(stdout_path),
                    "stderr_log": str(stderr_path),
                    "reused": False,
                }
                return dict(_SERVER_INFO)
            time.sleep(0.5)

        process.terminate()
        raise RuntimeError(
            f"等待 llama-server 启动超时（{config['startup_timeout_seconds']} 秒）。\n"
            f"{_tail(stderr_path)}"
        )


def call_qwen35_2b(
    messages: list[dict[str, Any]],
    *,
    max_tokens: int | None = None,
    temperature: float | None = None,
    response_format: dict[str, Any] | None = None,
    chat_template_kwargs: dict[str, Any] | None = None,
    timeout: float | None = None,
) -> Any:
    """调用已启动的 Qwen3.5 2B 本地服务，返回模型原始响应。

    调用前必须先执行 ``initialize_qwen35_2b``。本函数不会自动加载模型。
    """
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages 必须是非空列表")

    config = _load_config()
    if not _health_ok(config):
        raise RuntimeError("Qwen3.5 2B 服务未启动，请先调用 initialize_qwen35_2b()")

    payload: dict[str, Any] = {
        "model": "local",
        "messages": messages,
    }
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    if temperature is not None:
        payload["temperature"] = temperature
    if response_format is not None:
        payload["response_format"] = response_format
    if chat_template_kwargs is not None:
        payload["chat_template_kwargs"] = chat_template_kwargs

    response = requests.post(
        f"{_base_url(config)}/v1/chat/completions",
        json=payload,
        timeout=timeout or config["request_timeout_seconds"],
    )
    response.raise_for_status()
    return response.json()