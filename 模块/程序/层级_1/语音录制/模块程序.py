"""语音录制模块。

公开函数 ``record_audio`` 会阻塞等待用户按下配置中的热键，按下时开始
录音，松开时停止录音，保存并返回音频文件路径。
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import queue
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import sounddevice as sd
import soundfile as sf
from scipy.signal import resample_poly

__all__ = ["record_audio"]

_MODULE_DIR = Path(__file__).resolve().parent
_BASE_CONFIG_PATH = _MODULE_DIR / "基础配置.json"
_PRIORITY_CONFIG_PATH = _MODULE_DIR / "优先配置.json"

_FORMATS = {
    "wav": ("WAV", "PCM_16", ".wav"),
    "ogg": ("OGG", "OPUS", ".ogg"),
    "opus": ("OGG", "OPUS", ".ogg"),
    "flac": ("FLAC", "PCM_16", ".flac"),
}
_LOOPBACK_KEYWORDS = (
    "立体声混音",
    "stereo mix",
    "loopback",
    "what u hear",
    "主声音捕获",
    "声音映射器",
    "sound mapper",
    "monitor",
    "wave out mix",
)
_POLL_INTERVAL_SECONDS = 0.01
_VISUAL_REFRESH_SECONDS = 0.1
_BAR_WIDTH = 10


class _TerminalVolumeMeter:
    """在当前终端行内显示临时音量条和录音时长。"""

    def __init__(
        self,
        max_duration_seconds: float,
        *,
        enabled: bool,
        stream: Any | None = None,
    ) -> None:
        self.max_duration_seconds = max_duration_seconds
        self.enabled = enabled
        self.stream = stream if stream is not None else sys.stderr
        self.level = 0.0
        self.active = False

    def start(self) -> None:
        if not self.enabled:
            return
        self.active = True
        self._write(0.0)

    def update_audio(self, indata: np.ndarray) -> None:
        if not self.active:
            return
        samples = indata.astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(np.square(samples)))) if samples.size else 0.0
        decibels = 20.0 * math.log10(max(rms, 1e-6))
        normalized = min(1.0, max(0.0, (decibels + 60.0) / 60.0))
        self.level = 0.7 * normalized + 0.3 * self.level

    def render(self, elapsed_seconds: float) -> None:
        if not self.active:
            return
        self._write(elapsed_seconds)

    def finish(self) -> None:
        if not self.active:
            return
        try:
            self.stream.write("\r\x1b[2K")
            self.stream.flush()
        finally:
            self.active = False
            self.level = 0.0

    def _write(self, elapsed_seconds: float) -> None:
        filled = min(_BAR_WIDTH, max(0, int(round(self.level * _BAR_WIDTH))))
        bar = "[" + "■" * filled + "□" * (_BAR_WIDTH - filled) + "]"
        duration = f"{elapsed_seconds:.1f}s/{self.max_duration_seconds:g}s"
        self.stream.write(f"\r\x1b[2K{bar} {duration}")
        self.stream.flush()
_user32 = ctypes.WinDLL("user32", use_last_error=True)
_user32.GetAsyncKeyState.argtypes = (ctypes.c_int,)
_user32.GetAsyncKeyState.restype = ctypes.c_short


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
        raise RuntimeError(f"无法读取语音录制配置：{config_path}") from exc

    if not isinstance(config, dict):
        raise ValueError("语音录制配置根节点必须是 JSON 对象")
    return config


def _visualization_enabled(config: dict[str, Any]) -> bool:
    visualization = config.get("visualization", {})
    if visualization is None:
        return False
    if not isinstance(visualization, dict):
        raise ValueError("visualization 必须是 JSON 对象")
    enabled = visualization.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("visualization.enabled 必须是布尔值")
    return enabled


def _number(value: Any, name: str, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} 必须是数字")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} 必须是有限数字")
    if minimum is not None and number < minimum:
        raise ValueError(f"{name} 必须大于等于 {minimum}")
    return number


def _resolve_output_folder(value: str | Path, from_config: bool) -> Path:
    if isinstance(value, Path):
        folder = value.expanduser()
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError("output_folder 必须是非空字符串")
        folder = Path(text).expanduser()
    else:
        raise ValueError("output_folder 必须是字符串或 Path")

    if not folder.is_absolute():
        base = _MODULE_DIR if from_config else Path.cwd()
        folder = base / folder
    folder = folder.resolve()
    if folder.exists() and not folder.is_dir():
        raise NotADirectoryError(f"录音输出路径不是文件夹：{folder}")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


_MODIFIER_KEYS = {
    "ctrl": 0x11,
    "control": 0x11,
    "alt": 0x12,
    "shift": 0x10,
    "win": 0x5B,
    "windows": 0x5B,
    "meta": 0x5B,
}
_NAMED_KEYS = {
    "backspace": 0x08,
    "tab": 0x09,
    "enter": 0x0D,
    "return": 0x0D,
    "esc": 0x1B,
    "escape": 0x1B,
    "space": 0x20,
    "pageup": 0x21,
    "pagedown": 0x22,
    "end": 0x23,
    "home": 0x24,
    "left": 0x25,
    "up": 0x26,
    "right": 0x27,
    "down": 0x28,
    "insert": 0x2D,
    "delete": 0x2E,
    "del": 0x2E,
    "printscreen": 0x2C,
    "capslock": 0x14,
    "numlock": 0x90,
    "scrolllock": 0x91,
}


def _vk_for_token(token: str) -> int:
    normalized = token.strip().lower()
    if not normalized:
        raise ValueError("热键中包含空键名")
    if normalized in _MODIFIER_KEYS:
        return _MODIFIER_KEYS[normalized]
    if normalized in _NAMED_KEYS:
        return _NAMED_KEYS[normalized]
    if normalized.startswith("f") and normalized[1:].isdigit():
        number = int(normalized[1:])
        if 1 <= number <= 24:
            return 0x70 + number - 1
    if len(normalized) == 1 and normalized.isascii() and normalized.isalnum():
        return ord(normalized.upper())
    if len(normalized) == 1:
        result = int(_user32.VkKeyScanW(ord(normalized)))
        if result != -1:
            return result & 0xFF
    raise ValueError(f"不支持的热键键名：{token!r}")


def _parse_hotkey(hotkey: str) -> tuple[int, ...]:
    tokens = [token.strip() for token in hotkey.split("+")]
    if not tokens or any(not token for token in tokens):
        raise ValueError(f"热键格式非法：{hotkey!r}")
    virtual_keys: list[int] = []
    for token in tokens:
        virtual_key = _vk_for_token(token)
        if virtual_key not in virtual_keys:
            virtual_keys.append(virtual_key)
    if not virtual_keys:
        raise ValueError(f"热键格式非法：{hotkey!r}")
    return tuple(virtual_keys)


def _validate_hotkeys(value: Any) -> list[tuple[str, tuple[int, ...]]]:
    if not isinstance(value, list) or not value:
        raise ValueError("hotkeys 必须是非空字符串列表")
    hotkeys: list[tuple[str, tuple[int, ...]]] = []
    for index, hotkey in enumerate(value):
        if not isinstance(hotkey, str) or not hotkey.strip():
            raise ValueError(f"hotkeys[{index}] 必须是非空字符串")
        normalized = hotkey.strip().lower()
        virtual_keys = _parse_hotkey(normalized)
        hotkeys.append((normalized, virtual_keys))
    return hotkeys


def _is_key_down(virtual_key: int) -> bool:
    return bool(_user32.GetAsyncKeyState(virtual_key) & 0x8000)


def _validate_format(value: Any) -> tuple[str, str, str]:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("output_format 必须是非空字符串")
    normalized = value.strip().lower().lstrip(".")
    if normalized not in _FORMATS:
        raise ValueError(
            f"不支持的输出格式：{value!r}；可用格式：{sorted(_FORMATS)}"
        )
    return _FORMATS[normalized]


def _is_loopback_device(name: str) -> bool:
    lower = name.lower()
    return any(keyword in lower for keyword in _LOOPBACK_KEYWORDS)


def _resolve_input_device(
    input_device: Any,
    exclude_system_audio: bool,
) -> int | None:
    devices = sd.query_devices()

    if input_device is not None:
        if isinstance(input_device, bool) or not isinstance(input_device, (int, str)):
            raise ValueError("input_device 必须是整数、字符串或 None")
        if isinstance(input_device, str):
            matches = [
                index for index, device in enumerate(devices)
                if str(device["name"]) == input_device
            ]
            if not matches:
                lowered = input_device.lower()
                matches = [
                    index for index, device in enumerate(devices)
                    if lowered in str(device["name"]).lower()
                ]
            if len(matches) != 1:
                raise ValueError(
                    f"无法唯一匹配输入设备：{input_device!r}；匹配数量：{len(matches)}"
                )
            return matches[0]
        return input_device

    if not exclude_system_audio:
        return None

    default_input = sd.default.device[0]
    if default_input is not None and default_input >= 0:
        default_device = devices[default_input]
        if (
            int(default_device["max_input_channels"]) > 0
            and not _is_loopback_device(str(default_device["name"]))
        ):
            return default_input

    for index, device in enumerate(devices):
        if int(device["max_input_channels"]) <= 0:
            continue
        if not _is_loopback_device(str(device["name"])):
            return index
    raise RuntimeError("没有找到可用的物理麦克风输入设备")


def _choose_capture_rate(
    device: int | None,
    target_rate: int,
    channels: int,
) -> int:
    try:
        sd.check_input_settings(
            device=device,
            samplerate=target_rate,
            channels=channels,
            dtype="int16",
        )
        return target_rate
    except Exception:
        try:
            info = sd.query_devices(device if device is not None else sd.default.device[0])
            fallback = int(round(float(info["default_samplerate"])))
            sd.check_input_settings(
                device=device,
                samplerate=fallback,
                channels=channels,
                dtype="int16",
            )
            return fallback
        except Exception as exc:
            raise RuntimeError(
                f"无法以 {target_rate}Hz 或设备默认采样率打开输入设备"
            ) from exc


def _resample_audio(
    audio: np.ndarray,
    source_rate: int,
    target_rate: int,
) -> np.ndarray:
    if source_rate == target_rate:
        return audio
    divisor = math.gcd(source_rate, target_rate)
    up = target_rate // divisor
    down = source_rate // divisor
    converted = resample_poly(audio.astype(np.float32), up, down, axis=0)
    converted = np.clip(converted, -32768, 32767)
    return converted.astype(np.int16)


def record_audio(
    output_format: str | None = None,
    output_folder: str | Path | None = None,
    exclude_system_audio: bool | None = None,
    max_duration_seconds: float | None = None,
    hotkeys: list[str] | None = None,
    sample_rate: int | None = None,
    channels: int | None = None,
    input_device: int | str | None = None,
) -> str:
    """阻塞等待热键，录音并返回音频文件绝对路径。

    Args:
        output_format: 输出格式，支持 wav、ogg、opus、flac；省略时读配置。
        output_folder: 输出文件夹；省略时读配置。
        exclude_system_audio: 是否优先选择物理麦克风并排除立体声混音等
            系统音频捕获设备；省略时读配置。
        max_duration_seconds: 单次录音最长时长；省略时读配置。
        hotkeys: 热键列表，例如 ["ctrl+alt+r", "f8"]；省略时读配置。
        sample_rate: 输出采样率；省略时读配置。
        channels: 录制声道数，只支持 1 或 2；省略时读配置。
        input_device: 指定输入设备，支持设备索引或名称子串；省略时读配置。

    Returns:
        录音文件的绝对路径字符串。

    Raises:
        ValueError: 参数或配置非法。
        RuntimeError: 读取配置、录音设备打开、录音或保存失败。
    """
    config = _load_config()

    effective_format = output_format if output_format is not None else config.get("output_format")
    effective_folder = output_folder if output_folder is not None else config.get("output_folder")
    effective_exclude = (
        exclude_system_audio
        if exclude_system_audio is not None
        else config.get("exclude_system_audio")
    )
    effective_max_duration = (
        max_duration_seconds
        if max_duration_seconds is not None
        else config.get("max_duration_seconds")
    )
    effective_hotkeys = hotkeys if hotkeys is not None else config.get("hotkeys")
    effective_sample_rate = (
        sample_rate if sample_rate is not None else config.get("sample_rate")
    )
    effective_channels = channels if channels is not None else config.get("channels")
    effective_device = (
        input_device if input_device is not None else config.get("input_device")
    )

    format_name, subtype, suffix = _validate_format(effective_format)
    folder = _resolve_output_folder(
        effective_folder,
        from_config=output_folder is None,
    )
    if not isinstance(effective_exclude, bool):
        raise ValueError("exclude_system_audio 必须是布尔值")
    max_duration = _number(
        effective_max_duration,
        "max_duration_seconds",
        minimum=0.1,
    )
    normalized_hotkeys = _validate_hotkeys(effective_hotkeys)
    target_rate = int(_number(effective_sample_rate, "sample_rate", minimum=1))
    if isinstance(effective_channels, bool) or not isinstance(effective_channels, int):
        raise ValueError("channels 必须是 1 或 2")
    if effective_channels not in {1, 2}:
        raise ValueError("channels 必须是 1 或 2")
    if format_name == "OGG" and target_rate not in {8000, 12000, 16000, 24000, 48000}:
        raise ValueError("Ogg Opus 采样率必须是 8000、12000、16000、24000 或 48000")

    device = _resolve_input_device(effective_device, effective_exclude)
    capture_rate = _choose_capture_rate(device, target_rate, effective_channels)

    visualization_enabled = _visualization_enabled(config)
    terminal_visualization = (
        visualization_enabled
        and sys.stderr is not None
        and sys.stderr.isatty()
    )
    visualizer = (
        _TerminalVolumeMeter(max_duration, enabled=True)
        if terminal_visualization
        else None
    )

    blocks: queue.Queue[np.ndarray] = queue.Queue()
    stream_status: list[str] = []

    def callback(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
        if status:
            stream_status.append(str(status))
        if visualizer is not None:
            visualizer.update_audio(indata)
        blocks.put(indata.copy())

    stream: sd.InputStream | None = None
    try:
        try:
            stream = sd.InputStream(
                device=device,
                channels=effective_channels,
                samplerate=capture_rate,
                dtype="int16",
                callback=callback,
            )
        except Exception as exc:
            raise RuntimeError(
                f"打开录音输入设备失败：{type(exc).__name__}: {exc}"
            ) from exc

        try:
            if visualizer is not None:
                visualizer.start()

            while True:
                action = next(
                    (
                        (hotkey, virtual_keys)
                        for hotkey, virtual_keys in normalized_hotkeys
                        if all(_is_key_down(vk) for vk in virtual_keys)
                    ),
                    None,
                )
                if action is not None:
                    active_hotkey, active_virtual_keys = action
                    break
                time.sleep(_POLL_INTERVAL_SECONDS)

            try:
                stream.start()
            except Exception as exc:
                raise RuntimeError(
                    f"开始录音失败：{type(exc).__name__}: {exc}"
                ) from exc

            started_at = time.monotonic()
            last_render = started_at
            while all(_is_key_down(vk) for vk in active_virtual_keys):
                now = time.monotonic()
                if (
                    visualizer is not None
                    and now - last_render >= _VISUAL_REFRESH_SECONDS
                ):
                    visualizer.render(now - started_at)
                    last_render = now
                if now - started_at >= max_duration:
                    break
                time.sleep(_POLL_INTERVAL_SECONDS)
        finally:
            if visualizer is not None:
                visualizer.finish()

        stream.stop()
        stream.close()
        stream = None

        chunks: list[np.ndarray] = []
        while True:
            try:
                chunks.append(blocks.get_nowait())
            except queue.Empty:
                break
        if not chunks:
            raise RuntimeError("没有录制到音频数据")
        audio = np.concatenate(chunks, axis=0)
        if audio.size == 0:
            raise RuntimeError("没有录制到音频数据")
        audio = _resample_audio(audio, capture_rate, target_rate)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        final_path = folder / f"recording_{timestamp}{suffix}"
        temp_path = folder / f".recording_{timestamp}.tmp{suffix}"
        try:
            sf.write(
                temp_path,
                audio,
                target_rate,
                format=format_name,
                subtype=subtype,
            )
            os.replace(temp_path, final_path)
        except Exception as exc:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise RuntimeError(f"保存录音文件失败：{type(exc).__name__}: {exc}") from exc
        if not final_path.is_file() or final_path.stat().st_size <= 0:
            raise RuntimeError(f"录音文件创建失败：{final_path}")
        return str(final_path.resolve())
    finally:
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass
