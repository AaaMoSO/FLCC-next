"""键盘操作模块。

模块对外只暴露 ``execute`` 一个可调用函数，一次调用只执行一个键盘动作。
支持 press、hotkey、type、sleep 四种模式，不支持 sequence 多动作模式。
"""

from __future__ import annotations

import ctypes
import json
import math
import threading
import time
from contextlib import nullcontext
from contextvars import ContextVar
from ctypes import wintypes
from pathlib import Path
from typing import Any

__all__ = ["execute"]

_BASE_CONFIG_PATH = Path(__file__).with_name("基础配置.json")
_PRIORITY_CONFIG_PATH = Path(__file__).with_name("优先配置.json")
_INPUT_OBSERVER = ContextVar("keyboard_input_observer", default=None)
_INPUT_LOCK = threading.RLock()

_KEYEVENTF_KEYUP = 0x0002
_KEYEVENTF_UNICODE = 0x0004
_WM_CHAR = 0x0102
_ULONG_PTR = ctypes.c_ulonglong if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_ulong


class _GUITHREADINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("hwndActive", wintypes.HWND),
        ("hwndFocus", wintypes.HWND),
        ("hwndCapture", wintypes.HWND),
        ("hwndMenuOwner", wintypes.HWND),
        ("hwndMoveSize", wintypes.HWND),
        ("hwndCaret", wintypes.HWND),
        ("rcCaret", wintypes.RECT),
    ]


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUTUNION(ctypes.Union):
    _fields_ = [
        ("mi", _MOUSEINPUT),
        ("ki", _KEYBDINPUT),
        ("hi", _HARDWAREINPUT),
    ]


class _INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [
        ("type", wintypes.DWORD),
        ("u", _INPUTUNION),
    ]


_user32 = ctypes.WinDLL("user32", use_last_error=True)
_user32.SendInput.argtypes = (wintypes.UINT, ctypes.POINTER(_INPUT), ctypes.c_int)
_user32.SendInput.restype = wintypes.UINT
_user32.GetWindowThreadProcessId.argtypes = (
    wintypes.HWND,
    ctypes.POINTER(wintypes.DWORD),
)
_user32.GetWindowThreadProcessId.restype = wintypes.DWORD
_user32.GetGUIThreadInfo.argtypes = (
    wintypes.DWORD,
    ctypes.POINTER(_GUITHREADINFO),
)
_user32.GetGUIThreadInfo.restype = wintypes.BOOL
_user32.IsWindow.argtypes = (wintypes.HWND,)
_user32.IsWindow.restype = wintypes.BOOL
_user32.SendMessageW.argtypes = (
    wintypes.HWND,
    wintypes.UINT,
    wintypes.WPARAM,
    wintypes.LPARAM,
)
_user32.SendMessageW.restype = ctypes.c_ssize_t


class _ToolError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _fail(code: str, message: str) -> dict[str, Any]:
    return {"ok": False, "data": {}, "error": {"code": code, "message": message}}


def _ok(data: dict[str, Any]) -> dict[str, Any]:
    return {"ok": True, "data": data, "error": None}


_CONFIG_KEYS = (
    "press_hold_ms",
    "hotkey_key_interval_ms",
    "hotkey_hold_ms",
    "type_interval_ms",
)
def _load_config() -> dict[str, int]:
    config_path = (
        _PRIORITY_CONFIG_PATH
        if _PRIORITY_CONFIG_PATH.exists()
        else _BASE_CONFIG_PATH
    )
    try:
        with config_path.open("r", encoding="utf-8-sig") as config_file:
            loaded = json.load(config_file)
    except (OSError, json.JSONDecodeError) as exc:
        raise _ToolError(
            "keyboard/config-error",
            f"无法读取键盘配置文件：{config_path}",
        ) from exc

    if not isinstance(loaded, dict):
        raise _ToolError("keyboard/invalid-config", "键盘配置文件根节点必须是 JSON 对象")

    config: dict[str, int] = {}
    for key in _CONFIG_KEYS:
        value = loaded.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise _ToolError(
                "keyboard/invalid-config",
                f"{key} 必须是大于等于 0 的整数",
            )
        config[key] = value
    return config


def _sent(event: str) -> None:
    observer = _INPUT_OBSERVER.get()
    if observer is not None:
        observer.sent(event)


def _send_input(item: _INPUT) -> None:
    sent = _user32.SendInput(1, ctypes.byref(item), ctypes.sizeof(_INPUT))
    if sent != 1:
        error_code = ctypes.get_last_error()
        detail = ctypes.FormatError(error_code).strip() if error_code else "未知 Win32 错误"
        raise _ToolError("keyboard/send-failed", f"SendInput 失败：{detail}")
    _sent("松开" if item.ki.dwFlags & _KEYEVENTF_KEYUP else "按下")


def _number(value: Any, name: str, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _ToolError("keyboard/invalid-parameter", f"{name} 必须是数字")
    if isinstance(value, float) and not math.isfinite(value):
        raise _ToolError("keyboard/invalid-parameter", f"{name} 必须是有限数字")
    result = int(round(value))
    if minimum is not None and result < minimum:
        raise _ToolError(
            "keyboard/invalid-parameter",
            f"{name} 必须大于等于 {minimum}",
        )
    return result


def _keyboard_input(vk: int, flags: int = 0) -> _INPUT:
    return _INPUT(
        type=1,
        u=_INPUTUNION(
            ki=_KEYBDINPUT(
                wVk=vk,
                wScan=0,
                dwFlags=flags,
                time=0,
                dwExtraInfo=0,
            )
        ),
    )


def _unicode_input(scan: int, flags: int = 0) -> _INPUT:
    return _INPUT(
        type=1,
        u=_INPUTUNION(
            ki=_KEYBDINPUT(
                wVk=0,
                wScan=scan,
                dwFlags=_KEYEVENTF_UNICODE | flags,
                time=0,
                dwExtraInfo=0,
            )
        ),
    )


def _uses_wm_char(character: str) -> bool:
    """BMP 字符通过 WM_CHAR 投递，非 BMP 字符通过 SendInput 投递。

    部分应用会错误处理 SendInput 发送的全角标点，导致标点重复或
    后续字符被吞。BMP 字符统一使用焦点窗口的 WM_CHAR，可以避免
    这类问题；Emoji 等非 BMP 字符仍使用 SendInput，并等待输入队列
    处理完成后再继续，避免两种投递方式发生顺序错乱。
    """
    return ord(character) <= 0xFFFF


def _focused_window() -> int:
    foreground = int(_user32.GetForegroundWindow() or 0)
    if foreground <= 0:
        raise _ToolError("keyboard/no-focus-window", "没有可用的前台窗口")

    thread_id = int(_user32.GetWindowThreadProcessId(foreground, None))
    if thread_id:
        info = _GUITHREADINFO()
        info.cbSize = ctypes.sizeof(_GUITHREADINFO)
        if _user32.GetGUIThreadInfo(thread_id, ctypes.byref(info)):
            if info.hwndFocus:
                return int(info.hwndFocus)
    return foreground


def _send_wm_char(hwnd: int, code_unit: int) -> None:
    if not _user32.IsWindow(hwnd):
        raise _ToolError("keyboard/no-focus-window", "当前焦点窗口无效")
    _user32.SendMessageW(hwnd, _WM_CHAR, code_unit, 1)


_KEYS = {
    "backspace": 0x08,
    "tab": 0x09,
    "enter": 0x0D,
    "return": 0x0D,
    "shift": 0x10,
    "ctrl": 0x11,
    "control": 0x11,
    "alt": 0x12,
    "pause": 0x13,
    "capslock": 0x14,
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
    "printscreen": 0x2C,
    "insert": 0x2D,
    "delete": 0x2E,
    "del": 0x2E,
    "win": 0x5B,
    "meta": 0x5B,
    "menu": 0x5D,
    "numlock": 0x90,
    "scrolllock": 0x91,
}


def _vk_for_key(key: Any) -> int:
    if not isinstance(key, str) or key.strip() == "":
        raise _ToolError("keyboard/invalid-key", "key 必须是非空字符串")
    normalized = key.strip().lower()
    if normalized in _KEYS:
        return _KEYS[normalized]

    if len(normalized) >= 2 and normalized[0] == "f" and normalized[1:].isdigit():
        number = int(normalized[1:])
        if 1 <= number <= 24:
            return 0x70 + number - 1

    if len(normalized) == 1 and normalized.isascii() and normalized.isalnum():
        return ord(normalized.upper())

    raise _ToolError("keyboard/unsupported-key", f"不支持的按键：{key}")


def _key_down(vk: int) -> None:
    _send_input(_keyboard_input(vk, 0))


def _key_up(vk: int) -> None:
    _send_input(_keyboard_input(vk, _KEYEVENTF_KEYUP))


def _press_key(key: Any, hold_ms: int) -> None:
    vk = _vk_for_key(key)
    try:
        _key_down(vk)
        if hold_ms:
            time.sleep(hold_ms / 1000)
    finally:
        _key_up(vk)


def _hotkey(keys: Any, key_interval_ms: int, hold_ms: int) -> None:
    if not isinstance(keys, list) or len(keys) == 0:
        raise _ToolError("keyboard/invalid-hotkey", "keys 必须是非空数组")
    virtual_keys = [_vk_for_key(key) for key in keys]
    pressed: list[int] = []
    error: Exception | None = None
    try:
        for vk in virtual_keys:
            pressed.append(vk)
            _key_down(vk)
            if key_interval_ms:
                time.sleep(key_interval_ms / 1000)
        if hold_ms:
            time.sleep(hold_ms / 1000)
    except Exception as exc:
        error = exc
    finally:
        release_error: Exception | None = None
        for vk in reversed(pressed):
            try:
                _key_up(vk)
            except Exception as exc:
                release_error = exc
        if error is not None:
            raise error
        if release_error is not None:
            raise release_error


def _type_text(text: Any, interval_ms: int, press_hold_ms: int) -> None:
    if not isinstance(text, str):
        raise _ToolError("keyboard/invalid-text", "text 必须是字符串")
    has_non_bmp = any(ord(character) > 0xFFFF for character in text)
    effective_interval_ms = max(interval_ms, 5) if has_non_bmp else interval_ms
    message_window: int | None = None
    for character in text:
        if character == "\n":
            _press_key("enter", press_hold_ms)
        elif character == "\t":
            _press_key("tab", press_hold_ms)
        elif _uses_wm_char(character):
            if message_window is None:
                message_window = _focused_window()
            _sent("按下")
            try:
                _send_wm_char(message_window, ord(character))
            finally:
                _sent("松开")
        else:
            encoded = character.encode("utf-16-le")
            for index in range(0, len(encoded), 2):
                scan = int.from_bytes(encoded[index:index + 2], "little")
                try:
                    _send_input(_unicode_input(scan, 0))
                finally:
                    _send_input(_unicode_input(scan, _KEYEVENTF_KEYUP))
            # 让输入队列先处理非 BMP 字符，再继续投递后续 WM_CHAR。
            time.sleep(0.02)
        if effective_interval_ms:
            time.sleep(effective_interval_ms / 1000)
_ALLOWED_FIELDS = {
    "press": {"mode", "key", "wait_ms"},
    "hotkey": {"mode", "keys", "wait_ms"},
    "type": {"mode", "text", "interval_ms", "wait_ms"},
    "sleep": {"mode", "ms", "wait_ms"},
}


def _prepare_operation(value: Any, config: dict[str, int]) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise _ToolError("keyboard/invalid-parameters", "value 必须是对象")

    mode = value.get("mode")
    if not isinstance(mode, str) or mode == "":
        raise _ToolError("keyboard/invalid-mode", "mode 必须是非空字符串")
    if mode not in _ALLOWED_FIELDS:
        raise _ToolError(
            "keyboard/invalid-mode",
            f"不支持的键盘模式：{mode}；一次调用只允许 press、hotkey、type 或 sleep",
        )

    unknown_fields = set(value) - _ALLOWED_FIELDS[mode]
    if unknown_fields:
        raise _ToolError(
            "keyboard/invalid-parameters",
            f"模式 {mode} 包含未知字段：{sorted(unknown_fields)}",
        )

    wait_ms = _number(value.get("wait_ms", 0), "wait_ms", 0)

    if mode == "press":
        key = value.get("key")
        _vk_for_key(key)
        return {"op": "press", "key": key, "wait_ms": wait_ms}

    if mode == "hotkey":
        keys = value.get("keys")
        if not isinstance(keys, list) or len(keys) == 0:
            raise _ToolError("keyboard/invalid-hotkey", "keys 必须是非空数组")
        for key in keys:
            _vk_for_key(key)
        return {"op": "hotkey", "keys": keys, "wait_ms": wait_ms}

    if mode == "type":
        text = value.get("text")
        if not isinstance(text, str):
            raise _ToolError("keyboard/invalid-text", "text 必须是字符串")
        interval_ms = _number(
            value.get("interval_ms", config["type_interval_ms"]),
            "interval_ms",
            0,
        )
        return {
            "op": "type",
            "text": text,
            "interval_ms": interval_ms,
            "wait_ms": wait_ms,
        }

    sleep_ms = _number(value.get("ms"), "ms", 0)
    return {"op": "sleep", "ms": sleep_ms, "wait_ms": wait_ms}


def _run_operation(operation: dict[str, Any], config: dict[str, int]) -> None:
    mode = operation["op"]
    if mode == "press":
        _press_key(operation["key"], config["press_hold_ms"])
    elif mode == "hotkey":
        _hotkey(
            operation["keys"],
            config["hotkey_key_interval_ms"],
            config["hotkey_hold_ms"],
        )
    elif mode == "type":
        _type_text(
            operation["text"],
            operation["interval_ms"],
            config["press_hold_ms"],
        )
    elif mode == "sleep":
        time.sleep(operation["ms"] / 1000)

    wait_ms = operation["wait_ms"]
    if wait_ms:
        time.sleep(wait_ms / 1000)


def execute(value: dict[str, Any], *, observer=None) -> dict[str, Any]:
    """执行一个键盘操作并返回结果。

    Args:
        value: 单操作描述对象，必须包含 mode，支持 press、hotkey、type、sleep。
        observer: 可选的观测器，提供 sent(event) 和 command(index, operation)
            接口，用于测试和记录。

    Returns:
        统一工具结果。成功时包含 mode、单条 executed 明细和 elapsed_ms；
        失败时返回 keyboard/... 错误码。
    """
    token = _INPUT_OBSERVER.set(observer)
    try:
        config = _load_config()
        operation = _prepare_operation(value, config)

        started = time.perf_counter()
        command_started = time.perf_counter()
        context = (
            observer.command(0, operation)
            if observer is not None
            else nullcontext()
        )
        with _INPUT_LOCK:
            with context:
                _run_operation(operation, config)

        command_elapsed_ms = round((time.perf_counter() - command_started) * 1000, 2)
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        return _ok({
            "mode": operation["op"],
            "executed": [
                {
                    "index": 0,
                    "op": operation["op"],
                    "elapsed_ms": command_elapsed_ms,
                }
            ],
            "elapsed_ms": elapsed_ms,
        })
    except _ToolError as error:
        return _fail(error.code, error.message)
    except Exception as error:
        return _fail("keyboard/internal-error", f"{type(error).__name__}: {error}")
    finally:
        _INPUT_OBSERVER.reset(token)
