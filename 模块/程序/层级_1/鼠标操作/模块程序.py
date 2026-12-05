"""鼠标操作模块。

模块对外只暴露 ``execute`` 一个可调用函数，一次调用只执行一个鼠标动作。
支持 move、click、double_click、right_click、middle_click、drag、scroll、sleep。
"""

from __future__ import annotations

import ctypes
import json
import math
import sys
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
_INPUT_OBSERVER = ContextVar("mouse_input_observer", default=None)
_INPUT_LOCK = threading.RLock()

_MOUSEEVENTF_LEFTDOWN = 0x0002
_MOUSEEVENTF_LEFTUP = 0x0004
_MOUSEEVENTF_RIGHTDOWN = 0x0008
_MOUSEEVENTF_RIGHTUP = 0x0010
_MOUSEEVENTF_MIDDLEDOWN = 0x0020
_MOUSEEVENTF_MIDDLEUP = 0x0040
_MOUSEEVENTF_WHEEL = 0x0800
_MOUSEEVENTF_HWHEEL = 0x1000

_user32 = ctypes.windll.user32 if sys.platform == "win32" else None
_DPI_READY = False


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
    "click_hold_ms",
    "multi_click_interval_ms",
    "drag_hold_ms",
)


def _load_config() -> dict[str, Any]:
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
            "mouse/config-error",
            f"无法读取鼠标配置文件：{config_path}",
        ) from exc

    if not isinstance(loaded, dict):
        raise _ToolError("mouse/invalid-config", "鼠标配置文件根节点必须是 JSON 对象")

    config: dict[str, Any] = {}
    for key in _CONFIG_KEYS:
        value = loaded.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise _ToolError(
                "mouse/invalid-config",
                f"{key} 必须是大于等于 0 的整数",
            )
        config[key] = value

    region_file = loaded.get("region_file", "")
    if not isinstance(region_file, str):
        raise _ToolError("mouse/invalid-config", "region_file 必须是字符串")
    config["region_file"] = region_file.strip()
    return config


def _sent(event: str) -> None:
    observer = _INPUT_OBSERVER.get()
    if observer is not None:
        observer.sent(event)


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _ToolError("mouse/invalid-parameter", f"{name} 必须是数字")
    if isinstance(value, float) and not math.isfinite(value):
        raise _ToolError("mouse/invalid-parameter", f"{name} 必须是有限数字")
    return float(value)


def _int(value: Any, name: str, minimum: int | None = None) -> int:
    result = int(round(_number(value, name)))
    if minimum is not None and result < minimum:
        raise _ToolError(
            "mouse/invalid-parameter",
            f"{name} 必须大于等于 {minimum}",
        )
    return result
def _ensure_dpi_awareness() -> None:
    global _DPI_READY
    if _user32 is None:
        raise _ToolError("mouse/unsupported-platform", "鼠标操作需要 Windows")
    if _DPI_READY:
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            _user32.SetProcessDPIAware()
        except Exception:
            pass
    _DPI_READY = True


def _region_from_value(
    value: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, float] | None:
    if "region" in value and value["region"] is not None:
        raw = value["region"]
    else:
        raw = config.get("region_file", "")
        if not raw:
            return None
    if isinstance(raw, str) and raw.strip() != "":
        path = Path(raw).expanduser().resolve()
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except Exception as error:
            raise _ToolError(
                "mouse/invalid-region",
                f"无法读取 region 文件：{error}",
            ) from error
    elif isinstance(raw, dict):
        data = raw
    else:
        raise _ToolError("mouse/invalid-region", "region 必须是路径或对象")

    region = data.get("region", data) if isinstance(data, dict) else None
    if not isinstance(region, dict):
        raise _ToolError("mouse/invalid-region", "region 对象缺失")
    try:
        left = float(region["left"])
        top = float(region["top"])
        width = float(region["width"])
        height = float(region["height"])
    except (KeyError, TypeError, ValueError) as error:
        raise _ToolError(
            "mouse/invalid-region",
            "region 必须包含 left/top/width/height",
        ) from error
    if not all(math.isfinite(item) for item in (left, top, width, height)):
        raise _ToolError("mouse/invalid-region", "region 字段必须是有限数字")
    if width <= 0 or height <= 0:
        raise _ToolError("mouse/invalid-region", "region 的 width/height 必须大于 0")
    return {"left": left, "top": top, "width": width, "height": height}


def _screen_bounds() -> tuple[int, int, int, int]:
    if _user32 is None:
        raise _ToolError("mouse/unsupported-platform", "鼠标操作需要 Windows")
    left = int(_user32.GetSystemMetrics(76))
    top = int(_user32.GetSystemMetrics(77))
    width = int(_user32.GetSystemMetrics(78))
    height = int(_user32.GetSystemMetrics(79))
    if width <= 0 or height <= 0:
        left = 0
        top = 0
        width = int(_user32.GetSystemMetrics(0))
        height = int(_user32.GetSystemMetrics(1))
    return left, top, width, height


def _cursor_position() -> tuple[int, int]:
    if _user32 is None:
        raise _ToolError("mouse/unsupported-platform", "鼠标操作需要 Windows")
    point = wintypes.POINT()
    if _user32.GetCursorPos(ctypes.byref(point)) == 0:
        raise _ToolError("mouse/cursor-failed", "GetCursorPos 失败")
    return int(point.x), int(point.y)


def _resolve_point(
    command: dict[str, Any],
    region: dict[str, float] | None,
    strict_region: bool,
    key: str = "relative",
) -> tuple[int, int]:
    relative = command.get(key)
    if not isinstance(relative, (list, tuple)) or len(relative) != 2:
        raise _ToolError("mouse/invalid-coordinate", f"{key} 必须是 [x, y]")
    if region is None:
        raise _ToolError("mouse/invalid-coordinate", f"{key} 需要提供 region")
    rx = _number(relative[0], f"{key} x")
    ry = _number(relative[1], f"{key} y")
    if not (0.0 <= rx <= 1.0 and 0.0 <= ry <= 1.0):
        raise _ToolError("mouse/invalid-coordinate", f"{key} 坐标必须在 [0, 1] 内")

    x = int(round(region["left"] + max(0.0, region["width"] - 1) * rx))
    y = int(round(region["top"] + max(0.0, region["height"] - 1) * ry))

    screen_left, screen_top, screen_width, screen_height = _screen_bounds()
    if not (
        screen_left <= x < screen_left + screen_width
        and screen_top <= y < screen_top + screen_height
    ):
        raise _ToolError(
            "mouse/click-outside-screen",
            f"坐标超出屏幕范围：({x}, {y})",
        )

    if strict_region:
        left = region["left"]
        top = region["top"]
        right = left + region["width"]
        bottom = top + region["height"]
        if not (left <= x < right and top <= y < bottom):
            raise _ToolError(
                "mouse/click-outside-region",
                f"坐标超出选定区域：({x}, {y})",
            )
    return x, y
def _move_to(x: int, y: int, duration_ms: int = 0) -> None:
    if _user32 is None:
        raise _ToolError("mouse/unsupported-platform", "鼠标操作需要 Windows")
    if duration_ms <= 0:
        if _user32.SetCursorPos(x, y) == 0:
            raise _ToolError("mouse/move-failed", f"SetCursorPos 失败：({x}, {y})")
        _sent("移动")
        return

    start_x, start_y = _cursor_position()
    steps = max(1, min(120, duration_ms // 10))
    for index in range(1, steps + 1):
        ratio = index / steps
        nx = int(round(start_x + (x - start_x) * ratio))
        ny = int(round(start_y + (y - start_y) * ratio))
        if _user32.SetCursorPos(nx, ny) == 0:
            raise _ToolError("mouse/move-failed", f"SetCursorPos 失败：({nx}, {ny})")
        _sent("移动")
        time.sleep(max(0.001, duration_ms / 1000 / steps))


def _button_flags(button: Any) -> tuple[int, int]:
    if not isinstance(button, str):
        raise _ToolError("mouse/invalid-button", "button 必须是字符串")
    normalized = button.lower()
    if normalized == "left":
        return _MOUSEEVENTF_LEFTDOWN, _MOUSEEVENTF_LEFTUP
    if normalized == "right":
        return _MOUSEEVENTF_RIGHTDOWN, _MOUSEEVENTF_RIGHTUP
    if normalized == "middle":
        return _MOUSEEVENTF_MIDDLEDOWN, _MOUSEEVENTF_MIDDLEUP
    raise _ToolError("mouse/invalid-button", f"未知鼠标按钮：{button}")


def _click(
    operation: dict[str, Any],
    region: dict[str, float] | None,
    strict_region: bool,
    config: dict[str, Any],
) -> None:
    if "relative" in operation:
        x, y = _resolve_point(operation, region, strict_region)
        _move_to(x, y, _int(operation.get("move_ms", 0), "move_ms", 0))

    mode = operation["op"]
    if mode == "double_click":
        button = operation.get("button", "left")
        clicks = 2
    elif mode == "right_click":
        button = "right"
        clicks = 1
    elif mode == "middle_click":
        button = "middle"
        clicks = 1
    else:
        button = operation.get("button", "left")
        clicks = _int(operation.get("clicks", 1), "clicks", 1)

    down, up = _button_flags(button)
    interval_ms = _int(
        operation.get("interval_ms", config["multi_click_interval_ms"]),
        "interval_ms",
        0,
    )
    click_hold_ms = config["click_hold_ms"]

    for index in range(clicks):
        if _user32 is None:
            raise _ToolError("mouse/unsupported-platform", "鼠标操作需要 Windows")
        _user32.mouse_event(down, 0, 0, 0, 0)
        try:
            _sent("按下")
            if click_hold_ms:
                time.sleep(click_hold_ms / 1000)
        finally:
            _user32.mouse_event(up, 0, 0, 0, 0)
            _sent("松开")
        if index + 1 < clicks and interval_ms:
            time.sleep(interval_ms / 1000)

    wait_ms = _int(operation.get("wait_ms", 0), "wait_ms", 0)
    if wait_ms:
        time.sleep(wait_ms / 1000)


def _drag(
    operation: dict[str, Any],
    region: dict[str, float] | None,
    strict_region: bool,
    config: dict[str, int],
) -> None:
    if _user32 is None:
        raise _ToolError("mouse/unsupported-platform", "鼠标操作需要 Windows")
    end = _resolve_point(operation, region, strict_region, "to_relative")
    if "from_relative" in operation:
        start = _resolve_point(operation, region, strict_region, "from_relative")
    else:
        start = _cursor_position()
    duration_ms = _int(operation.get("duration_ms", 300), "duration_ms", 0)

    _move_to(start[0], start[1], 0)
    down, up = _button_flags(operation.get("button", "left"))
    _user32.mouse_event(down, 0, 0, 0, 0)
    try:
        _sent("按下")
        if config["drag_hold_ms"]:
            time.sleep(config["drag_hold_ms"] / 1000)
        _move_to(end[0], end[1], duration_ms)
    finally:
        _user32.mouse_event(up, 0, 0, 0, 0)
        _sent("松开")

    wait_ms = _int(operation.get("wait_ms", 0), "wait_ms", 0)
    if wait_ms:
        time.sleep(wait_ms / 1000)


def _scroll(operation: dict[str, Any]) -> None:
    if _user32 is None:
        raise _ToolError("mouse/unsupported-platform", "鼠标操作需要 Windows")
    amount = _int(operation.get("amount"), "amount")
    axis_value = operation.get("axis", "vertical")
    if not isinstance(axis_value, str):
        raise _ToolError("mouse/invalid-axis", "axis 必须是字符串")
    axis = axis_value.lower()
    if axis == "vertical":
        flag = _MOUSEEVENTF_WHEEL
    elif axis == "horizontal":
        flag = _MOUSEEVENTF_HWHEEL
    else:
        raise _ToolError("mouse/invalid-axis", f"未知滚动轴：{axis}")
    _user32.mouse_event(flag, 0, 0, amount, 0)
    _sent("滚轮")
    wait_ms = _int(operation.get("wait_ms", 0), "wait_ms", 0)
    if wait_ms:
        time.sleep(wait_ms / 1000)
_CLICK_FIELDS = {"relative", "button", "clicks", "interval_ms", "move_ms", "wait_ms"}
_MODE_FIELDS = {
    "move": {"mode", "region", "strict_region", "relative", "duration_ms"},
    "click": {"mode", "region", "strict_region"} | _CLICK_FIELDS,
    "double_click": {"mode", "region", "strict_region", "relative", "button", "interval_ms", "move_ms", "wait_ms"},
    "right_click": {"mode", "region", "strict_region", "relative", "interval_ms", "move_ms", "wait_ms"},
    "middle_click": {"mode", "region", "strict_region", "relative", "interval_ms", "move_ms", "wait_ms"},
    "drag": {"mode", "region", "strict_region", "from_relative", "to_relative", "duration_ms", "button", "wait_ms"},
    "scroll": {"mode", "amount", "axis", "wait_ms"},
    "sleep": {"mode", "ms"},
}


def _validate_relative(value: Any, name: str) -> None:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise _ToolError("mouse/invalid-coordinate", f"{name} 必须是 [x, y]")
    rx = _number(value[0], f"{name} x")
    ry = _number(value[1], f"{name} y")
    if not (0.0 <= rx <= 1.0 and 0.0 <= ry <= 1.0):
        raise _ToolError("mouse/invalid-coordinate", f"{name} 坐标必须在 [0, 1] 内")


def _prepare_operation(value: Any, config: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise _ToolError("mouse/invalid-parameters", "value 必须是对象")

    mode = value.get("mode")
    if not isinstance(mode, str) or mode == "":
        raise _ToolError("mouse/invalid-mode", "mode 必须是非空字符串")
    if mode not in _MODE_FIELDS:
        raise _ToolError(
            "mouse/invalid-mode",
            f"不支持的鼠标模式：{mode}",
        )

    unknown_fields = set(value) - _MODE_FIELDS[mode]
    if unknown_fields:
        raise _ToolError(
            "mouse/invalid-parameters",
            f"模式 {mode} 包含未知字段：{sorted(unknown_fields)}",
        )

    if "strict_region" in value and not isinstance(value["strict_region"], bool):
        raise _ToolError("mouse/invalid-parameters", "strict_region 必须是布尔值")

    operation = {
        key: item
        for key, item in value.items()
        if key not in {"mode", "region", "strict_region"}
    }
    operation["op"] = mode

    if mode == "move":
        if "relative" not in operation:
            raise _ToolError("mouse/invalid-coordinate", "move 缺少 relative")
        _validate_relative(operation["relative"], "relative")
        _int(operation.get("duration_ms", 0), "duration_ms", 0)

    elif mode in {"click", "double_click", "right_click", "middle_click"}:
        if "relative" in operation:
            _validate_relative(operation["relative"], "relative")
        if mode in {"click", "double_click"}:
            _button_flags(operation.get("button", "left"))
        if mode == "click":
            _int(operation.get("clicks", 1), "clicks", 1)
        _int(
            operation.get("interval_ms", config["multi_click_interval_ms"]),
            "interval_ms",
            0,
        )
        _int(operation.get("move_ms", 0), "move_ms", 0)
        _int(operation.get("wait_ms", 0), "wait_ms", 0)

    elif mode == "drag":
        if "to_relative" not in operation:
            raise _ToolError("mouse/invalid-coordinate", "drag 缺少 to_relative")
        _validate_relative(operation["to_relative"], "to_relative")
        if "from_relative" in operation:
            _validate_relative(operation["from_relative"], "from_relative")
        _button_flags(operation.get("button", "left"))
        _int(operation.get("duration_ms", 300), "duration_ms", 0)
        _int(operation.get("wait_ms", 0), "wait_ms", 0)

    elif mode == "scroll":
        if "amount" not in operation:
            raise _ToolError("mouse/invalid-parameter", "scroll 缺少 amount")
        _int(operation["amount"], "amount")
        axis = operation.get("axis", "vertical")
        if not isinstance(axis, str) or axis.lower() not in {"vertical", "horizontal"}:
            raise _ToolError("mouse/invalid-axis", f"未知滚动轴：{axis!r}")
        _int(operation.get("wait_ms", 0), "wait_ms", 0)

    elif mode == "sleep":
        if "ms" not in operation:
            raise _ToolError("mouse/invalid-parameter", "sleep 缺少 ms")
        _int(operation["ms"], "ms", 0)

    return operation


def _run_operation(
    operation: dict[str, Any],
    region: dict[str, float] | None,
    strict_region: bool,
    config: dict[str, Any],
) -> None:
    mode = operation["op"]
    if mode == "move":
        x, y = _resolve_point(operation, region, strict_region)
        _move_to(x, y, _int(operation.get("duration_ms", 0), "duration_ms", 0))
    elif mode in {"click", "double_click", "right_click", "middle_click"}:
        _click(operation, region, strict_region, config)
    elif mode == "drag":
        _drag(operation, region, strict_region, config)
    elif mode == "scroll":
        _scroll(operation)
    elif mode == "sleep":
        time.sleep(_int(operation["ms"], "ms", 0) / 1000)
def execute(value: dict[str, Any], *, observer=None) -> dict[str, Any]:
    """执行一个鼠标操作并返回结果。

    Args:
        value: 单操作描述对象，必须包含 mode。
        observer: 可选观测器，提供 sent(event) 和 command(index, operation)。

    Returns:
        统一工具结果。成功时包含 mode、单条 executed 明细、当前光标位置和
        elapsed_ms；失败时返回 mouse/... 错误码。
    """
    token = _INPUT_OBSERVER.set(observer)
    try:
        config = _load_config()
        operation = _prepare_operation(value, config)
        coordinate_modes = {
            "move",
            "click",
            "double_click",
            "right_click",
            "middle_click",
            "drag",
        }
        region = (
            _region_from_value(value, config)
            if operation["op"] in coordinate_modes
            else None
        )
        strict_region = value.get("strict_region", region is not None)
        if not isinstance(strict_region, bool):
            raise _ToolError("mouse/invalid-parameters", "strict_region 必须是布尔值")

        _ensure_dpi_awareness()
        started = time.perf_counter()
        command_started = time.perf_counter()
        context = (
            observer.command(0, operation)
            if observer is not None
            else nullcontext()
        )
        with _INPUT_LOCK:
            with context:
                _run_operation(operation, region, strict_region, config)

        command_elapsed_ms = round((time.perf_counter() - command_started) * 1000, 2)
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        cursor_x, cursor_y = _cursor_position()
        return _ok({
            "mode": operation["op"],
            "executed": [
                {
                    "index": 0,
                    "op": operation["op"],
                    "elapsed_ms": command_elapsed_ms,
                }
            ],
            "cursor": {"x": cursor_x, "y": cursor_y},
            "elapsed_ms": elapsed_ms,
        })
    except _ToolError as error:
        return _fail(error.code, error.message)
    except Exception as error:
        return _fail("mouse/internal-error", f"{type(error).__name__}: {error}")
    finally:
        _INPUT_OBSERVER.reset(token)