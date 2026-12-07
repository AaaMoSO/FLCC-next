"""区域框选模块。

对外只暴露 ``region_selection`` 一个可调用函数。调用后允许用户进行一次
Windows 桌面区域框选；选中后在独立线程中保持边框显示，并把最新结果强制
写入目标 region.json 文件。
"""

from __future__ import annotations

import ctypes as C
import json
import os
import queue
import threading
import time
from contextlib import ExitStack
from ctypes import wintypes as W
from pathlib import Path
from typing import Any

_BASE_CONFIG_PATH = Path(__file__).with_name("基础配置.json")
_PRIORITY_CONFIG_PATH = Path(__file__).with_name("优先配置.json")
__all__ = ["region_selection"]


DEFAULT_BORDER_WIDTH = 3
WS_POPUP = 0x80000000
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_NOACTIVATE = 0x08000000
OVERLAY_STYLE = WS_EX_LAYERED | 0x00000008 | 0x00000080  # TOPMOST | TOOLWINDOW
CONTROL_STYLE = 0x00CA0000  # WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX
CHILD_STYLE = 0x50000000  # WS_CHILD | WS_VISIBLE
WM_PAINT, WM_CLOSE, WM_ERASEBKGND, WM_SETCURSOR = 0x0F, 0x10, 0x14, 0x20
WM_KEYDOWN, WM_COMMAND = 0x100, 0x111
WM_MOUSEMOVE, WM_LBUTTONDOWN, WM_LBUTTONUP = 0x200, 0x201, 0x202
WM_CAPTURECHANGED = 0x215
WM_QUIT = 0x12
END_BUTTON = 101

user32 = C.WinDLL("user32", use_last_error=True)
gdi32 = C.WinDLL("gdi32", use_last_error=True)
kernel32 = C.WinDLL("kernel32", use_last_error=True)
WindowProc = C.WINFUNCTYPE(C.c_ssize_t, W.HWND, W.UINT, W.WPARAM, W.LPARAM)


class _WindowClass(C.Structure):
    _fields_ = [
        ("style", W.UINT), ("procedure", WindowProc),
        ("class_extra", C.c_int), ("window_extra", C.c_int),
        ("instance", W.HINSTANCE), ("icon", W.HICON), ("cursor", W.HANDLE),
        ("background", W.HBRUSH), ("menu", W.LPCWSTR), ("name", W.LPCWSTR),
    ]


class _Paint(C.Structure):
    _fields_ = [
        ("dc", W.HDC), ("erase", W.BOOL), ("rect", W.RECT),
        ("restore", W.BOOL), ("update", W.BOOL), ("reserved", W.BYTE * 32),
    ]


def _signature(library, name, result, *arguments):
    function = getattr(library, name)
    function.restype = result
    function.argtypes = arguments


# 显式声明 HWND、HDC 和消息参数的宽度，兼容 32 和 64 位 Python。
_signature(kernel32, "GetModuleHandleW", W.HMODULE, W.LPCWSTR)
_signature(user32, "RegisterClassW", W.ATOM, C.POINTER(_WindowClass))
_signature(user32, "UnregisterClassW", W.BOOL, W.LPCWSTR, W.HINSTANCE)
_signature(user32, "CreateWindowExW", W.HWND, W.DWORD, W.LPCWSTR, W.LPCWSTR, W.DWORD,
           C.c_int, C.c_int, C.c_int, C.c_int, W.HWND, W.HMENU, W.HINSTANCE, W.LPVOID)
_signature(user32, "DefWindowProcW", C.c_ssize_t, W.HWND, W.UINT, W.WPARAM, W.LPARAM)
_signature(user32, "DestroyWindow", W.BOOL, W.HWND)
_signature(user32, "ShowWindow", W.BOOL, W.HWND, C.c_int)
_signature(user32, "SetWindowPos", W.BOOL, W.HWND, W.HWND, C.c_int, C.c_int, C.c_int, C.c_int, W.UINT)
_signature(user32, "SetWindowLongW", W.LONG, W.HWND, C.c_int, W.LONG)
_signature(user32, "SetLayeredWindowAttributes", W.BOOL, W.HWND, W.COLORREF, W.BYTE, W.DWORD)
_signature(user32, "GetSystemMetrics", C.c_int, C.c_int)
_signature(user32, "GetForegroundWindow", W.HWND)
_signature(user32, "SetForegroundWindow", W.BOOL, W.HWND)
_signature(user32, "SetFocus", W.HWND, W.HWND)
_signature(user32, "SetCapture", W.HWND, W.HWND)
_signature(user32, "ReleaseCapture", W.BOOL)
_signature(user32, "LoadCursorW", W.HANDLE, W.HINSTANCE, W.LPVOID)
_signature(user32, "SetCursor", W.HANDLE, W.HANDLE)
_signature(user32, "GetCursorPos", W.BOOL, C.POINTER(W.POINT))
_signature(user32, "BeginPaint", W.HDC, W.HWND, C.POINTER(_Paint))
_signature(user32, "EndPaint", W.BOOL, W.HWND, C.POINTER(_Paint))
_signature(user32, "InvalidateRect", W.BOOL, W.HWND, C.POINTER(W.RECT), W.BOOL)
_signature(user32, "UpdateWindow", W.BOOL, W.HWND)
_signature(user32, "FillRect", C.c_int, W.HDC, C.POINTER(W.RECT), W.HBRUSH)
_signature(user32, "FrameRect", C.c_int, W.HDC, C.POINTER(W.RECT), W.HBRUSH)
_signature(user32, "DrawTextW", C.c_int, W.HDC, W.LPCWSTR, C.c_int, C.POINTER(W.RECT), W.UINT)
_signature(user32, "GetMessageW", C.c_int, C.POINTER(W.MSG), W.HWND, W.UINT, W.UINT)
_signature(user32, "PeekMessageW", W.BOOL, C.POINTER(W.MSG), W.HWND, W.UINT, W.UINT, W.UINT)
_signature(user32, "PostMessageW", W.BOOL, W.HWND, W.UINT, W.WPARAM, W.LPARAM)
_signature(user32, "TranslateMessage", W.BOOL, C.POINTER(W.MSG))
_signature(user32, "DispatchMessageW", C.c_ssize_t, C.POINTER(W.MSG))
_signature(user32, "PostQuitMessage", None, C.c_int)
_signature(user32, "SendMessageW", C.c_ssize_t, W.HWND, W.UINT, W.WPARAM, W.LPARAM)
_signature(gdi32, "CreateFontW", W.HFONT, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int,
           W.DWORD, W.DWORD, W.DWORD, W.DWORD, W.DWORD, W.DWORD, W.DWORD, W.DWORD, W.LPCWSTR)
_signature(gdi32, "GetStockObject", W.HGDIOBJ, C.c_int)
_signature(gdi32, "CreateSolidBrush", W.HBRUSH, W.COLORREF)
_signature(gdi32, "DeleteObject", W.BOOL, W.HGDIOBJ)
_signature(gdi32, "SelectObject", W.HGDIOBJ, W.HDC, W.HGDIOBJ)
_signature(gdi32, "SetTextColor", W.COLORREF, W.HDC, W.COLORREF)
_signature(gdi32, "SetBkMode", C.c_int, W.HDC, C.c_int)


def _required(value):
    if not value:
        raise C.WinError(C.get_last_error())
    return value


class _Picker:
    def __init__(self, publish, resources, border_width, border_color, preset_region):
        self.publish = publish
        self.resources = resources
        self.border_width = border_width
        self.preset_region = preset_region
        self.control = None
        self.window_class = f"FasterLLM.RegionPicker.{id(self)}"
        self.instance = _required(kernel32.GetModuleHandleW(None))
        self.previous_focus = user32.GetForegroundWindow()
        self.left, self.top, self.width, self.height = (
            user32.GetSystemMetrics(i) for i in (76, 77, 78, 79)
        )
        self.origin = (self.left, self.top)
        self.start = self.bounds = self.overlay = None
        self.confirmed = False
        self.error = None
        self.published = False
        self.black = gdi32.GetStockObject(4)  # BLACK_BRUSH，同时用作选定后的透明色。
        self.font = gdi32.GetStockObject(17)  # DEFAULT_GUI_FONT
        dpi = getattr(user32, "GetDpiForSystem", lambda: 96)()
        self.guide_font = gdi32.CreateFontW(-round(14 * dpi / 72), 0, 0, 0, 400,
                                           0, 0, 0, 1, 0, 0, 5, 0, "Inter")
        if self.guide_font:
            resources.callback(gdi32.DeleteObject, self.guide_font)
        self.red = _required(gdi32.CreateSolidBrush(border_color))
        resources.callback(gdi32.DeleteObject, self.red)
        self.cross = _required(user32.LoadCursorW(None, 32515))
        self.procedure = WindowProc(self._on_message)
        cls = _WindowClass(procedure=self.procedure, instance=self.instance,
                           cursor=user32.LoadCursorW(None, 32512), background=16, name=self.window_class)
        _required(user32.RegisterClassW(C.byref(cls)))
        resources.callback(user32.UnregisterClassW, self.window_class, self.instance)

    def _window(self, ex_style, class_name, title, style, x, y, width, height, parent=None, item=None):
        hwnd = _required(user32.CreateWindowExW(ex_style, class_name, title, style, x, y,
                                               width, height, parent, item, self.instance, None))
        if parent is None:
            self.resources.callback(user32.DestroyWindow, hwnd)
        return hwnd

    def run(self):
        self.overlay = self._window(OVERLAY_STYLE, self.window_class, "拖动框选区域", WS_POPUP,
                                    self.left, self.top, self.width, self.height)
        _required(user32.SetLayeredWindowAttributes(self.overlay, 0, 100, 2))  # LWA_ALPHA
        user32.ShowWindow(self.overlay, 5)
        user32.SetForegroundWindow(self.overlay)
        user32.SetFocus(self.overlay)

        if self.preset_region is not None:
            left = self.preset_region["left"]
            top = self.preset_region["top"]
            right = left + self.preset_region["width"]
            bottom = top + self.preset_region["height"]
            self.start = (left, top)
            self.bounds = (left, top, right, bottom)
            self._finish()

        message = W.MSG()
        while not self.stop_event.is_set():
            if user32.PeekMessageW(C.byref(message), None, 0, 0, 1):
                if message.message == WM_QUIT:
                    break
                if message.message == WM_KEYDOWN and message.wParam == 0x1B and not self.confirmed:
                    break
                user32.TranslateMessage(C.byref(message))
                user32.DispatchMessageW(C.byref(message))
            else:
                time.sleep(0.01)
        if self.error is not None:
            raise self.error

    def _point(self, lparam):
        # 鼠标消息携带事件发生时的客户区坐标。超宽桌面超过 16 位消息坐标时读取光标。
        if self.width > 32767 or self.height > 32767:
            point = W.POINT()
            _required(user32.GetCursorPos(C.byref(point)))
            x, y = point.x, point.y
        else:
            x = self.left + C.c_int16(lparam & 0xffff).value
            y = self.top + C.c_int16((lparam >> 16) & 0xffff).value
        return (max(self.left, min(x, self.left + self.width - 1)),
                max(self.top, min(y, self.top + self.height - 1)))

    def _update_bounds(self, point):
        x, y = point
        start_x, start_y = self.start
        self.bounds = (min(x, start_x), min(y, start_y), max(x, start_x) + 1, max(y, start_y) + 1)
        user32.InvalidateRect(self.overlay, None, False)

    def _paint(self, hwnd):
        paint = _Paint()
        dc = _required(user32.BeginPaint(hwnd, C.byref(paint)))
        try:
            user32.FillRect(dc, C.byref(paint.rect), self.black)
            if self.bounds is None:
                rect = W.RECT(-self.left, 36 - self.top, user32.GetSystemMetrics(0) - self.left, 105 - self.top)
                gdi32.SelectObject(dc, self.guide_font or self.font)
                gdi32.SetTextColor(dc, 0xFFFFFF)
                gdi32.SetBkMode(dc, 1)
                user32.DrawTextW(dc, "拖动鼠标左键框选   ·   Esc 取消\n选定后，从任务栏关闭「区域框选」即可退出",
                                 -1, C.byref(rect), 1)  # DT_CENTER
            else:
                left, top, right, bottom = self.bounds
                ox, oy = self.origin
                for i in range(1, self.border_width + 1):
                    rect = W.RECT(left - ox - i, top - oy - i, right - ox + i, bottom - oy + i)
                    user32.FrameRect(dc, C.byref(rect), self.red)
        finally:
            user32.EndPaint(hwnd, C.byref(paint))

    def _finish(self):
        self.confirmed = True
        self.start = None
        user32.ReleaseCapture()
        left, top, right, bottom = self.bounds
        width, height = right - left, bottom - top
        self.origin = (left - self.border_width, top - self.border_width)
        _required(user32.SetWindowLongW(self.overlay, -20, OVERLAY_STYLE | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE))
        _required(user32.SetLayeredWindowAttributes(self.overlay, 0, 255, 1 | 2))  # 透明黑底，红边不透明。
        _required(user32.SetWindowPos(self.overlay, -1, *self.origin, width + 2 * self.border_width,
                                      height + 2 * self.border_width, 0x0010 | 0x0020))
        user32.InvalidateRect(self.overlay, None, False)
        _required(user32.UpdateWindow(self.overlay))
        self._show_control(left, top, width, height)
        if self.previous_focus:
            user32.SetForegroundWindow(self.previous_focus)
        self.published = True
        self.publish({"left": left, "top": top, "width": width, "height": height})

    def _show_control(self, left, top, width, height):
        control = self._window(0, self.window_class, "区域框选", CONTROL_STYLE,
                               -2147483648, 0, 360, 135)  # CW_USEDEFAULT
        self.control = control
        status = self._window(0, "STATIC", f"左上角 ({left}, {top})     大小 {width} × {height} 像素",
                              CHILD_STYLE | 1, 5, 13, 336, 25, control)  # SS_CENTER
        button = self._window(0, "BUTTON", "结束框选", CHILD_STYLE | 0x10000,
                              114, 47, 118, 30, control, END_BUTTON)
        for child in (status, button):
            user32.SendMessageW(child, 0x30, self.font, 1)  # WM_SETFONT
        user32.ShowWindow(control, 7)  # SW_SHOWMINNOACTIVE，任务栏提供关闭入口。

    def request_close(self):
        event = getattr(self, "stop_event", None)
        if event is not None:
            event.set()
        target = self.control or self.overlay
        if target:
            user32.PostMessageW(target, WM_CLOSE, 0, 0)

    def _on_message(self, hwnd, message, wparam, lparam):
        # ctypes 回调不能直接向消息循环抛异常，先退出循环再交给入口处理。
        try:
            if message == WM_CLOSE or (message == WM_COMMAND and (wparam & 0xffff) == END_BUTTON):
                user32.PostQuitMessage(0)
                return 0
            if hwnd == self.overlay:
                if message == WM_PAINT:
                    self._paint(hwnd)
                    return 0
                if message == WM_ERASEBKGND:
                    return 1
                if not self.confirmed:
                    return self._selection_message(hwnd, message, wparam, lparam)
        except Exception as error:
            self.error = error
            user32.PostQuitMessage(1)
            return 0
        return user32.DefWindowProcW(hwnd, message, wparam, lparam)

    def _selection_message(self, hwnd, message, wparam, lparam):
        if message == WM_SETCURSOR:
            user32.SetCursor(self.cross)
            return 1
        if message == WM_LBUTTONDOWN:
            self.start = self._point(lparam)
            user32.SetCapture(hwnd)
            self._update_bounds(self.start)
            return 0
        if self.start is not None:
            if message in (WM_MOUSEMOVE, WM_LBUTTONUP):
                self._update_bounds(self._point(lparam))
                if message == WM_LBUTTONUP:
                    self._finish()
                return 0
            if message == WM_CAPTURECHANGED:
                self.start = self.bounds = None
                user32.InvalidateRect(hwnd, None, False)
                return 0
        return user32.DefWindowProcW(hwnd, message, wparam, lparam)


def _run_picker(publish, border_width, border_color, preset_region, stop_event):
    with ExitStack() as resources:
        picker = _Picker(publish, resources, border_width, border_color, preset_region)
        picker.stop_event = stop_event
        _set_active_picker(picker)
        try:
            picker.run()
        finally:
            _clear_active_picker(picker)

_ACTIVE_LOCK = threading.Lock()
_ACTIVE_PICKER = None
_ACTIVE_THREAD = None


def _set_active_picker(picker):
    global _ACTIVE_PICKER, _ACTIVE_THREAD
    with _ACTIVE_LOCK:
        _ACTIVE_PICKER = picker
        _ACTIVE_THREAD = threading.current_thread()


def _clear_active_picker(picker):
    global _ACTIVE_PICKER, _ACTIVE_THREAD
    with _ACTIVE_LOCK:
        if _ACTIVE_PICKER is picker:
            _ACTIVE_PICKER = None
            _ACTIVE_THREAD = None


def _stop_active_picker() -> None:
    with _ACTIVE_LOCK:
        picker = _ACTIVE_PICKER
        thread = _ACTIVE_THREAD
    if picker is not None:
        try:
            picker.request_close()
        except Exception:
            pass
    if thread is not None and thread.is_alive() and thread is not threading.current_thread():
        thread.join(timeout=1.0)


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
        raise RuntimeError(f"无法读取区域框选配置文件：{config_path}") from exc
    if not isinstance(loaded, dict):
        raise ValueError("区域框选配置文件根节点必须是 JSON 对象")

    border_width = loaded.get("border_width", DEFAULT_BORDER_WIDTH)
    if not isinstance(border_width, int) or isinstance(border_width, bool) or border_width < 1:
        raise ValueError("border_width 必须是大于等于 1 的整数")

    region_folder = loaded.get("region_folder", "")
    if not isinstance(region_folder, str):
        raise ValueError("region_folder 必须是字符串")

    region_filename = loaded.get("region_filename", "region.json")
    if not isinstance(region_filename, str) or not region_filename.strip():
        raise ValueError("region_filename 必须是非空字符串")

    return {
        "border_color": _parse_color(loaded.get("border_color", "#FF0000")),
        "border_width": border_width,
        "region_folder": region_folder,
        "region_filename": region_filename.strip(),
    }


def _parse_color(value: Any) -> int:
    names = {
        "red": (255, 0, 0),
        "green": (0, 128, 0),
        "blue": (0, 0, 255),
        "yellow": (255, 255, 0),
        "white": (255, 255, 255),
        "black": (0, 0, 0),
        "orange": (255, 165, 0),
        "purple": (128, 0, 128),
    }
    if isinstance(value, str):
        text = value.strip().lower()
        if text in names:
            r, g, b = names[text]
        else:
            if text.startswith("#"):
                text = text[1:]
            if len(text) != 6:
                raise ValueError("border_color 必须是 #RRGGBB 或 RGB 三元组")
            try:
                r, g, b = (int(text[i:i + 2], 16) for i in (0, 2, 4))
            except ValueError as exc:
                raise ValueError("border_color 必须包含合法的十六进制颜色") from exc
    elif isinstance(value, (list, tuple)) and len(value) == 3:
        channels = list(value)
        if any(isinstance(c, bool) or not isinstance(c, int) or not 0 <= c <= 255 for c in channels):
            raise ValueError("border_color 的 RGB 分量必须是 0 到 255 的整数")
        r, g, b = channels
    else:
        raise ValueError("border_color 必须是 #RRGGBB、颜色名或 RGB 三元组")
    return r | (g << 8) | (b << 16)


def _normalize_region(value: Any) -> dict[str, int]:
    if not isinstance(value, dict):
        raise ValueError("region 必须是对象")
    data = value.get("region", value)
    if not isinstance(data, dict):
        raise ValueError("region 必须包含 region 对象")
    try:
        left = int(round(float(data["left"])))
        top = int(round(float(data["top"])))
        width = int(round(float(data["width"])))
        height = int(round(float(data["height"])))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("region 必须包含 left/top/width/height 数字字段") from exc
    if width <= 0 or height <= 0:
        raise ValueError("region 的 width/height 必须大于 0")
    return {"left": left, "top": top, "width": width, "height": height}


def _resolve_target_path(folder_value: str | Path, filename: str) -> Path:
    if isinstance(folder_value, Path):
        folder = folder_value.expanduser()
    elif isinstance(folder_value, str):
        text = folder_value.strip()
        folder = Path.cwd() if not text else Path(text).expanduser()
    else:
        raise ValueError("region_folder 必须是字符串或 Path")
    if not folder.is_absolute():
        folder = (Path.cwd() / folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)

    name = filename.strip()
    if Path(name).name != name:
        raise ValueError("region_filename 只能是文件名，不能包含目录")
    if not name.lower().endswith(".json"):
        name += ".json"
    return folder / name


def _write_region(target_path: Path, region: dict[str, int]) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = target_path.with_name(
        f".{target_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    try:
        temporary.write_text(
            json.dumps({"region": region}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        os.replace(temporary, target_path)
    finally:
        temporary.unlink(missing_ok=True)


def _enable_physical_pixels() -> None:
    try:
        per_monitor_v2 = C.c_void_p(-4)
        if user32.SetProcessDpiAwarenessContext(per_monitor_v2):
            return
        if user32.SetThreadDpiAwarenessContext(per_monitor_v2):
            return
    except AttributeError:
        pass
    try:
        C.windll.shcore.SetProcessDpiAwareness(2)
    except (AttributeError, OSError):
        user32.SetProcessDPIAware()


def _picker_worker(
    target_path: Path,
    border_width: int,
    border_color: int,
    preset_region: dict[str, int] | None,
    stop_event: threading.Event,
    result_queue: queue.Queue,
    published_event: threading.Event,
) -> None:
    def publish(region: dict[str, int]) -> None:
        _write_region(target_path, region)
        published_event.set()
        result_queue.put(("ok", region))

    try:
        _enable_physical_pixels()
        _run_picker(publish, border_width, border_color, preset_region, stop_event)
        if not published_event.is_set():
            result_queue.put(("cancelled", "用户取消了区域框选"))
    except Exception as error:
        result_queue.put(("error", f"{type(error).__name__}: {error}"))


def region_selection(
    border_color: str | list[int] | tuple[int, int, int] | None = None,
    border_width: int | None = None,
    region: dict[str, Any] | None = None,
    region_folder: str | Path | None = None,
    region_filename: str | None = None,
) -> dict[str, int]:
    """进行一次区域框选并强制覆写目标 region 文件。

    Args:
        border_color: 选框边框颜色，支持 #RRGGBB、颜色名或 RGB 三元组。
        border_width: 边框宽度，必须大于等于 1。
        region: 可选预设选区，格式与 region 文件中的 region 对象一致，
            传入后跳过人工框选。
        region_folder: region 文件目标文件夹；省略时使用配置。
        region_filename: region 文件名；省略时使用配置。

    Returns:
        选中区域对象：{"left": int, "top": int, "width": int, "height": int}。

    Raises:
        ValueError: 参数或配置非法。
        RuntimeError: 配置读取、文件写入、窗口创建或用户取消导致失败。
    """
    config = _load_config()
    effective_color = _parse_color(border_color) if border_color is not None else config["border_color"]
    effective_width = border_width if border_width is not None else config["border_width"]
    if not isinstance(effective_width, int) or isinstance(effective_width, bool) or effective_width < 1:
        raise ValueError("border_width 必须是大于等于 1 的整数")
    effective_folder = region_folder if region_folder is not None else config["region_folder"]
    effective_filename = region_filename if region_filename is not None else config["region_filename"]
    if not isinstance(effective_filename, str) or not effective_filename.strip():
        raise ValueError("region_filename 必须是非空字符串")

    preset_region = _normalize_region(region) if region is not None else None
    target_path = _resolve_target_path(effective_folder, effective_filename)

    _stop_active_picker()

    result_queue: queue.Queue = queue.Queue()
    published_event = threading.Event()
    stop_event = threading.Event()
    worker = threading.Thread(
        target=_picker_worker,
        args=(
            target_path,
            effective_width,
            effective_color,
            preset_region,
            stop_event,
            result_queue,
            published_event,
        ),
        daemon=True,
        name="region-selection-display",
    )
    worker.start()

    try:
        status, payload = result_queue.get()
    except KeyboardInterrupt:
        stop_event.set()
        _stop_active_picker()
        worker.join(timeout=1.0)
        raise

    if status == "ok":
        return payload

    stop_event.set()
    _stop_active_picker()
    worker.join(timeout=1.0)
    raise RuntimeError(payload)
