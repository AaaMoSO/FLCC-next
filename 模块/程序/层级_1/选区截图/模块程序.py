"""选区截图模块。

模块对外暴露 ``region_screenshot`` 和 ``grab_region_image``。
前者截取 region 选区并保存为图片；后者只在内存中返回 PIL 图片，不写磁盘。
"""

from __future__ import annotations

import ctypes
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image, ImageGrab

__all__ = ["region_screenshot", "grab_region_image"]

_BASE_CONFIG_PATH = Path(__file__).with_name("基础配置.json")
_PRIORITY_CONFIG_PATH = Path(__file__).with_name("优先配置.json")
_DPI_READY = False

_FORMATS = {
    "png": ("PNG", ".png"),
    "jpeg": ("JPEG", ".jpg"),
    "jpg": ("JPEG", ".jpg"),
    "bmp": ("BMP", ".bmp"),
    "gif": ("GIF", ".gif"),
    "webp": ("WEBP", ".webp"),
    "tif": ("TIFF", ".tiff"),
    "tiff": ("TIFF", ".tiff"),
}


def _enable_physical_pixels() -> None:
    global _DPI_READY
    if _DPI_READY:
        return
    try:
        per_monitor_v2 = ctypes.c_void_p(-4)
        user32 = ctypes.windll.user32
        if user32.SetProcessDpiAwarenessContext(per_monitor_v2):
            _DPI_READY = True
            return
        if user32.SetThreadDpiAwarenessContext(per_monitor_v2):
            _DPI_READY = True
            return
    except (AttributeError, OSError):
        pass
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except (AttributeError, OSError):
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except (AttributeError, OSError):
            pass
    _DPI_READY = True


def _load_config() -> dict[str, str]:
    config_path = (
        _PRIORITY_CONFIG_PATH
        if _PRIORITY_CONFIG_PATH.exists()
        else _BASE_CONFIG_PATH
    )
    try:
        with config_path.open("r", encoding="utf-8-sig") as config_file:
            loaded = json.load(config_file)
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"无法读取截图配置文件：{config_path}") from exc
    if not isinstance(loaded, dict):
        raise ValueError("截图配置文件根节点必须是 JSON 对象")

    region_file = loaded.get("region_file")
    if not isinstance(region_file, str) or not region_file.strip():
        raise ValueError("region_file 必须是非空字符串")

    image_format = loaded.get("image_format", "png")
    if not isinstance(image_format, str) or not image_format.strip():
        raise ValueError("image_format 必须是非空字符串")

    output_folder = loaded.get("output_folder", "")
    if not isinstance(output_folder, str):
        raise ValueError("output_folder 必须是字符串")

    return {
        "region_file": region_file.strip(),
        "image_format": image_format.strip(),
        "output_folder": output_folder,
    }


def _normalize_format(value: str) -> tuple[str, str]:
    text = value.strip().lower().lstrip(".")
    if text not in _FORMATS:
        supported = ", ".join(sorted(_FORMATS))
        raise ValueError(f"不支持的图片格式：{value!r}；可用格式：{supported}")
    return _FORMATS[text]


def _load_region(region_file: str | Path) -> dict[str, int]:
    path = Path(region_file).expanduser()
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"region 文件不存在：{path}") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"无法读取 region 文件：{path}") from exc
    if not isinstance(data, dict):
        raise ValueError("region 文件根节点必须是 JSON 对象")
    region = data.get("region", data)
    if not isinstance(region, dict):
        raise ValueError("region 文件必须包含 region 对象")
    try:
        left = int(round(float(region["left"])))
        top = int(round(float(region["top"])))
        width = int(round(float(region["width"])))
        height = int(round(float(region["height"])))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("region 必须包含 left/top/width/height 数字字段") from exc
    if width <= 0 or height <= 0:
        raise ValueError("region 的 width/height 必须大于 0")
    return {"left": left, "top": top, "width": width, "height": height}


def _resolve_output_folder(value: str | Path) -> Path:
    if isinstance(value, Path):
        folder = value.expanduser()
    elif isinstance(value, str):
        text = value.strip()
        folder = Path.cwd() if not text else Path(text).expanduser()
    else:
        raise ValueError("output_folder 必须是字符串或 Path")
    if not folder.is_absolute():
        folder = (Path.cwd() / folder).resolve()
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ValueError(f"无法创建截图输出文件夹：{folder}") from exc
    if not folder.is_dir():
        raise ValueError(f"截图输出路径不是文件夹：{folder}")
    return folder


def _capture_region(region: dict[str, int]) -> Image.Image:
    """按 region 字典截取屏幕图像并返回内存中的 PIL 图片。"""
    _enable_physical_pixels()
    try:
        return ImageGrab.grab(
            bbox=(
                region["left"],
                region["top"],
                region["left"] + region["width"],
                region["top"] + region["height"],
            ),
            all_screens=True,
        )
    except Exception as exc:
        raise RuntimeError(f"选区截图失败：{type(exc).__name__}: {exc}") from exc


def grab_region_image(region_file: str | Path | None = None) -> Image.Image:
    """截取 region 选区并返回内存图片，不写入磁盘。

    Args:
        region_file: region JSON 文件路径；省略时使用本模块配置。

    Returns:
        截取得到的 PIL 图片对象。

    Raises:
        ValueError: region 文件内容或配置非法。
        FileNotFoundError: region 文件不存在。
        RuntimeError: 配置读取或屏幕截图失败。
    """
    config = _load_config()
    effective_region_file = (
        region_file if region_file is not None else config["region_file"]
    )
    return _capture_region(_load_region(effective_region_file))


def region_screenshot(
    region_file: str | Path | None = None,
    image_format: str | None = None,
    output_folder: str | Path | None = None,
) -> str:
    """截取 region 选区并返回生成的图片路径。

    Args:
        region_file: region JSON 文件路径；省略时使用配置。
        image_format: 输出图片格式；省略时使用配置，默认 png。
        output_folder: 输出文件夹；省略时使用配置。

    Returns:
        本次输出图片的绝对路径字符串。

    Raises:
        ValueError: 参数或配置非法，或图片格式不支持。
        FileNotFoundError: region 文件不存在。
        RuntimeError: 配置读取、region 文件解析或截图失败。
    """
    config = _load_config()
    effective_region_file = region_file if region_file is not None else config["region_file"]
    effective_format = image_format if image_format is not None else config["image_format"]
    effective_folder = output_folder if output_folder is not None else config["output_folder"]

    if not isinstance(effective_format, str) or not effective_format.strip():
        raise ValueError("image_format 必须是非空字符串")
    pil_format, suffix = _normalize_format(effective_format)
    region = _load_region(effective_region_file)
    folder = _resolve_output_folder(effective_folder)

    image = _capture_region(region)

    filename = f"region_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}{suffix}"
    output_path = folder / filename
    if pil_format == "JPEG" and image.mode not in {"RGB", "L"}:
        image = image.convert("RGB")
    try:
        image.save(output_path, format=pil_format)
    except Exception as exc:
        raise RuntimeError(f"保存截图失败：{type(exc).__name__}: {exc}") from exc
    return str(output_path.resolve())