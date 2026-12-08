"""图片处理模块。

公开函数 ``resize_image`` 按百分比缩放图片，并返回处理后图片的绝对路径。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

__all__ = ["resize_image"]

_BASE_CONFIG_PATH = Path(__file__).with_name("基础配置.json")
_PRIORITY_CONFIG_PATH = Path(__file__).with_name("优先配置.json")

_SUPPORTED_SUFFIXES = {
    ".jpg",
    ".jpeg",
    ".png",
    ".gif",
    ".webp",
    ".bmp",
    ".tif",
    ".tiff",
}


def _validate_scale(scale: Any) -> float:
    if isinstance(scale, bool) or not isinstance(scale, (int, float)):
        raise ValueError("scale 必须是数字")
    value = float(scale)
    if not math.isfinite(value) or value < 1.0:
        raise ValueError("scale 必须是大于等于 1 的有限数字，表示百分比")
    return value


def _configured_output_folder() -> Path:
    config_path = (
        _PRIORITY_CONFIG_PATH
        if _PRIORITY_CONFIG_PATH.exists()
        else _BASE_CONFIG_PATH
    )
    try:
        with config_path.open("r", encoding="utf-8-sig") as config_file:
            config = json.load(config_file)
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"无法读取图片处理配置：{config_path}") from exc

    if not isinstance(config, dict):
        raise ValueError("图片处理配置根节点必须是 JSON 对象")
    value = config.get("output_folder")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("output_folder 必须是非空字符串")

    folder = Path(value.strip()).expanduser()
    if not folder.is_absolute():
        folder = Path(__file__).resolve().parent / folder
    return folder


def _resolve_output_folder(
    output_folder: str | Path | None,
) -> Path:
    if output_folder is None:
        folder = _configured_output_folder()
    else:
        folder = Path(output_folder).expanduser()
    if folder.exists() and not folder.is_dir():
        raise NotADirectoryError(f"输出路径不是文件夹：{folder}")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _make_output_path(source: Path, folder: Path, scale: float) -> Path:
    ratio_text = f"{scale:g}".replace(".", "_")
    stem = f"{source.stem}_scaled_{ratio_text}pct"
    suffix = source.suffix.lower()
    candidate = folder / f"{stem}{suffix}"
    index = 1
    while candidate.exists():
        candidate = folder / f"{stem}_{index}{suffix}"
        index += 1
    return candidate


def resize_image(
    image_path: str | Path,
    scale: float,
    output_folder: str | Path | None = None,
) -> str:
    """按百分比缩放图片，可缩小或放大。

    Args:
        image_path: 待处理图片路径。
        scale: 缩放比例，单位为百分比，省略百分号。例如 75 表示 75%，
            200 表示放大到 200%。允许大于等于 1 的有限浮点数。
        output_folder: 可选输出文件夹。省略时使用基础配置中的
            ``output_folder``。

    Returns:
        处理后图片的绝对路径字符串。

    Raises:
        FileNotFoundError: 输入图片不存在。
        ValueError: 图片格式不支持，或缩放比例非法。
        RuntimeError: 图片读取或保存失败。
    """
    source = Path(image_path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"图片不存在：{source}")

    suffix = source.suffix.lower()
    if suffix not in _SUPPORTED_SUFFIXES:
        raise ValueError(
            f"不支持的图片后缀：{suffix or '(无后缀)'}；"
            f"支持：{sorted(_SUPPORTED_SUFFIXES)}"
        )

    ratio = _validate_scale(scale)
    folder = _resolve_output_folder(output_folder)

    try:
        with Image.open(source) as image:
            image.load()
            width, height = image.size
            new_width = max(1, round(width * ratio / 100))
            new_height = max(1, round(height * ratio / 100))
            resized = image.resize(
                (new_width, new_height),
                Image.Resampling.LANCZOS,
            )
            if suffix in {".jpg", ".jpeg", ".bmp"} and resized.mode not in {"RGB", "L"}:
                resized = resized.convert("RGB")
            output_path = _make_output_path(source, folder, ratio)
            resized.save(output_path)
    except UnidentifiedImageError as exc:
        raise ValueError(f"无法识别的图片文件：{source}") from exc
    except OSError as exc:
        raise RuntimeError(f"图片处理失败：{source}") from exc

    return str(output_path.resolve())