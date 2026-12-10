"""二次定位模块。

公开函数 ``refine_relative`` 接收一次定位得到的相对坐标和目标控件特征，
在当前选区截图中裁出小区域。默认使用 DeepSeek 旋转拼接四象限定位；
``local_mode=True`` 时调用本地 Qwen3.5 2B 的 bbox_2d 输出，并把 bbox
中心映射回完整截图相对坐标。本地模型必须由调用方预先通过
``initialize_qwen35_2b()`` 加载。
"""

from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from PIL import Image

from 模块.程序.层级_1.Deepseekv4_1flash调用.模块程序 import (
    Prompt_stitching,
    call_LLM,
    get_token_usage,
)
from 模块.程序.层级_1.Qwen3_5_2B调用.模块程序 import call_qwen35_2b
from 模块.程序.层级_1.选区截图.模块程序 import region_screenshot

__all__ = ["refine_relative"]

_BASE_CONFIG_PATH = Path(__file__).with_name("基础配置.json")
_PRIORITY_CONFIG_PATH = Path(__file__).with_name("优先配置.json")
_CALL_ATTEMPTS = 3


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
        raise RuntimeError(f"无法读取二次定位配置：{config_path}") from exc

    if not isinstance(config, dict):
        raise ValueError("二次定位配置根节点必须是 JSON 对象")

    local_mode = config.get("local_mode", False)
    if not isinstance(local_mode, bool):
        raise ValueError("local_mode 必须是布尔值")

    crop_size = config.get("crop_size")
    if isinstance(crop_size, bool) or not isinstance(crop_size, int) or crop_size < 2:
        raise ValueError("crop_size 必须是至少为 2 的整数")

    reasoning_effort = config.get("reasoning_effort")
    if not isinstance(reasoning_effort, str) or not reasoning_effort.strip():
        raise ValueError("reasoning_effort 必须是非空字符串")

    return {
        "local_mode": local_mode,
        "crop_size": crop_size,
        "reasoning_effort": reasoning_effort.strip(),
    }


def _validate_relative(relative: Any) -> tuple[float, float]:
    if not isinstance(relative, (list, tuple)) or len(relative) != 2:
        raise ValueError("relative 必须是 [x, y] 两元素列表或元组")
    values: list[float] = []
    for value in relative:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("relative 的两个值必须是数字")
        number = float(value)
        if not math.isfinite(number) or not 0.0 <= number <= 1.0:
            raise ValueError("relative 的两个值必须在 [0, 1] 范围内")
        values.append(number)
    return values[0], values[1]


def _validate_target_feature(target_feature: Any) -> str:
    if not isinstance(target_feature, str) or not target_feature.strip():
        raise ValueError("target_feature 必须是非空字符串")
    return target_feature.strip()


def _composite_prompt(side: int, target_feature: str) -> str:
    return (
        "你是一个屏幕目标定位器。\n\n"
        "整张图按 2×2 分为左上、右上、左下、右下四个象限，"
        "每个象限中各有一个相同的目标控件。\n\n"
        f"目标控件外观：{target_feature}。\n"
        "四个控件可能以不同角度出现，但形状完全一致。"
        "请找出每个象限中该控件的中心。\n\n"
        "只返回 JSON：\n"
        '{"targets":[[x1,y1],[x2,y2],[x3,y3],[x4,y4]]}\n\n'
        f"x 和 y 相对于整张 {side}×{side} 图片，左上角为 [0,0]，"
        "右下角为 [1,1]。\n"
        "必须返回四个点，并且必须分别落在左上、右上、左下、右下四个象限，"
        "每个象限恰好一个点。不要把多个点放在同一个象限。"
        "不要输出其他字段。"
    )


def _build_composite(crop: Image.Image) -> Image.Image:
    side = crop.width
    tiles = [
        crop,
        crop.rotate(-90, expand=True),
        crop.rotate(180, expand=True),
        crop.rotate(90, expand=True),
    ]
    composite = Image.new("RGB", (side * 2, side * 2), (255, 255, 255))
    positions = [
        (0, 0),
        (side, 0),
        (0, side),
        (side, side),
    ]
    for tile, position in zip(tiles, positions):
        composite.paste(tile, position)
    return composite


def _qwen_bbox_prompt(target_feature: str) -> str:
    return (
        "你是一个屏幕目标定位器。请定位图片中的目标控件。\n\n"
        f"目标控件外观：{target_feature}。\n"
        "控件可能很小，请仔细观察图片。\n\n"
        "只返回一个 JSON 对象，格式为：\n"
        '{"bbox_2d":[x1,y1,x2,y2]}\n\n'
        "坐标使用 0 到 1000 的归一化坐标，左上角为 [0,0]，"
        "右下角为 [1000,1000]。\n"
        "bbox 必须紧密包围目标控件的可点击区域，不要输出其他字段。"
    )


def _parse_json_object(value: Any) -> Any:
    if isinstance(value, dict):
        return value
    if not isinstance(value, str):
        raise RuntimeError("Qwen 局部定位响应 content 不是 JSON 对象")
    text = value.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise RuntimeError("Qwen 局部定位输出不是合法 JSON") from exc
    if not isinstance(parsed, (dict, list)):
        raise RuntimeError("Qwen 局部定位输出不是 JSON 对象或数组")
    return parsed


def _extract_bbox_value(value: Any) -> list[Any]:
    if isinstance(value, dict):
        for key in ("bbox_2d", "bbox"):
            if key in value:
                bbox = value[key]
                if isinstance(bbox, list) and len(bbox) == 4:
                    return bbox
        raise RuntimeError("Qwen 局部定位响应缺少 bbox_2d")
    if isinstance(value, list):
        if len(value) == 4 and all(
            isinstance(item, (int, float)) and not isinstance(item, bool)
            for item in value
        ):
            return value
        for item in value:
            if isinstance(item, dict):
                for key in ("bbox_2d", "bbox"):
                    bbox = item.get(key)
                    if isinstance(bbox, list) and len(bbox) == 4:
                        return bbox
    raise RuntimeError("Qwen 局部定位响应中未找到四元素 bbox")


def _read_qwen_bbox(response: Any) -> tuple[float, float]:
    if not isinstance(response, dict):
        raise RuntimeError("Qwen 局部定位响应不是 JSON 对象")
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RuntimeError("Qwen 局部定位响应缺少 choices")
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    parsed = _parse_json_object(content)
    bbox = _extract_bbox_value(parsed)

    numbers: list[float] = []
    for value in bbox:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise RuntimeError("Qwen bbox 坐标必须是数字")
        number = float(value)
        if not math.isfinite(number):
            raise RuntimeError("Qwen bbox 坐标必须是有限数字")
        numbers.append(number)

    if all(0.0 <= value <= 1.0 for value in numbers):
        scale = 1.0
    elif all(0.0 <= value <= 1000.0 for value in numbers):
        scale = 1000.0
    else:
        raise RuntimeError("Qwen bbox 坐标必须位于 [0, 1000] 范围内")

    x1, y1, x2, y2 = (value / scale for value in numbers)
    left, right = sorted((x1, x2))
    top, bottom = sorted((y1, y2))
    return (left + right) / 2.0, (top + bottom) / 2.0


def _request_qwen_bbox(
    crop: Image.Image,
    target_feature: str,
) -> tuple[tuple[float, float], dict[str, int | float]]:
    buffer = io.BytesIO()
    crop.save(buffer, format="PNG")
    image_url = (
        "data:image/png;base64,"
        + base64.b64encode(buffer.getvalue()).decode("ascii")
    )
    prompt = _qwen_bbox_prompt(target_feature)
    response = call_qwen35_2b(
        [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_url}},
                {"type": "text", "text": prompt},
            ],
        }],
        max_tokens=128,
        temperature=0,
        response_format={"type": "json_object"},
        chat_template_kwargs={"enable_thinking": False},
    )
    return _read_qwen_bbox(response), get_token_usage(response)


def _read_targets(response: Any) -> list[tuple[float, float]]:
    if not isinstance(response, dict):
        raise RuntimeError("局部定位响应不是 JSON 对象")
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RuntimeError("局部定位响应缺少 choices")
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, dict):
        raise RuntimeError("局部定位响应 content 不是 JSON 对象")

    targets = content.get("targets")
    if not isinstance(targets, list) or len(targets) != 4:
        raise RuntimeError("局部定位响应必须包含四个点")

    points: list[tuple[float, float]] = []
    for target in targets:
        if not isinstance(target, list) or len(target) != 2:
            raise RuntimeError("targets 中存在非法点")
        values: list[float] = []
        for value in target:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise RuntimeError("targets 中的坐标必须是数字")
            number = float(value)
            if not math.isfinite(number) or not 0.0 <= number <= 1.0:
                raise RuntimeError("targets 中的坐标必须在 [0, 1] 范围内")
            values.append(number)
        points.append((values[0], values[1]))
    return points


def _request_targets(
    prompt_text: str,
    composite_path: Path,
    reasoning_effort: str,
) -> tuple[list[tuple[float, float]], dict[str, int | float]]:
    prompt = Prompt_stitching([prompt_text, composite_path])
    response = call_LLM(
        prompt,
        reasoning_effort=reasoning_effort,
        json_mode=True,
    )
    return _read_targets(response), get_token_usage(response)


def _aggregate_usage(
    usages: list[dict[str, int | float]],
) -> dict[str, int | float]:
    total_input = sum(int(usage["输入token"]) for usage in usages)
    total_output = sum(int(usage["输出token"]) for usage in usages)
    cached_tokens = sum(
        float(usage["输入token"]) * float(usage["缓存命中率"]) / 100
        for usage in usages
    )
    cache_hit_rate = (
        round(cached_tokens / total_input * 100, 1)
        if total_input
        else 0.0
    )
    return {
        "输入token": total_input,
        "输出token": total_output,
        "缓存命中率": cache_hit_rate,
    }


def _tile_to_original(
    local_x: float,
    local_y: float,
    quadrant: int,
) -> tuple[float, float]:
    if quadrant == 0:
        return local_x, local_y
    if quadrant == 1:
        return local_y, 1.0 - local_x
    if quadrant == 2:
        return 1.0 - local_x, 1.0 - local_y
    return 1.0 - local_y, local_x


def _map_targets(
    points: list[tuple[float, float]],
    crop_size: int,
    left: int,
    top: int,
) -> list[tuple[float, float]]:
    mapped: list[tuple[float, float]] = []
    quadrants: list[int] = []
    for x, y in points:
        if x < 0.5 and y < 0.5:
            quadrant = 0
            local_x, local_y = x * 2.0, y * 2.0
        elif x >= 0.5 and y < 0.5:
            quadrant = 1
            local_x, local_y = (x - 0.5) * 2.0, y * 2.0
        elif x < 0.5 and y >= 0.5:
            quadrant = 2
            local_x, local_y = x * 2.0, (y - 0.5) * 2.0
        else:
            quadrant = 3
            local_x, local_y = (x - 0.5) * 2.0, (y - 0.5) * 2.0
        quadrants.append(quadrant)
        original_x, original_y = _tile_to_original(local_x, local_y, quadrant)
        mapped.append((
            left + original_x * crop_size,
            top + original_y * crop_size,
        ))

    if sorted(quadrants) != [0, 1, 2, 3]:
        raise RuntimeError(f"四个点没有分别落在四个象限：{quadrants}")
    return mapped


def _distance(left: tuple[float, float], right: tuple[float, float]) -> float:
    return math.hypot(left[0] - right[0], left[1] - right[1])


def _mean_point(points: list[tuple[float, float]]) -> tuple[float, float]:
    return (
        sum(point[0] for point in points) / len(points),
        sum(point[1] for point in points) / len(points),
    )


def _robust_center(points: list[tuple[float, float]]) -> tuple[float, float]:
    remaining = list(points)
    if len(remaining) != 4:
        raise RuntimeError("鲁棒融合需要四个点")
    for _ in range(2):
        center = _mean_point(remaining)
        farthest = max(remaining, key=lambda point: _distance(point, center))
        remaining.remove(farthest)
    return _mean_point(remaining)


def _refine_relative_with_usage(
    relative: list[float] | tuple[float, float],
    target_feature: str,
    *,
    local_mode: bool | None = None,
) -> tuple[list[float], dict[str, int | float]]:
    """执行一次二次定位并返回新相对坐标和 token 汇总。

    ``local_mode`` 为 None 时读取本模块配置；True 时调用本地
    Qwen3.5 2B bbox 接口，False 时使用 DeepSeek 旋转拼接定位。
    本地模式不会自动加载模型，调用前必须先执行
    ``initialize_qwen35_2b()``。
    """
    relative_x, relative_y = _validate_relative(relative)
    feature = _validate_target_feature(target_feature)
    config = _load_config()
    effective_local_mode = (
        config["local_mode"] if local_mode is None else local_mode
    )
    if not isinstance(effective_local_mode, bool):
        raise ValueError("local_mode 必须是布尔值或 None")

    screenshot_path = Path(region_screenshot())
    if not screenshot_path.is_file():
        raise RuntimeError(f"选区截图不存在：{screenshot_path}")

    with Image.open(screenshot_path) as source:
        image = source.convert("RGB")
    width, height = image.size
    if width < 2 or height < 2:
        raise RuntimeError("选区截图尺寸过小，无法执行二次定位")

    crop_size = min(config["crop_size"], width, height)
    center_x = relative_x * width
    center_y = relative_y * height
    left = round(center_x - crop_size / 2)
    top = round(center_y - crop_size / 2)
    left = max(0, min(left, width - crop_size))
    top = max(0, min(top, height - crop_size))
    crop = image.crop((left, top, left + crop_size, top + crop_size))

    if effective_local_mode:
        last_error: Exception | None = None
        usages: list[dict[str, int | float]] = []
        for _ in range(_CALL_ATTEMPTS):
            try:
                (local_x, local_y), usage = _request_qwen_bbox(crop, feature)
                usages.append(usage)
                mapped_x = left + local_x * crop.width
                mapped_y = top + local_y * crop.height
                return (
                    [mapped_x / width, mapped_y / height],
                    _aggregate_usage(usages),
                )
            except Exception as exc:
                last_error = exc
                continue
        raise RuntimeError(
            "Qwen 本地二次定位失败；请确认已调用 initialize_qwen35_2b()，"
            f"且服务可用：{last_error}"
        ) from last_error

    composite = _build_composite(crop)
    side = crop_size * 2
    prompt_text = _composite_prompt(side, feature)

    last_error: Exception | None = None
    usages: list[dict[str, int | float]] = []
    with TemporaryDirectory(prefix="flcc-refine-") as temp_dir:
        composite_path = Path(temp_dir) / "composite.png"
        composite.save(composite_path)
        for _ in range(_CALL_ATTEMPTS):
            try:
                points, usage = _request_targets(
                    prompt_text,
                    composite_path,
                    config["reasoning_effort"],
                )
                usages.append(usage)
                mapped = _map_targets(points, crop_size, left, top)
            except Exception as exc:
                last_error = exc
                continue
            final_x, final_y = _robust_center(mapped)
            return (
                [final_x / width, final_y / height],
                _aggregate_usage(usages),
            )

    raise RuntimeError(
        f"拼接图局部 LLM 定位失败：{last_error}"
    ) from last_error


def refine_relative(
    relative: list[float] | tuple[float, float],
    target_feature: str,
    *,
    local_mode: bool | None = None,
) -> list[float]:
    """对一次定位得到的相对坐标执行二次定位。

    local_mode 为 None 时使用本模块配置；True 时调用本地
    Qwen3.5 2B，False 时调用 DeepSeek。本地模型需由调用方预先通过
    ``initialize_qwen35_2b()`` 加载。
    """
    new_relative, _ = _refine_relative_with_usage(
        relative,
        target_feature,
        local_mode=local_mode,
    )
    return new_relative
