"""二次定位模块。

公开函数 ``refine_relative`` 接收一次定位得到的相对坐标和目标控件特征，
在当前选区截图中裁出小区域，将原图与三个旋转副本拼成 2×2 大图，
一次 LLM 调用返回四个目标点，再映射回原图并做鲁棒融合。
"""

from __future__ import annotations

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

    crop_size = config.get("crop_size")
    if isinstance(crop_size, bool) or not isinstance(crop_size, int) or crop_size < 2:
        raise ValueError("crop_size 必须是至少为 2 的整数")

    reasoning_effort = config.get("reasoning_effort")
    if not isinstance(reasoning_effort, str) or not reasoning_effort.strip():
        raise ValueError("reasoning_effort 必须是非空字符串")

    return {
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
) -> tuple[list[float], dict[str, int | float]]:
    """执行一次旋转拼接二次定位并返回新相对坐标和 token 汇总。"""
    relative_x, relative_y = _validate_relative(relative)
    feature = _validate_target_feature(target_feature)
    config = _load_config()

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
) -> list[float]:
    """对一次定位得到的相对坐标执行旋转拼接二次定位。"""
    new_relative, _ = _refine_relative_with_usage(relative, target_feature)
    return new_relative