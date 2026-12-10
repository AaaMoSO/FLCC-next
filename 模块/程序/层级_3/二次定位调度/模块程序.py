"""二次定位调度模块。

公开函数 ``refine_steps`` 接收一次规划得到的 ``steps`` 和
``refine_relative`` 标注，并发执行所有需要二次定位的坐标字段，
把结果填回新的 ``steps`` 副本。``local_mode=False`` 使用 DeepSeek，
``local_mode=True`` 使用本地 Qwen3.5 2B；本地模型由调用方预先加载。
"""

from __future__ import annotations

import copy
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from 模块.程序.层级_2.二次定位.模块程序 import _refine_relative_with_usage

__all__ = ["refine_steps"]

_COORDINATE_FIELDS = {"relative", "from_relative", "to_relative"}
_BASE_CONFIG_PATH = Path(__file__).with_name("基础配置.json")
_PRIORITY_CONFIG_PATH = Path(__file__).with_name("优先配置.json")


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
        raise RuntimeError(f"无法读取二次定位调度配置：{config_path}") from exc

    if not isinstance(config, dict):
        raise ValueError("二次定位调度配置根节点必须是 JSON 对象")

    local_mode = config.get("local_mode", False)
    if not isinstance(local_mode, bool):
        raise ValueError("local_mode 必须是布尔值")

    return {"local_mode": local_mode}


def _validate_steps(steps: Any) -> list[dict[str, Any]]:
    if not isinstance(steps, list):
        raise ValueError("steps 必须是数组")
    for index, step in enumerate(steps):
        if not isinstance(step, dict):
            raise ValueError(f"steps[{index}] 必须是对象")
        value = step.get("value")
        if not isinstance(value, dict):
            raise ValueError(f"steps[{index}].value 必须是对象")
    return steps


def _step_index(value: Any, steps_length: int) -> int:
    if isinstance(value, bool):
        raise ValueError("refine_relative 的步骤索引不能是布尔值")
    if isinstance(value, int):
        index = value
    elif isinstance(value, str) and value.isdigit():
        index = int(value)
    else:
        raise ValueError(f"无效的步骤索引：{value!r}")
    if index < 0 or index >= steps_length:
        raise ValueError(f"步骤索引越界：{index}")
    return index


def _validate_relative_value(value: Any, field: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"steps[...].value.{field} 必须是 [x, y]")
    values: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"steps[...].value.{field} 的两个值必须是数字")
        number = float(item)
        if not math.isfinite(number) or not 0.0 <= number <= 1.0:
            raise ValueError(f"steps[...].value.{field} 的两个值必须在 [0, 1] 范围内")
        values.append(number)
    return values[0], values[1]


def _tasks(steps: list[dict[str, Any]], refine_relative_field: Any) -> list[dict[str, Any]]:
    if not isinstance(refine_relative_field, list):
        raise ValueError("refine_relative 必须是数组")

    tasks: list[dict[str, Any]] = []
    seen: set[tuple[int, str]] = set()
    for item_index, item in enumerate(refine_relative_field):
        if not isinstance(item, dict):
            raise ValueError(f"refine_relative[{item_index}] 必须是对象")
        for raw_step_index, field_map in item.items():
            step_index = _step_index(raw_step_index, len(steps))
            if not isinstance(field_map, dict):
                raise ValueError(
                    f"refine_relative[{item_index}][{raw_step_index!r}] 必须是对象"
                )
            for field, feature in field_map.items():
                if field not in _COORDINATE_FIELDS:
                    raise ValueError(f"不支持的坐标字段：{field!r}")
                if not isinstance(feature, str) or not feature.strip():
                    raise ValueError(f"{field} 的目标控件特征必须是非空字符串")
                key = (step_index, field)
                if key in seen:
                    raise ValueError(f"重复的二次定位任务：step={step_index}, field={field}")
                seen.add(key)
                value = steps[step_index]["value"]
                if field not in value:
                    raise ValueError(
                        f"steps[{step_index}].value 缺少字段 {field!r}"
                    )
                _validate_relative_value(value[field], field)
                tasks.append({
                    "step_index": step_index,
                    "field": field,
                    "relative": list(value[field]),
                    "target_feature": feature.strip(),
                })
    return tasks


def _run_task(
    task: dict[str, Any],
    local_mode: bool,
) -> tuple[list[float], dict[str, int | float]]:
    return _refine_relative_with_usage(
        task["relative"],
        task["target_feature"],
        local_mode=local_mode,
    )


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


def refine_steps(
    steps: list[dict[str, Any]],
    refine_relative: list[dict[str, Any]],
    *,
    local_mode: bool | None = None,
) -> dict[str, Any]:
    """并发完成 refine_relative 中登记的全部二次定位任务。

    Args:
        steps: 一次规划得到的步骤数组。
        refine_relative: 与 steps 配套的二次定位标注数组。
        local_mode: 为 None 时读取本模块配置；True 使用本地
            Qwen3.5 2B，False 使用 DeepSeek。

    Returns:
        包含 ``steps``、``定位模式``、``输入token``、``输出token`` 和
        ``缓存命中率`` 的字典。``steps`` 是深拷贝后的新列表，原参数不会
        被修改；token 统计汇总全部二次定位 LLM 调用。

    Raises:
        ValueError: 输入结构、步骤索引、坐标字段或目标特征非法。
        RuntimeError: 任意一个二次定位任务失败。
    """
    validated_steps = _validate_steps(steps)
    if not isinstance(refine_relative, list):
        raise ValueError("refine_relative 必须是数组")
    config = _load_config()
    effective_local_mode = (
        config["local_mode"] if local_mode is None else local_mode
    )
    if not isinstance(effective_local_mode, bool):
        raise ValueError("local_mode 必须是布尔值或 None")
    tasks = _tasks(validated_steps, refine_relative)
    new_steps = copy.deepcopy(validated_steps)
    if not tasks:
        return {
            "steps": new_steps,
            "定位模式": "local" if effective_local_mode else "deepseek",
            "输入token": 0,
            "输出token": 0,
            "缓存命中率": 0.0,
            "二次定位次数": 0,
        }

    results: list[tuple[list[float], dict[str, int | float]] | None] = [None] * len(tasks)
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
        futures = [
            pool.submit(_run_task, task, effective_local_mode)
            for task in tasks
        ]
        for index, future in enumerate(futures):
            try:
                results[index] = future.result()
            except Exception as exc:
                task = tasks[index]
                errors.append(
                    f"step={task['step_index']}, field={task['field']}: "
                    f"{type(exc).__name__}: {exc}"
                )

    if errors:
        raise RuntimeError("二次定位任务失败：" + "；".join(errors))

    usages: list[dict[str, int | float]] = []
    for task, result in zip(tasks, results):
        if result is None:
            raise RuntimeError("内部错误：二次定位结果缺失")
        new_relative, usage = result
        new_steps[task["step_index"]]["value"][task["field"]] = new_relative
        usages.append(usage)

    summary = _aggregate_usage(usages)
    return {
        "steps": new_steps,
        "定位模式": "local" if effective_local_mode else "deepseek",
        "输入token": summary["输入token"],
        "输出token": summary["输出token"],
        "缓存命中率": summary["缓存命中率"],
        "二次定位次数": len(tasks),
    }
