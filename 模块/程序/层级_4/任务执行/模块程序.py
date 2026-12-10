"""任务执行模块。

公开函数 ``run_task`` 接收一个自然语言任务或结构化多模态任务内容，
完成一次独立的桌面任务规划、二次定位和顺序执行，并返回结构化结果。
规划阶段可通过配置选择 DeepSeek 或 Hy-4 Flash；二次定位由下游模块选择
DeepSeek 或本地 Qwen3.5 2B。模块内部不包含交互式输入、无限循环或区域框选界面。
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

from 模块.程序.层级_1.Deepseekv4_1flash调用.模块程序 import (
    Prompt_stitching,
    call_LLM,
    get_token_usage,
)
from 模块.程序.层级_1.hy_4_flash调用.模块程序 import call_hy4_flash
from 模块.程序.层级_1.选区截图.模块程序 import region_screenshot
from 模块.程序.层级_1.图片处理.模块程序 import resize_image
from 模块.程序.层级_1.变量计时器.模块程序 import start_timing, stop_timing
from 模块.程序.层级_2.工具调用.模块程序 import run_step
from 模块.程序.层级_3.二次定位调度.模块程序 import refine_steps

__all__ = ["run_task"]

_MODULE_DIR = Path(__file__).resolve().parent
_BASE_CONFIG_PATH = _MODULE_DIR / "基础配置.json"
_PRIORITY_CONFIG_PATH = _MODULE_DIR / "优先配置.json"
_PROMPT_FILES = (
    "01_角色与任务.md",
    "02_工具协议.md",
    "03_输出格式.md",
    "04_执行规则.md",
)
_TASK_HEADER = (
    "## 用户任务与附加资料\n"
    "以下内容是本轮用户任务。附加图片是用户提供的参考图，"
    "不是当前屏幕截图。"
)
_SCREENSHOT_HEADER = (
    "## 当前选区截图\n"
    "以下图片才是当前真实屏幕状态，请以它为准判断控件位置和界面状态。"
)
_FINAL_INSTRUCTION = (
    "请结合当前选区截图和用户任务，严格按照前面的工具协议、输出格式"
    "和执行规则，规划可以直接执行的步骤。"
)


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
        raise RuntimeError(f"无法读取任务执行配置：{config_path}") from exc

    if not isinstance(config, dict):
        raise ValueError("任务执行配置根节点必须是 JSON 对象")

    prompt_folder = config.get("prompt_folder")
    if not isinstance(prompt_folder, str) or not prompt_folder.strip():
        raise ValueError("prompt_folder 必须是非空字符串")
    folder = Path(prompt_folder.strip()).expanduser()
    if not folder.is_absolute():
        folder = _MODULE_DIR / folder
    if not folder.is_dir():
        raise RuntimeError(f"提示词目录不存在：{folder}")

    planning_scale = config.get("planning_scale")
    if isinstance(planning_scale, bool) or not isinstance(
        planning_scale, (int, float)
    ):
        raise ValueError("planning_scale 必须是数字")
    planning_scale_value = float(planning_scale)
    if not math.isfinite(planning_scale_value) or planning_scale_value < 1.0:
        raise ValueError("planning_scale 必须是大于等于 1 的有限数字，表示百分比")

    max_steps = config.get("max_steps")
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
        raise ValueError("max_steps 必须是大于等于 1 的整数")

    planning_model = config.get("planning_model")
    if not isinstance(planning_model, str):
        raise ValueError("planning_model 必须是字符串")
    planning_model = planning_model.strip().lower()
    if planning_model not in {"deepseek", "hy4"}:
        raise ValueError("planning_model 只能是 deepseek 或 hy4")

    return {
        "prompt_folder": folder,
        "planning_scale": planning_scale_value,
        "max_steps": max_steps,
        "planning_model": planning_model,
    }


def _validate_content_block(block: Any, index: int) -> None:
    if not isinstance(block, dict):
        raise ValueError(f"task 第 {index} 个内容块必须是对象")
    block_type = block.get("type")
    if block_type == "text":
        text = block.get("text")
        if not isinstance(text, str):
            raise ValueError(f"task 第 {index} 个文本块缺少字符串 text")
        return
    if block_type == "image_url":
        image_value = block.get("image_url")
        if not isinstance(image_value, dict):
            raise ValueError(
                f"task 第 {index} 个图像块缺少 image_url 对象"
            )
        url = image_value.get("url")
        if not isinstance(url, str) or not url:
            raise ValueError(f"task 第 {index} 个图像块缺少非空 url")
        detail = image_value.get("detail")
        if detail is not None and not isinstance(detail, str):
            raise ValueError(f"task 第 {index} 个图像块的 detail 必须是字符串")
        return
    raise ValueError(f"task 第 {index} 个内容块类型不支持：{block_type!r}")


def _normalize_task_content(task: Any) -> list[dict[str, Any]]:
    if isinstance(task, str):
        text = task.strip()
        if not text:
            raise ValueError("task 必须是非空字符串或非空内容块列表")
        return [{"type": "text", "text": text}]

    if isinstance(task, list):
        if not task:
            raise ValueError("task 内容块列表不能为空")
        for index, block in enumerate(task):
            _validate_content_block(block, index)
        return copy.deepcopy(task)

    raise ValueError("task 必须是字符串或内容块列表")


def _build_prompt(
    task_blocks: list[dict[str, Any]],
    screenshot_path: str,
    prompt_folder: Path,
) -> list[dict[str, Any]]:
    prompt_paths = [prompt_folder / filename for filename in _PROMPT_FILES]
    for prompt_path in prompt_paths:
        if not prompt_path.is_file():
            raise RuntimeError(f"提示词文件不存在：{prompt_path}")

    prefix = Prompt_stitching([
        *prompt_paths,
        _TASK_HEADER,
    ])
    suffix = Prompt_stitching([
        _SCREENSHOT_HEADER,
        screenshot_path,
        _FINAL_INSTRUCTION,
    ])
    return prefix + copy.deepcopy(task_blocks) + suffix


def _parse_content_text(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError as exc:
            raise RuntimeError("任务规划输出不是合法 JSON") from exc
        if not isinstance(parsed, dict):
            raise RuntimeError("任务规划输出不是 JSON 对象")
        return parsed
    raise RuntimeError("任务规划响应中未找到可解析的输出内容")


def _extract_plan_content(response: Any) -> dict[str, Any]:
    if not isinstance(response, dict):
        raise RuntimeError("任务规划响应不是 JSON 对象")

    choices = response.get("choices")
    if isinstance(choices, list) and choices:
        choice = choices[0]
        if isinstance(choice, dict):
            message = choice.get("message")
            if isinstance(message, dict) and "content" in message:
                return _parse_content_text(message["content"])

    output_text = response.get("output_text")
    if output_text is not None:
        return _parse_content_text(output_text)

    output = response.get("output")
    if isinstance(output, list):
        for item in output:
            if not isinstance(item, dict):
                continue
            content_parts = item.get("content")
            if not isinstance(content_parts, list):
                continue
            for part in content_parts:
                if not isinstance(part, dict):
                    continue
                if part.get("type") != "output_text":
                    continue
                if "text" in part:
                    return _parse_content_text(part["text"])

    raise RuntimeError("任务规划响应中未找到模型输出内容")


def _validate_plan(
    content: dict[str, Any],
    max_steps: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    expected_fields = {"steps", "refine_relative"}
    actual_fields = set(content)
    if actual_fields != expected_fields:
        raise RuntimeError(
            "任务规划顶层字段必须且只能包含 steps 和 refine_relative；"
            f"实际为：{sorted(actual_fields)}"
        )

    steps = content["steps"]
    refine_relative = content["refine_relative"]
    if not isinstance(steps, list):
        raise RuntimeError("任务规划中的 steps 必须是数组")
    if not isinstance(refine_relative, list):
        raise RuntimeError("任务规划中的 refine_relative 必须是数组")
    if len(steps) > max_steps:
        raise RuntimeError(
            f"任务规划步骤数量 {len(steps)} 超过上限 {max_steps}"
        )
    return steps, refine_relative


def _elapsed_ms(start_timestamp: int) -> float:
    return float(stop_timing(start_timestamp, "ms", 1))


def _usage_summary(
    planning_usage: dict[str, int | float],
    refine_usage: dict[str, int | float],
) -> dict[str, dict[str, int | float]]:
    planning_input = int(planning_usage["输入token"])
    planning_output = int(planning_usage["输出token"])
    refine_input = int(refine_usage["输入token"])
    refine_output = int(refine_usage["输出token"])
    total_input = planning_input + refine_input
    total_output = planning_output + refine_output
    cached_tokens = (
        planning_input * float(planning_usage["缓存命中率"]) / 100
        + refine_input * float(refine_usage["缓存命中率"]) / 100
    )
    total_cache_rate = (
        round(cached_tokens / total_input * 100, 1)
        if total_input
        else 0.0
    )
    return {
        "规划": {
            "输入token": planning_input,
            "输出token": planning_output,
            "缓存命中率": float(planning_usage["缓存命中率"]),
        },
        "二次定位": {
            "输入token": refine_input,
            "输出token": refine_output,
            "缓存命中率": float(refine_usage["缓存命中率"]),
        },
        "合计": {
            "输入token": total_input,
            "输出token": total_output,
            "缓存命中率": total_cache_rate,
        },
    }


def _error_details(error: Any) -> dict[str, str]:
    if isinstance(error, dict):
        code = error.get("code", "unknown")
        message = error.get("message", error)
        return {
            "code": str(code),
            "message": str(message),
        }
    code = getattr(error, "code", type(error).__name__)
    message = getattr(error, "message", str(error))
    return {
        "code": str(code),
        "message": str(message),
    }


def run_task(task: str | list[dict[str, Any]]) -> dict[str, Any]:
    """规划并执行一次桌面任务。

    Args:
        task: 自然语言任务字符串，或与 ``call_LLM`` 兼容的结构化内容块
            列表。结构化列表通常由 ``Prompt_stitching`` 生成，可包含文本
            和参考图片。任务内容由本函数一次性规划并执行，不维护对话历史。

    Returns:
        结构化执行结果，包含 ``ok``、``steps``、``refine_relative``、
        ``执行步数``、``失败步骤``、``错误``、``执行记录``、``用量``、
        ``耗时毫秒`` 和 ``路径``。单步工具返回失败时不会抛出异常，而是
        返回 ``ok=False`` 和失败步骤信息。

    Raises:
        ValueError: task 类型或内容非法，或配置字段非法。
        RuntimeError: 配置读取、截图、图片处理、LLM 调用、规划解析或
            二次定位失败。
    """
    task_blocks = _normalize_task_content(task)
    config = _load_config()
    total_start = start_timing()

    try:
        screenshot_path = region_screenshot()
        planning_image_path = resize_image(
            screenshot_path,
            config["planning_scale"],
        )
        prompt = _build_prompt(
            task_blocks,
            planning_image_path,
            config["prompt_folder"],
        )
    except Exception as exc:
        raise RuntimeError(
            f"任务准备失败：{type(exc).__name__}: {exc}"
        ) from exc

    planning_start = start_timing()
    try:
        if config["planning_model"] == "hy4":
            response = call_hy4_flash(
                [{"role": "user", "content": prompt}],
                json_mode=True,
            )
        else:
            response = call_LLM(prompt, json_mode=True)
        planning_usage = get_token_usage(response)
    except Exception as exc:
        raise RuntimeError(
            "任务规划 LLM 调用失败"
            f"（planning_model={config['planning_model']}）："
            f"{type(exc).__name__}: {exc}"
        ) from exc
    planning_ms = _elapsed_ms(planning_start)

    plan_content = _extract_plan_content(response)
    planned_steps, refine_relative = _validate_plan(
        plan_content,
        config["max_steps"],
    )

    refine_start = start_timing()
    try:
        refine_result = refine_steps(planned_steps, refine_relative)
    except Exception as exc:
        raise RuntimeError(
            f"二次定位失败：{type(exc).__name__}: {exc}"
        ) from exc
    refine_ms = _elapsed_ms(refine_start)
    steps = refine_result["steps"]

    execution_start = start_timing()
    execution_records: list[dict[str, Any]] = []
    successful_steps = 0
    failed_step: int | None = None
    error: dict[str, Any] | None = None

    for index, step in enumerate(steps):
        tool = step.get("tool") if isinstance(step, dict) else None
        try:
            result = run_step(step)
        except Exception as exc:
            details = _error_details(exc)
            failed_step = index
            error = {
                "阶段": "执行",
                "code": details["code"],
                "message": details["message"],
            }
            execution_records.append({
                "步骤": index,
                "tool": tool,
                "ok": False,
                "error": details,
            })
            break

        if not isinstance(result, dict):
            details = _error_details(
                RuntimeError("run_step 返回了非对象结果")
            )
            failed_step = index
            error = {
                "阶段": "执行",
                "code": details["code"],
                "message": details["message"],
            }
            execution_records.append({
                "步骤": index,
                "tool": tool,
                "ok": False,
                "error": details,
            })
            break

        step_ok = result.get("ok") is True
        step_error = (
            _error_details(result.get("error"))
            if result.get("error") is not None
            else None
        )
        execution_records.append({
            "步骤": index,
            "tool": tool,
            "ok": step_ok,
            "error": step_error,
        })
        if not step_ok:
            failed_step = index
            error = {
                "阶段": "执行",
                "code": step_error["code"] if step_error else "unknown",
                "message": (
                    step_error["message"]
                    if step_error
                    else "工具返回 ok=False"
                ),
            }
            break
        successful_steps += 1

    execution_ms = _elapsed_ms(execution_start)
    total_ms = _elapsed_ms(total_start)

    return {
        "ok": failed_step is None,
        "规划模型": config["planning_model"],
        "steps": steps,
        "refine_relative": refine_relative,
        "执行步数": successful_steps,
        "失败步骤": failed_step,
        "错误": error,
        "执行记录": execution_records,
        "用量": _usage_summary(planning_usage, refine_result),
        "耗时毫秒": {
            "规划LLM": planning_ms,
            "二次定位": refine_ms,
            "执行": execution_ms,
            "总计": total_ms,
        },
        "路径": {
            "原始截图": screenshot_path,
            "规划截图": planning_image_path,
        },
    }
