"""下一步规划模块。

公开函数 ``plan_next_step`` 根据类型编号、本轮任务上下文、对应类型的
操作方法以及当前 region 截图，调用一次 LLM 同时判断任务是否完成，
并在未完成时给出下一步自然语言规划。

本模块不执行任何鼠标或键盘操作。
"""

from __future__ import annotations

import base64
import io
import json
import re
from pathlib import Path
from typing import Any

from PIL import Image

from 模块.程序.层级_1.Deepseekv4_1flash调用.模块程序 import (
    call_LLM,
    get_token_usage,
)
from 模块.程序.层级_1.hy_4_flash调用.模块程序 import call_hy4_flash
from 模块.程序.层级_1.选区截图.模块程序 import grab_region_image
from 模块.程序.层级_1.变量计时器.模块程序 import start_timing, stop_timing

__all__ = ["plan_next_step", "append_plan_context"]

_MODULE_DIR = Path(__file__).resolve().parent
_BASE_CONFIG_PATH = _MODULE_DIR / "基础配置.json"
_PRIORITY_CONFIG_PATH = _MODULE_DIR / "优先配置.json"
_TYPE_ID_PATTERN = re.compile(r"^[^/\\:：]+$")


def _resolve_module_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = (_MODULE_DIR / path).resolve()
    return path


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
        raise RuntimeError(f"无法读取下一步规划配置：{config_path}") from exc

    if not isinstance(config, dict):
        raise ValueError("下一步规划配置根节点必须是 JSON 对象")

    region_file = config.get("region_file")
    if not isinstance(region_file, str) or not region_file.strip():
        raise ValueError("region_file 必须是非空字符串")

    classification_root = config.get("classification_root")
    if not isinstance(classification_root, str) or not classification_root.strip():
        raise ValueError("classification_root 必须是非空字符串")

    prompt_file = config.get("prompt_file")
    if not isinstance(prompt_file, str) or not prompt_file.strip():
        raise ValueError("prompt_file 必须是非空字符串")

    model = config.get("model")
    if not isinstance(model, str) or model.strip().lower() not in {"deepseek", "hy4"}:
        raise ValueError("model 只能是 deepseek 或 hy4")

    image_detail = config.get("image_detail")
    if not isinstance(image_detail, str) or not image_detail.strip():
        raise ValueError("image_detail 必须是非空字符串")

    single_action_type_ids = config.get("single_action_type_ids", [])
    if not isinstance(single_action_type_ids, list):
        raise ValueError("single_action_type_ids 必须是字符串数组")
    normalized_single_action_ids: list[str] = []
    for index, item in enumerate(single_action_type_ids):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(
                f"single_action_type_ids[{index}] 必须是非空字符串"
            )
        normalized_single_action_ids.append(item.strip())

    return {
        "region_file": _resolve_module_path(region_file.strip()),
        "classification_root": _resolve_module_path(classification_root.strip()),
        "prompt_file": _resolve_module_path(prompt_file.strip()),
        "model": model.strip().lower(),
        "image_detail": image_detail.strip(),
        "single_action_type_ids": normalized_single_action_ids,
    }


def _read_text(path: Path, description: str) -> str:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError as exc:
        raise RuntimeError(f"{description}不存在：{path}") from exc
    except OSError as exc:
        raise RuntimeError(f"无法读取{description}：{path}") from exc
    if not text.strip():
        raise RuntimeError(f"{description}不能为空：{path}")
    return text.strip()


def _validate_task_id(task_id: Any) -> str:
    if not isinstance(task_id, str) or not task_id.strip():
        raise ValueError("task_id 必须是非空字符串")
    value = task_id.strip()
    if (
        not _TYPE_ID_PATTERN.fullmatch(value)
        or value in {".", ".."}
        or value.upper() == "XXX"
    ):
        raise ValueError(f"task_id 非法：{task_id!r}")
    return value


def _image_data_url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return (
        "data:image/png;base64,"
        + base64.b64encode(buffer.getvalue()).decode("ascii")
    )


def _build_content(
    fixed_prompt: str,
    task_id: str,
    operation_method: str,
    task_context: str,
    screenshot_data_url: str,
    image_detail: str,
) -> list[dict[str, Any]]:
    context_lines = [line for line in task_context.splitlines() if line.strip()]
    context_step_count = len(context_lines)
    context_text = (
        task_context
        if task_context.strip()
        else "上下文为空，本轮尚未进行任何规划步骤。"
    )
    text = (
        fixed_prompt
        + "\n\n资料 A：类型编号与操作方法\n"
        + f"类型编号：{task_id}\n"
        + operation_method
        + "\n\n资料 B：本轮任务上下文\n"
        + f"本轮已有规划步数：{context_step_count}\n"
        + context_text
        + "\n\n资料 C：当前 region 截图，见下图。"
    )
    return [
        {"type": "text", "text": text},
        {
            "type": "image_url",
            "image_url": {
                "url": screenshot_data_url,
                "detail": image_detail,
            },
        },
    ]


def _call_model(
    content: list[dict[str, Any]],
    model: str,
) -> tuple[dict[str, Any], dict[str, int | float]]:
    if model == "hy4":
        response = call_hy4_flash(
            [{"role": "user", "content": content}],
            json_mode=True,
        )
    else:
        response = call_LLM(content, json_mode=True)
    return response, get_token_usage(response)


def _extract_message_content(response: Any) -> Any:
    if not isinstance(response, dict):
        raise RuntimeError("模型响应不是 JSON 对象")
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RuntimeError("模型响应缺少 choices")
    choice = choices[0]
    message = choice.get("message") if isinstance(choice, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, (dict, list)):
        return content
    if not isinstance(content, str):
        raise RuntimeError("模型响应缺少可解析的 content")
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise RuntimeError("模型输出不是合法 JSON") from exc


def _parse_plan_response(response: Any) -> tuple[bool, str | None, str]:
    content = _extract_message_content(response)
    if not isinstance(content, dict):
        raise RuntimeError("规划输出必须是 JSON 对象")

    completed = content.get("completed")
    if not isinstance(completed, bool):
        raise RuntimeError("规划输出 completed 必须是布尔值")

    reason = content.get("reason", "")
    if not isinstance(reason, str):
        reason = str(reason)

    next_step = content.get("next_step")
    if completed:
        return True, None, reason

    if not isinstance(next_step, str) or not next_step.strip():
        raise RuntimeError("任务未完成时 next_step 必须是非空字符串")
    return False, next_step.strip(), reason


def plan_next_step(
    task_id: str,
    task_context: str,
    *,
    region_file: str | Path | None = None,
) -> dict[str, Any]:
    """判断任务是否完成，并在未完成时生成下一步自然语言规划。

    Args:
        task_id: 类型编号，例如 ``"001"``。
        task_context: 本轮任务上下文。可以是空字符串。
        region_file: region JSON 文件路径；为 None 时使用配置中的
            ``region_file``。

    Returns:
        包含类型编号、是否完成、下一步规划、判断依据、token 用量和耗时的字典。

    Raises:
        ValueError: 参数或配置非法。
        RuntimeError: 操作方法、提示词缺失，截图失败，模型调用失败或输出格式非法。
    """
    validated_task_id = _validate_task_id(task_id)
    if not isinstance(task_context, str):
        raise ValueError("task_context 必须是字符串")
    if region_file is not None and not isinstance(region_file, (str, Path)):
        raise ValueError("region_file 必须是字符串、Path 或 None")

    config = _load_config()
    effective_region_file = (
        region_file if region_file is not None else config["region_file"]
    )
    region_path = Path(effective_region_file).expanduser()
    if not region_path.is_absolute():
        region_path = (Path.cwd() / region_path).resolve()
    if not region_path.is_file():
        raise FileNotFoundError(f"region 文件不存在：{region_path}")
    type_dir = config["classification_root"] / "类型" / validated_task_id
    operation_method_path = type_dir / "操作方法.md"
    operation_method = _read_text(
        operation_method_path,
        f"类型 {validated_task_id} 的操作方法",
    )
    fixed_prompt = _read_text(config["prompt_file"], "下一步规划提示词")

    total_start = start_timing()
    context_step_count = len(
        [line for line in task_context.splitlines() if line.strip()]
    )
    if (
        validated_task_id in config["single_action_type_ids"]
        and context_step_count >= 1
    ):
        return {
            "类型编号": validated_task_id,
            "已完成": True,
            "下一步规划": None,
            "判断依据": (
                "该类型配置为单次动作类型。本轮已经产生至少一个规划步骤，"
                "停止在同一轮内重复执行，实际效果交由外层选区监控继续验证。"
            ),
            "用量": {
                "输入token": 0,
                "输出token": 0,
                "缓存命中率": 0.0,
            },
            "耗时毫秒": {
                "LLM": 0.0,
                "总计": float(stop_timing(total_start, "ms", 1)),
            },
        }

    screenshot = grab_region_image(region_path)
    screenshot_data_url = _image_data_url(screenshot)
    content = _build_content(
        fixed_prompt,
        validated_task_id,
        operation_method,
        task_context,
        screenshot_data_url,
        config["image_detail"],
    )

    llm_start = start_timing()
    response, usage = _call_model(content, config["model"])
    llm_ms = float(stop_timing(llm_start, "ms", 1))
    completed, next_step, reason = _parse_plan_response(response)
    total_ms = float(stop_timing(total_start, "ms", 1))

    return {
        "类型编号": validated_task_id,
        "已完成": completed,
        "下一步规划": next_step,
        "判断依据": reason,
        "用量": usage,
        "耗时毫秒": {
            "LLM": llm_ms,
            "总计": total_ms,
        },
    }

def append_plan_context(
    context: str,
    plan_result: dict[str, Any],
    step: int,
) -> str:
    """把本次规划结果拼接为一行新的任务上下文。

    Args:
        context: 已有上下文；可以为空字符串。
        plan_result: ``plan_next_step`` 返回的完整结果字典。调用方无需
            预先提取字段；本函数会自行读取其中的 ``下一步规划`` 和
            ``判断依据``。
        step: 当前步数，必须是从 1 开始的整数。

    Returns:
        拼接后的上下文字符串。格式为：
        ``第N步||判断依据：...||下一步规划：...``

    Raises:
        ValueError: 参数类型、步数或规划结果字段非法。
    """
    if not isinstance(context, str):
        raise ValueError("context 必须是字符串")
    if not isinstance(plan_result, dict):
        raise ValueError("plan_result 必须是字典")
    if isinstance(step, bool) or not isinstance(step, int) or step < 1:
        raise ValueError("step 必须是从 1 开始的整数")

    reason = plan_result.get("判断依据")
    if not isinstance(reason, str):
        raise ValueError("plan_result 缺少字符串字段：判断依据")

    next_step = plan_result.get("下一步规划")
    if next_step is None:
        next_step_text = "无"
    elif isinstance(next_step, str):
        next_step_text = next_step.strip() or "无"
    else:
        raise ValueError("plan_result.下一步规划 必须是字符串或 None")

    line = (
        f"第{step}步||判断依据：{reason.strip()}"
        f"||下一步规划：{next_step_text}"
    )
    if not context:
        return line
    return context.rstrip("\r\n") + "\n" + line
