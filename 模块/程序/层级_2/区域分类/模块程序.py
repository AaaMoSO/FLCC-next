"""区域分类模块。

公开函数 ``classify_region`` 对 region 选区截图进行类型分类和候选类型校验。
初次分类只使用根目录类型表；校验阶段使用候选类型的类型描述、校验图和
当前截图。校验失败时把候选类型加入排除列表并重新分类。

分类使用 DeepSeek、Hy-4 或本地 Qwen3.5 2B，模型由配置选择。
程序决策只读取分类 JSON 的 type_id 和校验 JSON 的 match；
reason、evidence、matched_evidence、conflict_evidence、missing_evidence
仅用于日志、记录和下一轮提示词反馈。

本模块不执行类型对应的操作方法。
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
from 模块.程序.层级_1.Qwen3_5_2B调用.模块程序 import call_qwen35_2b
from 模块.程序.层级_1.选区截图.模块程序 import grab_region_image
from 模块.程序.层级_1.变量计时器.模块程序 import start_timing, stop_timing

__all__ = ["classify_region"]

_MODULE_DIR = Path(__file__).resolve().parent
_BASE_CONFIG_PATH = _MODULE_DIR / "基础配置.json"
_PRIORITY_CONFIG_PATH = _MODULE_DIR / "优先配置.json"
_UNKNOWN_TYPE_ID = "XXX"
_DEFAULT_UNKNOWN_DESCRIPTION = "除上述情况外的任何异常。"
# 程序决策字段：分类只看 type_id，校验只看 match。
# reason 仅作为日志和调试记录保存，不参与分支判断。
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
        raise RuntimeError(f"无法读取区域分类配置：{config_path}") from exc

    if not isinstance(config, dict):
        raise ValueError("区域分类配置根节点必须是 JSON 对象")

    region_file = config.get("region_file")
    if not isinstance(region_file, str) or not region_file.strip():
        raise ValueError("region_file 必须是非空字符串")

    classification_root = config.get("classification_root")
    if not isinstance(classification_root, str) or not classification_root.strip():
        raise ValueError("classification_root 必须是非空字符串")

    classification_prompt = config.get("classification_prompt")
    if not isinstance(classification_prompt, str) or not classification_prompt.strip():
        raise ValueError("classification_prompt 必须是非空字符串")

    validation_prompt = config.get("validation_prompt")
    if not isinstance(validation_prompt, str) or not validation_prompt.strip():
        raise ValueError("validation_prompt 必须是非空字符串")

    model = config.get("model")
    if not isinstance(model, str):
        raise ValueError("model 必须是字符串")
    normalized_model = model.strip().lower().replace("-", "_").replace(".", "_")
    if normalized_model not in {"deepseek", "hy4", "qwen3_5_2b"}:
        raise ValueError("model 只能是 deepseek、hy4 或 qwen3_5_2b")

    qwen_max_tokens = config.get("qwen_max_tokens", 512)
    if (
        isinstance(qwen_max_tokens, bool)
        or not isinstance(qwen_max_tokens, int)
        or qwen_max_tokens < 1
    ):
        raise ValueError("qwen_max_tokens 必须是大于等于 1 的整数")

    max_rounds = config.get("max_rounds")
    if (
        isinstance(max_rounds, bool)
        or not isinstance(max_rounds, int)
        or max_rounds < 1
    ):
        raise ValueError("max_rounds 必须是大于等于 1 的整数")

    max_invalid_retries = config.get("max_invalid_retries")
    if (
        isinstance(max_invalid_retries, bool)
        or not isinstance(max_invalid_retries, int)
        or max_invalid_retries < 0
    ):
        raise ValueError("max_invalid_retries 必须是大于等于 0 的整数")

    image_detail = config.get("image_detail")
    if not isinstance(image_detail, str) or not image_detail.strip():
        raise ValueError("image_detail 必须是非空字符串")

    return {
        "region_file": _resolve_module_path(region_file.strip()),
        "classification_root": _resolve_module_path(classification_root.strip()),
        "classification_prompt": _resolve_module_path(classification_prompt.strip()),
        "validation_prompt": _resolve_module_path(validation_prompt.strip()),
        "model": normalized_model,
        "qwen_max_tokens": qwen_max_tokens,
        "max_rounds": max_rounds,
        "max_invalid_retries": max_invalid_retries,
        "image_detail": image_detail.strip(),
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


def _split_type_line(line: str) -> tuple[str, str]:
    if ":" in line:
        type_id, description = line.split(":", 1)
    elif "：" in line:
        type_id, description = line.split("：", 1)
    else:
        raise RuntimeError(f"类型表行缺少冒号：{line!r}")
    type_id = type_id.strip()
    description = description.strip()
    if not type_id:
        raise RuntimeError(f"类型表行缺少类型编号：{line!r}")
    if not _TYPE_ID_PATTERN.fullmatch(type_id) or type_id in {".", ".."}:
        raise RuntimeError(f"类型编号非法：{type_id!r}")
    return type_id, description


def _load_type_definitions(
    classification_root: Path,
) -> tuple[dict[str, dict[str, Any]], str]:
    table_path = classification_root / "类型表.md"
    type_folder = classification_root / "类型"
    table_text = _read_text(table_path, "类型表")

    raw_types: dict[str, str] = {}
    unknown_description = _DEFAULT_UNKNOWN_DESCRIPTION
    for raw_line in table_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        type_id, description = _split_type_line(line)
        if type_id.upper() == _UNKNOWN_TYPE_ID:
            if description:
                unknown_description = description
            continue
        if not description:
            continue
        if type_id in raw_types:
            raise RuntimeError(f"类型表中存在重复编号：{type_id}")
        raw_types[type_id] = description

    if not raw_types:
        raise RuntimeError("类型表没有可分类的有效类型")

    if not type_folder.is_dir():
        raise RuntimeError(f"类型目录不存在：{type_folder}")

    definitions: dict[str, dict[str, Any]] = {}
    for type_id, table_description in raw_types.items():
        type_dir = type_folder / type_id
        if not type_dir.is_dir():
            raise RuntimeError(f"类型目录不存在：{type_dir}")
        description_path = type_dir / "类型描述.md"
        validation_image_path = type_dir / "类型校验图.png"
        if not validation_image_path.is_file():
            raise RuntimeError(f"类型校验图不存在：{validation_image_path}")
        descriptions = _read_text(description_path, f"类型 {type_id} 的类型描述")
        definitions[type_id] = {
            "type_id": type_id,
            "table_description": table_description,
            "description": descriptions,
            "validation_image_path": validation_image_path,
        }
    return definitions, unknown_description


def _render_type_table(
    definitions: dict[str, dict[str, Any]],
    unknown_description: str,
) -> str:
    lines = [
        f"{type_id}: {definition['table_description']}"
        for type_id, definition in definitions.items()
    ]
    lines.append(f"{_UNKNOWN_TYPE_ID}: {unknown_description}")
    return "\n".join(lines)


def _image_data_url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return (
        "data:image/png;base64,"
        + base64.b64encode(buffer.getvalue()).decode("ascii")
    )


def _image_block(data_url: str, detail: str) -> dict[str, Any]:
    return {
        "type": "image_url",
        "image_url": {
            "url": data_url,
            "detail": detail,
        },
    }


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


def _log_reason(value: Any) -> str:
    """把 reason 转为日志文本，不参与程序判断。"""
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    return str(value)


def _log_evidence(value: Any) -> list[str]:
    """把 evidence 转为日志/反馈文本，不参与程序决策。"""
    if not isinstance(value, list):
        return []
    result: list[str] = []
    for item in value:
        text = str(item).strip() if item is not None else ""
        if text:
            result.append(text)
    return result


def _parse_classification_response(response: Any) -> tuple[str, str, list[str]]:
    content = _extract_message_content(response)
    if not isinstance(content, dict):
        raise RuntimeError("分类输出必须是 JSON 对象")
    type_id = content.get("type_id")
    if not isinstance(type_id, str) or not type_id.strip():
        raise RuntimeError("分类输出缺少非空 type_id")
    reason = _log_reason(content.get("reason"))
    evidence = _log_evidence(content.get("evidence"))
    return type_id.strip(), reason, evidence


def _parse_validation_response(
    response: Any,
) -> tuple[bool, str, list[str], list[str], list[str]]:
    content = _extract_message_content(response)
    if not isinstance(content, dict):
        raise RuntimeError("校验输出必须是 JSON 对象")
    match = content.get("match")
    if not isinstance(match, bool):
        raise RuntimeError("校验输出 match 必须是布尔值")
    reason = _log_reason(content.get("reason"))
    matched_evidence = _log_evidence(content.get("matched_evidence"))
    conflict_evidence = _log_evidence(content.get("conflict_evidence"))
    missing_evidence = _log_evidence(content.get("missing_evidence"))
    return match, reason, matched_evidence, conflict_evidence, missing_evidence


def _call_model(
    content: list[dict[str, Any]],
    model: str,
    qwen_max_tokens: int,
) -> tuple[dict[str, Any], dict[str, int | float]]:
    if model == "qwen3_5_2b":
        response = call_qwen35_2b(
            [{"role": "user", "content": content}],
            max_tokens=qwen_max_tokens,
            temperature=0,
            response_format={"type": "json_object"},
            chat_template_kwargs={"enable_thinking": False},
        )
    elif model == "hy4":
        response = call_hy4_flash(
            [{"role": "user", "content": content}],
            json_mode=True,
        )
    else:
        response = call_LLM(content, json_mode=True)
    return response, get_token_usage(response)


def _build_classification_content(
    fixed_prompt: str,
    type_table: str,
    screenshot_data_url: str,
    image_detail: str,
    excluded_type_ids: list[str],
    correction: str | None = None,
    validation_feedback: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    text = (
        fixed_prompt
        + "\n\n资料 A：可用类型表\n"
        + type_table
        + "\n\n资料 B：当前 region 截图，见下图。"
    )
    content: list[dict[str, Any]] = [
        {"type": "text", "text": text},
        _image_block(screenshot_data_url, image_detail),
    ]
    tail_parts: list[str] = []
    if excluded_type_ids:
        tail_parts.append(
            "可用类型限制：本轮禁止选择以下已经校验失败的类型："
            + "、".join(excluded_type_ids)
            + "。只能从其余类型中选择；若没有符合项，返回 XXX。"
        )
    if validation_feedback:
        previous_id = validation_feedback.get("candidate_type_id", "")
        previous_evidence = validation_feedback.get("classification_evidence", [])
        conflict = validation_feedback.get("conflict_evidence", [])
        missing = validation_feedback.get("missing_evidence", [])
        previous_reason = validation_feedback.get("validation_reason", "")
        feedback_lines = [
            "上一轮校验反馈：",
            f"上一轮候选类型：{previous_id}",
            "分类器上一轮证据：",
        ]
        feedback_lines.extend(f"- {item}" for item in previous_evidence)
        feedback_lines.append("校验器冲突证据：")
        feedback_lines.extend(f"- {item}" for item in conflict)
        feedback_lines.append("校验器缺失证据：")
        feedback_lines.extend(f"- {item}" for item in missing)
        feedback_lines.append(f"校验器理由：{previous_reason}")
        tail_parts.append("\n".join(feedback_lines))
    if correction:
        tail_parts.append(correction)
    if tail_parts:
        content.append({
            "type": "text",
            "text": "\n\n".join(tail_parts),
        })
    return content


def _build_validation_content(
    fixed_prompt: str,
    type_definition: dict[str, Any],
    validation_image_data_url: str,
    screenshot_data_url: str,
    image_detail: str,
    classification_evidence: list[str],
    classification_reason: str,
) -> list[dict[str, Any]]:
    evidence_lines = "\n".join(f"- {item}" for item in classification_evidence)
    if not evidence_lines:
        evidence_lines = "- 分类器未提供结构化证据"
    text = (
        fixed_prompt
        + "\n\n资料 A：候选类型编号和类型描述\n"
        + f"类型编号：{type_definition['type_id']}\n"
        + f"类型描述：{type_definition['description']}\n\n"
        + "资料 B：候选类型校验图，见下图。\n"
        + "资料 C：当前 region 截图，见下图。\n\n"
        + "资料 D：分类器提供的分类证据\n"
        + evidence_lines
        + f"\n分类器理由：{classification_reason}"
    )
    return [
        {"type": "text", "text": text},
        _image_block(validation_image_data_url, image_detail),
        _image_block(screenshot_data_url, image_detail),
    ]


def _aggregate_usages(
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


def _combine_usage(
    first: dict[str, int | float],
    second: dict[str, int | float],
) -> dict[str, int | float]:
    total_input = int(first["输入token"]) + int(second["输入token"])
    total_output = int(first["输出token"]) + int(second["输出token"])
    cached_tokens = (
        float(first["输入token"]) * float(first["缓存命中率"]) / 100
        + float(second["输入token"]) * float(second["缓存命中率"]) / 100
    )
    return {
        "输入token": total_input,
        "输出token": total_output,
        "缓存命中率": (
            round(cached_tokens / total_input * 100, 1)
            if total_input
            else 0.0
        ),
    }


def _classify_round(
    fixed_prompt: str,
    type_table: str,
    screenshot_data_url: str,
    image_detail: str,
    excluded_type_ids: list[str],
    definitions: dict[str, dict[str, Any]],
    model: str,
    qwen_max_tokens: int,
    max_invalid_retries: int,
    validation_feedback: dict[str, Any] | None = None,
) -> tuple[str, str, list[str], list[dict[str, int | float]], int, int]:
    usages: list[dict[str, int | float]] = []
    calls = 0
    invalid_responses = 0
    correction: str | None = None

    for _ in range(max_invalid_retries + 1):
        content = _build_classification_content(
            fixed_prompt,
            type_table,
            screenshot_data_url,
            image_detail,
            excluded_type_ids,
            correction,
            validation_feedback,
        )
        calls += 1
        try:
            response, usage = _call_model(content, model, qwen_max_tokens)
            usages.append(usage)
            type_id, reason, evidence = _parse_classification_response(response)
            # 只使用 type_id 控制分类流程；reason 只做记录。
            if type_id.upper() == _UNKNOWN_TYPE_ID:
                return _UNKNOWN_TYPE_ID, reason, evidence, usages, calls, invalid_responses
            if type_id not in definitions:
                raise RuntimeError(f"分类输出了类型表中不存在的编号：{type_id}")
            if type_id in excluded_type_ids:
                raise RuntimeError(f"分类输出了本轮已排除的类型：{type_id}")
            return type_id, reason, evidence, usages, calls, invalid_responses
        except Exception as exc:
            invalid_responses += 1
            correction = (
                "上一轮分类输出无效："
                f"{type(exc).__name__}: {exc}。"
                "请重新判断，只输出符合要求的 JSON；"
                "type_id 必须是可用类型表或 XXX 中的值，且不得选择已排除类型。"
            )

    raise RuntimeError(
        f"分类响应连续 {max_invalid_retries + 1} 次无效，最后一次错误：{correction}"
    )


def _validate_candidate(
    fixed_prompt: str,
    type_definition: dict[str, Any],
    validation_image_data_url: str,
    screenshot_data_url: str,
    image_detail: str,
    model: str,
    qwen_max_tokens: int,
    max_invalid_retries: int,
    classification_evidence: list[str],
    classification_reason: str,
) -> tuple[bool, str, list[str], list[str], list[str], list[dict[str, int | float]], int, int]:
    usages: list[dict[str, int | float]] = []
    calls = 0
    invalid_responses = 0
    correction: str | None = None

    for _ in range(max_invalid_retries + 1):
        content = _build_validation_content(
            fixed_prompt,
            type_definition,
            validation_image_data_url,
            screenshot_data_url,
            image_detail,
            classification_evidence,
            classification_reason,
        )
        if correction:
            content.append({
                "type": "text",
                "text": correction,
            })
        calls += 1
        try:
            response, usage = _call_model(content, model, qwen_max_tokens)
            usages.append(usage)
            match, reason, matched_evidence, conflict_evidence, missing_evidence = (
                _parse_validation_response(response)
            )
            # 只使用 match 控制校验结果；其余字段只做记录与下一轮反馈。
            return (
                match,
                reason,
                matched_evidence,
                conflict_evidence,
                missing_evidence,
                usages,
                calls,
                invalid_responses,
            )
        except Exception as exc:
            invalid_responses += 1
            correction = (
                "上一轮校验输出无效："
                f"{type(exc).__name__}: {exc}。"
                "请只输出符合要求的 JSON，match 必须是布尔值 true 或 false。"
            )

    raise RuntimeError(
        f"校验响应连续 {max_invalid_retries + 1} 次无效，最后一次错误：{correction}"
    )


def _zero_usage() -> dict[str, int | float]:
    return {"输入token": 0, "输出token": 0, "缓存命中率": 0.0}


def classify_region(
    region_file: str | Path | None = None,
    *,
    max_rounds: int | None = None,
) -> dict[str, Any]:
    """对 region 选区进行分类和类型校验。

    Args:
        region_file: region JSON 文件路径；为 None 时读取配置。
        max_rounds: 最多分类校验轮数；为 None 时读取配置，显式传入时
            必须大于等于 1。

    Returns:
        详细结果字典，包含类型编号、是否已知、排除类型、逐轮记录、
        调用统计、token 用量和耗时。

    Raises:
        ValueError: 参数或配置非法。
        FileNotFoundError: region 文件不存在。
        RuntimeError: 类型依据缺失、模型调用失败，或无效响应超过内部重试上限。
    """
    total_start = start_timing()
    config = _load_config()

    if max_rounds is None:
        effective_max_rounds = config["max_rounds"]
    else:
        if (
            isinstance(max_rounds, bool)
            or not isinstance(max_rounds, int)
            or max_rounds < 1
        ):
            raise ValueError("max_rounds 必须是大于等于 1 的整数或 None")
        effective_max_rounds = max_rounds

    effective_region_file = (
        region_file if region_file is not None else config["region_file"]
    )
    if not isinstance(effective_region_file, (str, Path)):
        raise ValueError("region_file 必须是字符串、Path 或 None")
    region_path = Path(effective_region_file).expanduser()
    if not region_path.is_absolute():
        region_path = (Path.cwd() / region_path).resolve()
    if not region_path.is_file():
        raise FileNotFoundError(f"region 文件不存在：{region_path}")

    classification_prompt = _read_text(
        config["classification_prompt"],
        "分类任务提示词",
    )
    validation_prompt = _read_text(
        config["validation_prompt"],
        "校验任务提示词",
    )
    definitions, unknown_description = _load_type_definitions(
        config["classification_root"]
    )
    type_table = _render_type_table(definitions, unknown_description)

    current_image = grab_region_image(region_path)
    screenshot_data_url = _image_data_url(current_image)

    excluded_type_ids: list[str] = []
    records: list[dict[str, Any]] = []
    classification_usages: list[dict[str, int | float]] = []
    validation_usages: list[dict[str, int | float]] = []
    classification_calls = 0
    validation_calls = 0
    invalid_responses = 0
    validation_failures = 0
    classification_ms = 0.0
    validation_ms = 0.0
    final_type_id = _UNKNOWN_TYPE_ID
    validation_feedback: dict[str, Any] | None = None

    for round_index in range(1, effective_max_rounds + 1):
        allowed_ids = [
            type_id for type_id in definitions
            if type_id not in excluded_type_ids
        ]
        if not allowed_ids:
            break

        classification_start = start_timing()
        (
            type_id,
            classification_reason,
            classification_evidence,
            usages,
            calls,
            invalid_count,
        ) = _classify_round(
            classification_prompt,
            type_table,
            screenshot_data_url,
            config["image_detail"],
            excluded_type_ids,
            definitions,
            config["model"],
            config["qwen_max_tokens"],
            config["max_invalid_retries"],
            validation_feedback,
        )
        classification_ms += float(stop_timing(classification_start, "ms", 1))
        classification_usages.extend(usages)
        classification_calls += calls
        invalid_responses += invalid_count

        record: dict[str, Any] = {
            "轮次": round_index,
            "分类": {
                "type_id": type_id,
                "evidence": classification_evidence,
                "reason": classification_reason,
            },
            "校验": None,
        }

        if type_id.upper() == _UNKNOWN_TYPE_ID:
            records.append(record)
            final_type_id = _UNKNOWN_TYPE_ID
            break

        definition = definitions[type_id]
        with Image.open(definition["validation_image_path"]) as source:
            validation_image = source.convert("RGB")
        validation_image_data_url = _image_data_url(validation_image)

        validation_start = start_timing()
        (
            match,
            validation_reason,
            matched_evidence,
            conflict_evidence,
            missing_evidence,
            usages,
            calls,
            invalid_count,
        ) = _validate_candidate(
            validation_prompt,
            definition,
            validation_image_data_url,
            screenshot_data_url,
            config["image_detail"],
            config["model"],
            config["qwen_max_tokens"],
            config["max_invalid_retries"],
            classification_evidence,
            classification_reason,
        )
        validation_ms += float(stop_timing(validation_start, "ms", 1))
        validation_usages.extend(usages)
        validation_calls += calls
        invalid_responses += invalid_count

        record["校验"] = {
            "match": match,
            "matched_evidence": matched_evidence,
            "conflict_evidence": conflict_evidence,
            "missing_evidence": missing_evidence,
            "reason": validation_reason,
        }
        records.append(record)

        if match:
            final_type_id = type_id
            break

        validation_failures += 1
        excluded_type_ids.append(type_id)
        validation_feedback = {
            "candidate_type_id": type_id,
            "classification_evidence": classification_evidence,
            "conflict_evidence": conflict_evidence,
            "missing_evidence": missing_evidence,
            "validation_reason": validation_reason,
        }

    classification_usage = _aggregate_usages(classification_usages)
    validation_usage = _aggregate_usages(validation_usages)
    total_usage = _combine_usage(classification_usage, validation_usage)
    total_ms = float(stop_timing(total_start, "ms", 1))

    return {
        "类型编号": final_type_id,
        "是否已知": final_type_id.upper() != _UNKNOWN_TYPE_ID,
        "排除类型": excluded_type_ids,
        "记录": records,
        "统计": {
            "分类调用次数": classification_calls,
            "校验调用次数": validation_calls,
            "无效响应次数": invalid_responses,
            "校验失败次数": validation_failures,
        },
        "用量": {
            "分类": classification_usage,
            "校验": validation_usage,
            "合计": total_usage,
        },
        "耗时毫秒": {
            "分类": round(classification_ms, 1),
            "校验": round(validation_ms, 1),
            "总计": total_ms,
        },
    }
