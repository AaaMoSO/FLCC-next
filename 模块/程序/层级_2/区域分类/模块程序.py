"""区域分类模块。

公开函数 ``classify_region`` 对 region 选区截图进行类型分类和候选类型校验。
初次分类只使用根目录类型表；校验阶段假设候选类型成立，只读取该类型
``操作方法.md`` 中的「可执行性契约」，检查当前截图能否执行该类型方案。
校验明确不可执行时把候选类型加入排除列表，并且最多重新分类一次。

分类使用 DeepSeek、Hy-4 或本地 Qwen3.5 2B，模型由配置选择。
程序决策只读取分类 JSON 的 type_id，以及校验结果中由结构化的逐条件状态
推导出的可执行性；reason、evidence、critical_visible_text 等自然语言字段
仅用于日志和记录。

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
# 程序决策字段：分类只看 type_id；校验只看逐条件状态推导出的可执行性。
# reason、evidence、critical_visible_text 只做日志和记录，不参与分支判断。
_TYPE_ID_PATTERN = re.compile(r"^[^/\\:：]+$")
_OPERATION_CONTRACT_HEADING = "## 可执行性契约"
_VALIDATION_EXECUTABLE = "可执行"
_VALIDATION_NOT_EXECUTABLE = "不可执行"
_VALIDATION_UNCERTAIN = "不确定"
_VALIDATION_STATUS_VALUES = {"满足", "不满足", "看不清"}
_VALIDATION_HARD_BLOCK_PHRASES = {
    "004": (
        "AI助教",
        "AI 助教",
        "小智",
        "出题",
        "【判断题】",
        "判断题】",
        "A. 对",
        "B. 错",
    ),
}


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


def _extract_operation_contract(operation_method: str) -> str:
    """提取操作方法中的可执行性契约段；旧类型没有该段时使用全文。"""
    marker_index = operation_method.find(_OPERATION_CONTRACT_HEADING)
    if marker_index < 0:
        return operation_method.strip()
    section = operation_method[marker_index:]
    next_heading = section.find("\n## ", len(_OPERATION_CONTRACT_HEADING))
    if next_heading >= 0:
        section = section[:next_heading]
    return section.strip()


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
        operation_method_path = type_dir / "操作方法.md"
        validation_image_path = type_dir / "类型校验图.png"
        descriptions = _read_text(description_path, f"类型 {type_id} 的类型描述")
        operation_method = _read_text(
            operation_method_path,
            f"类型 {type_id} 的操作方法",
        )
        definitions[type_id] = {
            "type_id": type_id,
            "table_description": table_description,
            "description": descriptions,
            "operation_method": operation_method,
            "operation_contract": _extract_operation_contract(operation_method),
            "validation_image_path": (
                validation_image_path
                if validation_image_path.is_file()
                else None
            ),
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


def _normalize_validation_status(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    text = value.strip()
    aliases = {
        "满足": "满足",
        "已满足": "满足",
        "是": "满足",
        "true": "满足",
        "yes": "满足",
        "不满足": "不满足",
        "未满足": "不满足",
        "否": "不满足",
        "false": "不满足",
        "no": "不满足",
        "看不清": "看不清",
        "不确定": "看不清",
        "无法判断": "看不清",
        "unknown": "看不清",
    }
    return aliases.get(text.lower(), "")


def _normalize_can_execute(value: Any) -> str:
    if isinstance(value, bool):
        return _VALIDATION_EXECUTABLE if value else _VALIDATION_NOT_EXECUTABLE
    if not isinstance(value, str):
        return ""
    text = value.strip()
    aliases = {
        "可执行": _VALIDATION_EXECUTABLE,
        "可以执行": _VALIDATION_EXECUTABLE,
        "能执行": _VALIDATION_EXECUTABLE,
        "true": _VALIDATION_EXECUTABLE,
        "yes": _VALIDATION_EXECUTABLE,
        "不可执行": _VALIDATION_NOT_EXECUTABLE,
        "不能执行": _VALIDATION_NOT_EXECUTABLE,
        "无法执行": _VALIDATION_NOT_EXECUTABLE,
        "false": _VALIDATION_NOT_EXECUTABLE,
        "no": _VALIDATION_NOT_EXECUTABLE,
        "不确定": _VALIDATION_UNCERTAIN,
        "unknown": _VALIDATION_UNCERTAIN,
    }
    return aliases.get(text.lower(), "")


def _normalize_text_list(value: Any, *, max_items: int = 3) -> list[str]:
    if isinstance(value, str):
        items = [value]
    elif isinstance(value, list):
        items = value
    else:
        return []
    result: list[str] = []
    for item in items:
        text = str(item).strip() if item is not None else ""
        if text:
            result.append(text)
        if len(result) >= max_items:
            break
    return result


def _normalize_precondition_results(value: Any) -> list[dict[str, str]]:
    if not isinstance(value, list):
        return []
    result: list[dict[str, str]] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        condition = str(item.get("condition", "")).strip()
        status = _normalize_validation_status(item.get("status"))
        evidence = str(item.get("evidence", "")).strip()
        if not condition and not status and not evidence:
            continue
        result.append({
            "condition": condition,
            "status": status or "未知",
            "evidence": evidence,
        })
    return result


def _derive_validation_verdict(
    type_id: str,
    precondition_results: list[dict[str, str]],
    visible_text_items: list[str],
    model_verdict: str,
    blocking_evidence: list[str],
) -> tuple[str, list[str]]:
    """由结构化条件状态推导可执行性；不直接用自然语言 reason 做决定。"""
    statuses = [
        item["status"]
        for item in precondition_results
        if item["status"] in _VALIDATION_STATUS_VALUES
    ]
    if any(status == "不满足" for status in statuses):
        verdict = _VALIDATION_NOT_EXECUTABLE
    elif any(status == "看不清" for status in statuses):
        verdict = _VALIDATION_UNCERTAIN
    elif statuses and all(status == "满足" for status in statuses):
        verdict = _VALIDATION_EXECUTABLE
    elif model_verdict in {
        _VALIDATION_EXECUTABLE,
        _VALIDATION_NOT_EXECUTABLE,
        _VALIDATION_UNCERTAIN,
    }:
        verdict = model_verdict
    else:
        verdict = _VALIDATION_UNCERTAIN

    # 条件表全部满足，但模型明确报告了具体硬阻断项时，以硬阻断项为准。
    if (
        verdict == _VALIDATION_EXECUTABLE
        and model_verdict == _VALIDATION_NOT_EXECUTABLE
        and blocking_evidence
    ):
        verdict = _VALIDATION_NOT_EXECUTABLE

    hard_block_hits: list[str] = []
    phrases = _VALIDATION_HARD_BLOCK_PHRASES.get(type_id, ())
    if phrases:
        visible_text = " ".join(visible_text_items)
        hard_block_hits = [phrase for phrase in phrases if phrase in visible_text]
    if hard_block_hits:
        verdict = _VALIDATION_NOT_EXECUTABLE

    return verdict, hard_block_hits


def _parse_validation_response(
    response: Any,
    type_id: str,
) -> dict[str, Any]:
    content = _extract_message_content(response)
    if not isinstance(content, dict):
        raise RuntimeError("校验输出必须是 JSON 对象")

    precondition_results = _normalize_precondition_results(
        content.get("precondition_results")
    )
    critical_visible_text = _normalize_text_list(
        content.get("critical_visible_text"),
        max_items=3,
    )
    blocking_evidence = _log_evidence(content.get("blocking_evidence"))
    reason = _log_reason(content.get("reason"))
    model_verdict = _normalize_can_execute(content.get("can_execute"))

    # 兼容旧格式：只有 match 时映射为可执行/不可执行。
    if not precondition_results and not model_verdict:
        legacy_match = content.get("match")
        if isinstance(legacy_match, bool):
            model_verdict = (
                _VALIDATION_EXECUTABLE
                if legacy_match
                else _VALIDATION_NOT_EXECUTABLE
            )
        else:
            raise RuntimeError(
                "校验输出缺少 precondition_results 或可执行性字段"
            )

    visible_text_items = list(critical_visible_text)
    for item in precondition_results:
        # 只扫描画面证据，不扫描条件原文；条件原文本身可能包含硬阻断词。
        visible_text_items.append(item["evidence"])
    visible_text_items.extend(blocking_evidence)

    verdict, hard_block_hits = _derive_validation_verdict(
        type_id,
        precondition_results,
        visible_text_items,
        model_verdict,
        blocking_evidence,
    )

    missing_evidence = [
        f"{item['condition']}：{item['evidence']}"
        for item in precondition_results
        if item["status"] == "不满足" and item["evidence"]
    ]
    if missing_evidence:
        for item in missing_evidence:
            if item not in blocking_evidence:
                blocking_evidence.append(item)
    for phrase in hard_block_hits:
        marker = f"关键可见文字命中硬阻断词：{phrase}"
        if marker not in blocking_evidence:
            blocking_evidence.append(marker)

    # 「不可执行」必须有具体阻断证据；没有证据时降级为非反证的「不确定」。
    if verdict == _VALIDATION_NOT_EXECUTABLE and not blocking_evidence:
        verdict = _VALIDATION_UNCERTAIN

    return {
        "可执行性": verdict,
        "match": verdict == _VALIDATION_EXECUTABLE,
        "模型判定": model_verdict,
        "precondition_results": precondition_results,
        "critical_visible_text": critical_visible_text,
        "blocking_evidence": blocking_evidence,
        "reason": reason,
    }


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
    screenshot_data_url: str,
    image_detail: str,
) -> list[dict[str, Any]]:
    """构建可执行性校验请求。

    校验器只看到当前截图、假定类型和该类型的可执行性契约，不接收
    分类器的 evidence/reason，也不接收类型校验图，避免二次判断身份。
    """
    text = (
        fixed_prompt
        + "\n\n资料 A：假定类型编号、类型描述与可执行性契约\n"
        + f"类型编号：{type_definition['type_id']}\n"
        + f"类型描述：{type_definition['description']}\n\n"
        + type_definition["operation_contract"]
        + "\n\n资料 B：当前 region 截图，见下图。"
    )
    return [
        {"type": "text", "text": text},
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
    screenshot_data_url: str,
    image_detail: str,
    model: str,
    qwen_max_tokens: int,
    max_invalid_retries: int,
) -> tuple[dict[str, Any], list[dict[str, int | float]], int, int]:
    usages: list[dict[str, int | float]] = []
    calls = 0
    invalid_responses = 0
    correction: str | None = None

    for _ in range(max_invalid_retries + 1):
        content = _build_validation_content(
            fixed_prompt,
            type_definition,
            screenshot_data_url,
            image_detail,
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
            result = _parse_validation_response(
                response,
                type_definition["type_id"],
            )
            return result, usages, calls, invalid_responses
        except Exception as exc:
            invalid_responses += 1
            correction = (
                "上一轮校验输出无效："
                f"{type(exc).__name__}: {exc}。"
                "请只输出合法 JSON，必须包含 precondition_results 数组，"
                "且每项 status 只能是「满足」「不满足」「看不清」；"
                "can_execute 只能是「可执行」「不可执行」「不确定」；"
                "硬阻断项只能写入 blocking_evidence。"
            )

    return (
        {
            "可执行性": _VALIDATION_UNCERTAIN,
            "match": False,
            "模型判定": "",
            "precondition_results": [],
            "critical_visible_text": [],
            "blocking_evidence": [],
            "reason": (
                f"校验响应连续 {max_invalid_retries + 1} 次无效，"
                f"最后一次错误：{correction}"
            ),
            "错误": correction,
        },
        usages,
        calls,
        invalid_responses,
    )


def _zero_usage() -> dict[str, int | float]:
    return {"输入token": 0, "输出token": 0, "缓存命中率": 0.0}


def classify_region(
    region_file: str | Path | None = None,
    *,
    max_rounds: int | None = None,
) -> dict[str, Any]:
    """对 region 选区进行分类和候选类型可执行性校验。

    Args:
        region_file: region JSON 文件路径；为 None 时读取配置。
        max_rounds: 最多分类校验轮数；为 None 时读取配置，显式传入时
            必须大于等于 1。生产配置建议设为 2，即最多重新分类一次。

    Returns:
        详细结果字典，包含类型编号、是否已知、排除类型、逐轮记录、
        调用统计、token 用量和耗时。

    Raises:
        ValueError: 参数或配置非法。
        FileNotFoundError: region 文件不存在。
        RuntimeError: 类型依据或提示词缺失，无法完成初始化。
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
    validation_uncertain = 0
    classification_ms = 0.0
    validation_ms = 0.0
    final_type_id = _UNKNOWN_TYPE_ID
    last_candidate_id = _UNKNOWN_TYPE_ID
    validation_feedback: dict[str, Any] | None = None

    for round_index in range(1, effective_max_rounds + 1):
        allowed_ids = [
            type_id for type_id in definitions
            if type_id not in excluded_type_ids
        ]
        if not allowed_ids:
            break

        classification_start = start_timing()
        try:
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
        except Exception as exc:
            records.append({
                "轮次": round_index,
                "分类": {
                    "type_id": _UNKNOWN_TYPE_ID,
                    "evidence": [],
                    "reason": f"分类失败：{type(exc).__name__}: {exc}",
                },
                "校验": None,
                "错误": f"{type(exc).__name__}: {exc}",
            })
            final_type_id = _UNKNOWN_TYPE_ID
            break
        finally:
            classification_ms += float(
                stop_timing(classification_start, "ms", 1)
            )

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
        validation_start = start_timing()
        (
            validation_result,
            usages,
            calls,
            invalid_count,
        ) = _validate_candidate(
            validation_prompt,
            definition,
            screenshot_data_url,
            config["image_detail"],
            config["model"],
            config["qwen_max_tokens"],
            config["max_invalid_retries"],
        )
        validation_ms += float(stop_timing(validation_start, "ms", 1))
        validation_usages.extend(usages)
        validation_calls += calls
        invalid_responses += invalid_count

        verdict = validation_result["可执行性"]
        record["校验"] = validation_result
        last_candidate_id = type_id

        if verdict in {_VALIDATION_EXECUTABLE, _VALIDATION_UNCERTAIN}:
            if verdict == _VALIDATION_UNCERTAIN and "错误" in validation_result:
                record["接受判定"] = "输出无效，本轮返回 XXX"
                records.append(record)
                final_type_id = _UNKNOWN_TYPE_ID
                break
            record["接受判定"] = (
                "可执行"
                if verdict == _VALIDATION_EXECUTABLE
                else "不确定，按未发现反证接受"
            )
            records.append(record)
            final_type_id = type_id
            if verdict == _VALIDATION_UNCERTAIN:
                validation_uncertain += 1
            break

        record["接受判定"] = "不可执行，排除候选并重新分类"
        records.append(record)
        validation_failures += 1
        excluded_type_ids.append(type_id)
        missing_evidence = [
            f"{item['condition']}：{item['evidence']}"
            for item in validation_result["precondition_results"]
            if item["status"] == "不满足" and item["evidence"]
        ]
        validation_feedback = {
            "candidate_type_id": type_id,
            "classification_evidence": classification_evidence,
            "conflict_evidence": validation_result["blocking_evidence"],
            "missing_evidence": missing_evidence,
            "validation_reason": validation_result["reason"],
        }

    classification_usage = _aggregate_usages(classification_usages)
    validation_usage = _aggregate_usages(validation_usages)
    total_usage = _combine_usage(classification_usage, validation_usage)
    total_ms = float(stop_timing(total_start, "ms", 1))

    return {
        "类型编号": final_type_id,
        "是否已知": final_type_id.upper() != _UNKNOWN_TYPE_ID,
        "最后候选类型": last_candidate_id,
        "排除类型": excluded_type_ids,
        "记录": records,
        "统计": {
            "分类调用次数": classification_calls,
            "校验调用次数": validation_calls,
            "无效响应次数": invalid_responses,
            "校验失败次数": validation_failures,
            "校验不可执行次数": validation_failures,
            "校验不确定次数": validation_uncertain,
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
