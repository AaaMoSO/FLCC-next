"""工具调用模块。

本模块是层级_2的单步调度器：显式导入层级_1的键盘操作和鼠标操作模块，
根据步骤中的 tool 字段选择对应工具，并把 value 原样交给该工具的 execute。
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any, Callable

from 模块.程序.层级_1.键盘操作.模块程序 import execute as _keyboard_execute
from 模块.程序.层级_1.鼠标操作.模块程序 import execute as _mouse_execute

__all__ = ["run_step"]

_ToolExecutor = Callable[..., dict[str, Any]]

_TOOL_EXECUTORS: dict[str, _ToolExecutor] = {
    "键盘操作": _keyboard_execute,
    "鼠标操作": _mouse_execute,
}


class _ProtocolError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _validate_step(step: Any) -> dict[str, Any]:
    if not isinstance(step, dict):
        raise _ProtocolError("protocol/invalid-step", "step 必须是 JSON 对象")

    unknown_fields = set(step) - {"kind", "tool", "value"}
    if unknown_fields:
        raise _ProtocolError(
            "protocol/invalid-step",
            f"step 包含未知字段：{sorted(unknown_fields)}",
        )

    kind = step.get("kind")
    tool = step.get("tool")
    value = step.get("value")
    if not isinstance(kind, str) or kind == "":
        raise _ProtocolError("protocol/invalid-step", "kind 必须是非空字符串")
    if kind != "通用":
        raise _ProtocolError(
            "protocol/unknown-kind",
            f"不支持的 kind：{kind}；当前只支持 通用",
        )
    if not isinstance(tool, str) or tool == "":
        raise _ProtocolError("protocol/invalid-step", "tool 必须是非空字符串")
    if tool not in _TOOL_EXECUTORS:
        raise _ProtocolError(
            "protocol/unknown-tool",
            f"未知工具：{tool}；当前支持：{sorted(_TOOL_EXECUTORS)}",
        )
    if not isinstance(value, dict):
        raise _ProtocolError("protocol/invalid-step", "value 必须是对象")

    return {"kind": kind, "tool": tool, "value": value}


def run_step(step: Any, *, observer=None) -> dict[str, Any]:
    """校验并执行一个工具步骤，原样返回所选工具的 execute 结果。

    Args:
        step: 单步协议对象，必须包含 kind、tool 和 value。
        observer: 可选观测器，会原样传给键盘或鼠标工具的 execute。

    Returns:
        所选工具 execute(value, observer=observer) 的返回值。

    Raises:
        _ProtocolError: 步骤协议非法、kind 不支持或 tool 未知。
    """
    normalized = _validate_step(step)
    executor = _TOOL_EXECUTORS[normalized["tool"]]
    value = copy.deepcopy(normalized["value"])
    return executor(value, observer=observer)


def _emit(value: Any, pretty: bool) -> None:
    if pretty:
        text = json.dumps(value, ensure_ascii=False, indent=2)
    else:
        text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    print(text)


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="执行一个工具步骤，并原样输出工具结果。"
    )
    parser.add_argument("--step", default="-", help="单步 JSON 文件；默认从标准输入读取")
    parser.add_argument("--pretty", action="store_true", help="格式化输出 JSON")
    args = parser.parse_args(argv)

    try:
        if args.step == "-":
            text = sys.stdin.buffer.read().decode("utf-8-sig")
        else:
            text = Path(args.step).read_text(encoding="utf-8-sig")
        step = json.loads(text)
        result = run_step(step)
        _emit(result, args.pretty)
    except Exception as error:
        print(
            f"工具调用失败：{type(error).__name__}: {error}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())