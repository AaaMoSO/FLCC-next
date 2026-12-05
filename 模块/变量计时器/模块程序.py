"""变量计时器模块。

模块对外只暴露 ``start_timing`` 和 ``stop_timing`` 两个可调用函数。
计时使用单调高精度时钟 ``time.perf_counter_ns``，不保存任何内部计时状态，
也不创建任何后台计时任务。
"""

from __future__ import annotations

import json
import time
from pathlib import Path

__all__ = ["start_timing", "stop_timing"]

_BASE_CONFIG_PATH = Path(__file__).with_name("基础配置.json")
_PRIORITY_CONFIG_PATH = Path(__file__).with_name("优先配置.json")

# 各时间单位对应的纳秒数。
_UNIT_FACTORS = {
    "ns": 1,
    "纳秒": 1,
    "us": 1_000,
    "µs": 1_000,
    "μs": 1_000,
    "微秒": 1_000,
    "ms": 1_000_000,
    "毫秒": 1_000_000,
    "s": 1_000_000_000,
    "sec": 1_000_000_000,
    "second": 1_000_000_000,
    "seconds": 1_000_000_000,
    "秒": 1_000_000_000,
    "min": 60_000_000_000,
    "minute": 60_000_000_000,
    "minutes": 60_000_000_000,
    "分钟": 60_000_000_000,
    "h": 3_600_000_000_000,
    "hr": 3_600_000_000_000,
    "hour": 3_600_000_000_000,
    "hours": 3_600_000_000_000,
    "小时": 3_600_000_000_000,
    "d": 86_400_000_000_000,
    "day": 86_400_000_000_000,
    "days": 86_400_000_000_000,
    "天": 86_400_000_000_000,
}


def start_timing() -> int:
    """返回当前高精度单调时间戳，不保存任何计时状态。

    Returns:
        当前 ``time.perf_counter_ns()`` 的纳秒时间戳。
    """
    return time.perf_counter_ns()


def stop_timing(
    start_timestamp: int,
    unit: str | None = None,
    decimal_places: int | None = None,
) -> int | float:
    """计算指定开始时间戳到当前时刻的耗时。

    Args:
        start_timestamp: 必填，调用 ``start_timing()`` 获得的时间戳。
        unit: 可选，输出时间单位；省略时优先读取 ``优先配置.json``，
            不存在时读取 ``基础配置.json``。
        decimal_places: 可选，小数位数；省略时优先读取 ``优先配置.json``，
            不存在时读取 ``基础配置.json``。

    Returns:
        指定时间单位下的纯数字。小数位数为 0 时返回 ``int``，否则返回
        ``float``，不包含任何单位文本。

    Raises:
        ValueError: 时间戳、时间单位或小数位数不合法。
        RuntimeError: 配置文件无法读取或内容不合法。
    """
    end_timestamp = time.perf_counter_ns()

    if (
        not isinstance(start_timestamp, int)
        or isinstance(start_timestamp, bool)
        or start_timestamp < 0
    ):
        raise ValueError("start_timestamp 必须是 start_timing() 返回的纳秒时间戳")

    config: dict[str, object] = {}
    if unit is None or decimal_places is None:
        config_path = (
            _PRIORITY_CONFIG_PATH
            if _PRIORITY_CONFIG_PATH.exists()
            else _BASE_CONFIG_PATH
        )
        try:
            with config_path.open("r", encoding="utf-8-sig") as config_file:
                loaded_config = json.load(config_file)
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"无法读取计时器配置文件：{config_path}") from exc
        if not isinstance(loaded_config, dict):
            raise RuntimeError("计时器配置文件根节点必须是 JSON 对象")
        config = loaded_config

    effective_unit = config.get("unit") if unit is None else unit
    effective_decimal_places = (
        config.get("decimal_places") if decimal_places is None else decimal_places
    )

    if not isinstance(effective_unit, str) or not effective_unit.strip():
        raise ValueError("unit 必须是非空字符串")
    if (
        not isinstance(effective_decimal_places, int)
        or isinstance(effective_decimal_places, bool)
        or effective_decimal_places < 0
    ):
        raise ValueError("decimal_places 必须是大于等于 0 的整数")

    normalized_unit = effective_unit.strip().lower()
    factor = _UNIT_FACTORS.get(normalized_unit)
    if factor is None:
        supported = "、".join(
            ("ns", "us", "ms", "s", "min", "h", "d")
        )
        raise ValueError(
            f"不支持的输出时间单位：{effective_unit!r}；可用单位：{supported}"
        )

    elapsed_ns = end_timestamp - start_timestamp
    if elapsed_ns < 0:
        raise ValueError("start_timestamp 不能晚于当前时间戳")

    elapsed_value = elapsed_ns / factor

    if effective_decimal_places == 0:
        return int(round(elapsed_value))
    return round(elapsed_value, effective_decimal_places)