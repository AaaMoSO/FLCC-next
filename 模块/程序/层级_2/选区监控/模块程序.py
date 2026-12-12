"""选区监控模块。

公开函数 ``monitor_region`` 按固定帧间隔持续监控指定 region 的图像变化，
并可选择通过系统音频回环检测音量变化。连续若干帧都没有变化时解除阻塞，
清空仅保留在内存中的上一帧数据并返回 True。

本模块只负责监控和报告暂停状态，不执行后续桌面操作。
"""

from __future__ import annotations

import json
import math
import time
import warnings
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from 模块.程序.层级_1.选区截图.模块程序 import grab_region_image
from 模块.程序.层级_1.变量计时器.模块程序 import start_timing, stop_timing

__all__ = ["monitor_region"]

_MODULE_DIR = Path(__file__).resolve().parent
_BASE_CONFIG_PATH = _MODULE_DIR / "基础配置.json"
_PRIORITY_CONFIG_PATH = _MODULE_DIR / "优先配置.json"
_SILENCE_DBFS = -120.0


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
        raise RuntimeError(f"无法读取选区监控配置：{config_path}") from exc

    if not isinstance(config, dict):
        raise ValueError("选区监控配置根节点必须是 JSON 对象")

    region_file = config.get("region_file")
    if not isinstance(region_file, str) or not region_file.strip():
        raise ValueError("region_file 必须是非空字符串")

    frame_interval_seconds = config.get("frame_interval_seconds")
    if (
        isinstance(frame_interval_seconds, bool)
        or not isinstance(frame_interval_seconds, (int, float))
        or not math.isfinite(float(frame_interval_seconds))
        or float(frame_interval_seconds) <= 0
    ):
        raise ValueError("frame_interval_seconds 必须是大于 0 的有限数字")

    idle_frame_count = config.get("idle_frame_count")
    if (
        isinstance(idle_frame_count, bool)
        or not isinstance(idle_frame_count, int)
        or idle_frame_count < 2
    ):
        raise ValueError("idle_frame_count 必须是大于等于 2 的整数")

    image_mean_change_threshold = config.get("image_mean_change_threshold")
    if (
        isinstance(image_mean_change_threshold, bool)
        or not isinstance(image_mean_change_threshold, (int, float))
        or not math.isfinite(float(image_mean_change_threshold))
        or float(image_mean_change_threshold) < 0
    ):
        raise ValueError("image_mean_change_threshold 必须是大于等于 0 的有限数字")

    audio_level_change_db_threshold = config.get("audio_level_change_db_threshold")
    if (
        isinstance(audio_level_change_db_threshold, bool)
        or not isinstance(audio_level_change_db_threshold, (int, float))
        or not math.isfinite(float(audio_level_change_db_threshold))
        or float(audio_level_change_db_threshold) < 0
    ):
        raise ValueError("audio_level_change_db_threshold 必须是大于等于 0 的有限数字")

    audio_sample_rate = config.get("audio_sample_rate")
    if (
        isinstance(audio_sample_rate, bool)
        or not isinstance(audio_sample_rate, int)
        or audio_sample_rate <= 0
    ):
        raise ValueError("audio_sample_rate 必须是大于 0 的整数")

    audio_channels = config.get("audio_channels")
    if (
        isinstance(audio_channels, bool)
        or not isinstance(audio_channels, int)
        or audio_channels <= 0
    ):
        raise ValueError("audio_channels 必须是大于 0 的整数")

    return {
        "region_file": region_file.strip(),
        "frame_interval_seconds": float(frame_interval_seconds),
        "idle_frame_count": idle_frame_count,
        "image_mean_change_threshold": float(image_mean_change_threshold),
        "audio_level_change_db_threshold": float(audio_level_change_db_threshold),
        "audio_sample_rate": audio_sample_rate,
        "audio_channels": audio_channels,
    }


def _image_fingerprint(image: Any) -> np.ndarray:
    """把 PIL 图片转换为灰度数组，仅作为内存中的前后帧比较依据。"""
    return np.asarray(image.convert("L"), dtype=np.int16)


def _image_changed(
    previous: np.ndarray,
    current: np.ndarray,
    threshold: float,
) -> bool:
    if previous.shape != current.shape:
        return True
    mean_difference = float(np.mean(np.abs(current - previous)))
    return mean_difference > threshold


def _dbfs(rms: float) -> float:
    return max(_SILENCE_DBFS, 20.0 * math.log10(max(rms, 1e-12)))


def _read_audio_level_db(
    recorder: Any,
    sample_rate: int,
    frame_interval_seconds: float,
) -> float:
    numframes = max(1, int(round(sample_rate * frame_interval_seconds)))
    data = recorder.record(numframes=numframes)
    samples = np.asarray(data, dtype=np.float32)
    if samples.size == 0:
        return _SILENCE_DBFS
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    return _dbfs(rms)


def _audio_changed(
    previous_db: float | None,
    current_db: float,
    threshold_db: float,
) -> bool:
    if previous_db is None:
        return True
    return abs(current_db - previous_db) > threshold_db


@contextmanager
def _open_loopback_recorder(
    sample_rate: int,
    channels: int,
) -> Iterator[Any]:
    """打开当前默认扬声器对应的 WASAPI 回环录音器。"""
    try:
        import soundcard as sc
    except ImportError as exc:
        raise RuntimeError(
            "开启音量检测需要安装 soundcard 依赖"
        ) from exc
    soundcard_warning = getattr(sc, "SoundcardRuntimeWarning", Warning)

    speaker = sc.default_speaker()
    if speaker is None:
        raise RuntimeError("没有检测到默认扬声器，无法检测系统音频")
    try:
        microphone = sc.get_microphone(
            id=str(speaker.id),
            include_loopback=True,
        )
    except Exception as exc:
        raise RuntimeError(
            f"无法打开默认扬声器的回环录音设备：{type(exc).__name__}: {exc}"
        ) from exc

    recorder_context = microphone.recorder(
        samplerate=sample_rate,
        channels=channels,
    )
    try:
        recorder = recorder_context.__enter__()
    except Exception as exc:
        raise RuntimeError(
            f"系统音频回环录音失败：{type(exc).__name__}: {exc}"
        ) from exc
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="data discontinuity in recording",
                category=soundcard_warning,
            )
            yield recorder
    finally:
        recorder_context.__exit__(None, None, None)


def _sleep_to_next_frame(frame_start_timestamp: int, interval_seconds: float) -> None:
    elapsed_ms = float(stop_timing(frame_start_timestamp, "ms", 3))
    remaining_seconds = interval_seconds - elapsed_ms / 1000.0
    if remaining_seconds > 0:
        time.sleep(remaining_seconds)


def monitor_region(
    region_file: str | Path | None = None,
    enable_volume_detection: bool = False,
    idle_frame_count: int | None = None,
) -> bool:
    """阻塞监控 region 选区，直到连续无图像和音量变化。

    Args:
        region_file: region JSON 文件路径；为 None 时使用配置中的
            ``region_file``。
        enable_volume_detection: 是否监测默认扬声器的系统音频回环。
            False 时只比较图像，不会导入或打开 soundcard。
        idle_frame_count: 连续多少帧无变化时返回 True。为 None 时使用
            配置中的值；显式传入时必须大于等于 2。

    Returns:
        连续无变化帧数达到指定值后返回 True。

    Raises:
        ValueError: 参数或配置非法。
        FileNotFoundError: region 文件不存在。
        RuntimeError: 截图、音频设备或音频录制失败。
    """
    if region_file is not None and not isinstance(region_file, (str, Path)):
        raise ValueError("region_file 必须是字符串、Path 或 None")
    if not isinstance(enable_volume_detection, bool):
        raise ValueError("enable_volume_detection 必须是布尔值")
    if idle_frame_count is not None:
        if (
            isinstance(idle_frame_count, bool)
            or not isinstance(idle_frame_count, int)
            or idle_frame_count < 2
        ):
            raise ValueError("idle_frame_count 必须是大于等于 2 的整数或 None")

    config = _load_config()
    effective_region_file = (
        region_file if region_file is not None else config["region_file"]
    )
    effective_idle_frame_count = (
        config["idle_frame_count"]
        if idle_frame_count is None
        else idle_frame_count
    )
    region_path = Path(effective_region_file).expanduser()
    if not region_path.is_absolute():
        region_path = (Path.cwd() / region_path).resolve()
    if not region_path.is_file():
        raise FileNotFoundError(f"region 文件不存在：{region_path}")

    frame_interval_seconds = config["frame_interval_seconds"]
    image_threshold = config["image_mean_change_threshold"]
    audio_threshold = config["audio_level_change_db_threshold"]

    previous_image: np.ndarray | None = None
    previous_audio_db: float | None = None
    idle_streak = 0

    recorder_context = (
        _open_loopback_recorder(
            config["audio_sample_rate"],
            config["audio_channels"],
        )
        if enable_volume_detection
        else _null_recorder()
    )

    with recorder_context as recorder:
        while True:
            frame_start = start_timing()
            current_image = _image_fingerprint(grab_region_image(region_path))

            image_is_changed = (
                True
                if previous_image is None
                else _image_changed(previous_image, current_image, image_threshold)
            )

            audio_is_changed = False
            current_audio_db: float | None = None
            if enable_volume_detection:
                current_audio_db = _read_audio_level_db(
                    recorder,
                    config["audio_sample_rate"],
                    frame_interval_seconds,
                )
                audio_is_changed = _audio_changed(
                    previous_audio_db,
                    current_audio_db,
                    audio_threshold,
                )

            frame_is_changed = image_is_changed or audio_is_changed
            if frame_is_changed:
                idle_streak = 0
            else:
                idle_streak += 1

            if idle_streak >= effective_idle_frame_count:
                previous_image = None
                previous_audio_db = None
                return True

            previous_image = current_image
            previous_audio_db = current_audio_db

            if not enable_volume_detection:
                _sleep_to_next_frame(frame_start, frame_interval_seconds)


@contextmanager
def _null_recorder() -> Iterator[None]:
    yield None
