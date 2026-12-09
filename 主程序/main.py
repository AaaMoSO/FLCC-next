import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]   # main.py 在 ROOT/主程序/ 下
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from 模块.程序.层级_1.区域框选.模块程序 import region_selection
from 模块.程序.层级_1.语音录制.模块程序 import record_audio
from 模块.程序.层级_1.ASR调用.模块程序 import (
    initialize_local_asr,
    transcribe_audio_local,
    transcribe_audio_remote,
)
#——————————————————————————————————————————————————————————————————————#
#——————————————————————————————————————————————————————————————————————#
#——————————————————————————————————————————————————————————————————————#
from 模块.程序.层级_4.任务执行.模块程序 import run_task

PROMPT_DIR = Path(__file__).resolve().parent / "提示词"
ASR_CONFIG_DIR = ROOT / "模块" / "程序" / "层级_1" / "ASR调用"
ASR_PRIORITY_CONFIG = ASR_CONFIG_DIR / "优先配置.json"
ASR_BASE_CONFIG = ASR_CONFIG_DIR / "基础配置.json"


def get_asr_backend() -> str:
    config_path = ASR_PRIORITY_CONFIG if ASR_PRIORITY_CONFIG.exists() else ASR_BASE_CONFIG
    try:
        config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    except Exception:
        return "remote"
    backend = str(config.get("backend", "remote")).strip().lower()
    return backend if backend in {"remote", "local"} else "remote"



region_selection()  # 选择区域
mode=input("请选择模式（输入数字）：\n1. 语音输入\n2. 打字输入\n>>>")
if mode == "1":
    asr_backend = get_asr_backend()
    if asr_backend == "local":
        init_result = initialize_local_asr()
        if init_result.get("ok"):
            init_data = init_result.get("data", {})
            print(
                f"本地 ASR 已加载：{init_data.get('device')} | "
                f"模型加载 {init_data.get('model_load_ms')} ms | "
                f"预热 {init_data.get('warmup_ms')} ms"
            )
            transcribe_function = transcribe_audio_local
        else:
            init_error = init_result.get("error") or {}
            print(
                f"本地 ASR 初始化失败：{init_error.get('code', 'unknown')} "
                f"{init_error.get('message', '')}，回退到云端 ASR"
            )
            transcribe_function = transcribe_audio_remote
    else:
        transcribe_function = transcribe_audio_remote

    while True:
        print("请发布任务（输入'离开'退出，输入'选区'重新选择区域）：")
        audio_path = record_audio()
        asr_result = transcribe_function(audio_path)
        if not asr_result.get("ok"):
            error = asr_result.get("error") or {}
            print(f"语音识别失败：{error.get('code', 'unknown')} {error.get('message', '')}")
            continue

        task_text = str(asr_result.get("data", {}).get("text", "")).strip()
        print(f"任务>>>{task_text}")
        command = task_text.strip("。.!！?？,，")
        if command == "离开":
            break
        if command == "选区":
            region_selection()
            continue
        if not task_text:
            print("没有识别到文字，请重新输入。")
            continue

        try:
            task_result = run_task(task_text)
        except Exception as exc:
            print(f"任务执行失败：{type(exc).__name__}: {exc}")
            continue

        print(f"本轮耗时：|LLM调用: {task_result['耗时毫秒']['规划LLM']} ms|共执行 {task_result['执行步数']} 步|")
        print(f"规划用量：|输入：{task_result['用量']['规划']['输入token']}|输出：{task_result['用量']['规划']['输出token']}|缓存命中：{task_result['用量']['规划']['缓存命中率']}|")
        print(f"定位用量：|输入：{task_result['用量']['二次定位']['输入token']}|输出：{task_result['用量']['二次定位']['输出token']}|缓存命中：{task_result['用量']['二次定位']['缓存命中率']}|")
if mode == "2":
    while True:
        print("请发布任务（输入'E'退出，输入'R'重新选择区域）：")
        task = input("任务>>>")
        if task.upper() == 'E':
            break
        if task.upper() == 'R':
            region_selection()
            continue
        try:
            task_result = run_task(task)
        except Exception as exc:
            print(f"任务执行失败：{type(exc).__name__}: {exc}")
            continue

        print(f"本轮耗时：|LLM调用: {task_result['耗时毫秒']['规划LLM']} ms|共执行 {task_result['执行步数']} 步|")
        print(f"规划用量：|输入：{task_result['用量']['规划']['输入token']}|输出：{task_result['用量']['规划']['输出token']}|缓存命中：{task_result['用量']['规划']['缓存命中率']}|")
        print(f"定位用量：|输入：{task_result['用量']['二次定位']['输入token']}|输出：{task_result['用量']['二次定位']['输出token']}|缓存命中：{task_result['用量']['二次定位']['缓存命中率']}|")
