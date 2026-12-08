import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]   # main.py 在 ROOT/主程序/ 下
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from 模块.程序.层级_1.LLM调用.模块程序 import call_LLM, Prompt_stitching,get_token_usage
from 模块.程序.层级_1.变量计时器.模块程序 import start_timing, stop_timing
from 模块.程序.层级_1.区域框选.模块程序 import region_selection
from 模块.程序.层级_1.选区截图.模块程序 import region_screenshot
from 模块.程序.层级_1.图片处理.模块程序 import resize_image

from 模块.程序.层级_2.工具调用.模块程序 import run_step

from 模块.程序.层级_3.二次定位调度.模块程序 import refine_steps

PROMPT_DIR = Path(__file__).resolve().parent / "提示词"

region_selection()  # 选择区域
while True:
    print("请发布任务（输入'E'退出，输入'R'重新选择区域）：")
    task = input("任务>>>")
    if task.upper() == 'E':
        break
    if task.upper() == 'R':
        region_selection()
        continue
    LLM_timer = start_timing()  # 开始计时
    screenshot_path = region_screenshot()  # 截图
    prompt = Prompt_stitching([
        PROMPT_DIR / "01_角色与任务.md",
        PROMPT_DIR / "02_工具协议.md",
        PROMPT_DIR / "03_输出格式.md",
        PROMPT_DIR / "04_执行规则.md",
        "以下是当前选区截图，请结合截图和用户任务规划操作步骤。",
        resize_image(screenshot_path,120),  # 调用图片处理模块
        f"用户任务：{task}",
    ])  # 拼接提示词
    LLM_response = call_LLM(prompt, json_mode=True)  # 调用LLM
    steps = LLM_response['choices'][0]['message']['content']['steps']# 调用LLM
    refine_relation=LLM_response['choices'][0]['message']['content']['refine_relative']  # 获取二次定位目录
    refine_relation = refine_steps(steps, refine_relation)  # 调用二次定位
    steps = refine_relation['steps']  # 获取二次定位后的步骤
    token_usage = get_token_usage(LLM_response)  # 获取token使用情况
    LLM_timer = stop_timing(LLM_timer)  # 停止计时
    count_steps = 0
    for step in steps:
        execution_result = run_step(step)
        if execution_result['ok'] == False:
            print(f"第{count_steps + 1}步执行失败：{execution_result['error']}")
            break
        count_steps += 1
    print(f"本轮耗时：|LLM调用: {LLM_timer} ms|共执行 {count_steps} 步|二次定位{refine_relation['二次定位次数']}|")
    print(f"规划用量：|输入：{token_usage['输入token']}|输出：{token_usage['输出token']}|缓存命中：{token_usage['缓存命中率']}|")
    print(f"定位用量：|输入：{refine_relation['输入token']}|输出：{refine_relation['输出token']}|缓存命中：{refine_relation['缓存命中率']}|")
