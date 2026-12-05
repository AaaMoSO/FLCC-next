import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]   # main.py 在 ROOT/主程序/ 下
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from 模块.程序.层级_1.LLM调用.模块程序 import call_LLM
print(call_LLM("你好"))  # 调用模块程序中的 call_LLM 函数