import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]   # main.py 在 ROOT/主程序/ 下
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from 模块.程序.层级_4.任务执行.模块程序 import run_task


def main() -> int:
    if len(sys.argv) != 2:
        print("用法：python main.py <任务内容>", file=sys.stderr)
        return 2

    try:
        result = run_task(sys.argv[1])
    except Exception as exc:
        print(f"任务执行失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
