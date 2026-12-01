"""项目入口：python main.py 即可启动。

等价于 `python -m cinema_agent.cli`。
"""
import sys

from cinema_agent.cli import main

if __name__ == "__main__":
    sys.exit(main())
