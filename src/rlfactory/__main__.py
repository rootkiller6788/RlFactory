"""`python -m rlfactory` 入口。

与 `main.py` 走同一条 `rlfactory.cli.main` —— 两个入口只做路径接线，
不各自维护一份参数表，否则「零安装入口」和「包入口」迟早会漂。
"""

from __future__ import annotations

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
