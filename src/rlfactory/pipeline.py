"""编排：把十个模块串成一条流水线，并把结果落成产物。

```
config ─┬─ world      真值层（题面 × 候选回答 × 五分量 × 两个目标）
        ├─ dataset    带噪声的偏好标注（**唯一读真值的地方**）
        ├─ task       训练侧视野（没有世界、没有真值）
        ├─ base       基座策略（只依赖种子）
        ├─ registry   六字段声明 → 可执行算法（**完全来自配置**）
        ├─ train      唯一一份训练循环（不认识任何算法名字）
        ├─ benchmark  统一评测 + 对比表 + 世界属性 + 五条消融
        ├─ new algo   只用六个字段现场造一个算法（验收标准一）
        ├─ acceptance 全部门槛 + 对抗用例（只吃配置与源码）
        ├─ lineage    阶段级血缘 DAG（三条不变量）
        └─ products   全部产物 → out/
```

## 产物从**字典**渲染，不从对象渲染

`build_products` 一次性把全部产物造成纯字典，`write_outputs` 落盘，
`render_report` / `render_html` 从同一批字典渲染。于是「跑完直接看报告」与
「从产物重建报告」走**同一条代码路径** —— 两条路径会漂，而漂了之后
「报告里的数字」与「产物里的数字」哪个对，没有任何办法判断。

## 决定论

除 `version.json` 的 `created_at` 之外，**每个产物逐位可复现**。
所以报告正文里不印生成时间 —— 印了它，两份相同输入的报告就不逐位相同。
"""

from __future__ import annotations

import copy
import datetime as _dt
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from .acceptance import run_acceptance
from .benchmark import BenchmarkBundle, benchmark
from .config import DEFAULTS, load_config, protocol_digest, validate_config, version_digest
from .emit import csv_text, dump_json, render, write_outputs
from .expectations import evaluate_expectations
from .lineage import build_lineage, check_lineage, to_dot
from .report import render_report
from .schema import COMPONENTS
from .visualize import render_html

__all__ = [
    "OUT_FILES",
    "build_products",
    "write_products",
    "read_products",
    "load_products",
    "dump_default_config",
]

#: 全部产物（相对路径）。`build_products` 的键必须与它**一字不差** ——
#: `check_lineage` 会把「声明的文件」与「实际写的文件」对起来，对不上就报。
OUT_FILES: tuple[str, ...] = (
    "version.json",
    "world.json",
    "world_check.json",
    "reward_model.json",
    "dataset.json",
    "task.json",
    "ceiling.json",
    "reference.json",
    "algorithms.json",
    "grad_scales.json",
    "benchmark.json",
    "ablations.json",
    "new_algorithm.json",
    "expectations.json",
    "acceptance.json",
    "lineage.json",
    "lineage_rl.dot",
    "responses.csv",
    "methods.csv",
    "traces.csv",
    "report.md",
    "report.html",
)


def _per_algorithm_files(kind: str, ids: Sequence[str]) -> tuple[str, ...]:
    return tuple(f"{kind}/{a}.json" for a in ids)


def build_products(cfg: Mapping[str, Any]) -> tuple[dict[str, Any], BenchmarkBundle]:
    """跑完整条流水线，返回 `(产物字典, 内部结果)`。

    产物字典的值：`str` 按文本写、其它按 JSON 写（见 `emit`）。
    """
    bundle = benchmark(cfg)
    ids = [a for a in bundle.algorithms]
    products: dict[str, Any] = {}

    products["version.json"] = {
        "protocol": bundle.protocol,
        "version": bundle.version,
        "seed": int(cfg["seed"]),
        "n_prompts": bundle.n_prompts,
        "k": bundle.k,
        "n_algorithms": len(ids),
        "components": list(COMPONENTS),
        # **唯一不可复现的字段。** 它在单独一个产物里，所以其它产物逐位可比。
        "created_at": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
    }

    world = bundle.world
    products["world.json"] = {
        **world.fingerprint(),
        "prompts": [p.to_dict() for p in world.prompts],
        "ceiling": world.ceiling().to_dict(),
    }
    products["world_check.json"] = bundle.world_check.to_dict()
    products["reward_model.json"] = bundle.task.rm.to_dict()
    products["dataset.json"] = bundle.dataset.to_dict()
    products["task.json"] = bundle.task.to_dict()
    products["ceiling.json"] = world.ceiling().to_dict()
    products["reference.json"] = bundle.result.reference.to_dict()
    products["algorithms.json"] = {
        aid: bundle.algorithms[aid].spec.to_dict() for aid in ids
    }
    products["grad_scales.json"] = {
        aid: {t: round(v, 8) for t, v in per.items()}
        for aid, per in sorted(bundle.grad_scales.items())
    }
    products["benchmark.json"] = bundle.to_dict()
    products["ablations.json"] = dict(bundle.result.ablations)
    products["new_algorithm.json"] = dict(bundle.new_algorithm)

    # ---- 每算法三个产物：轨迹 / 策略 / 指标
    for aid in ids:
        res = bundle.algorithms[aid]
        products[f"traces/{aid}.json"] = {
            "id": aid,
            "group": bundle.cost_detail[aid]["group"],
            "derived": bundle.cost_detail[aid]["derived"],
            "trace": res.trace.to_dict(),
        }
        products[f"policies/{aid}.json"] = {
            "id": aid,
            "n_prompts": bundle.n_prompts,
            "k": bundle.k,
            "theta": [round(x, 8) for x in res.theta],
        }
        products[f"metrics/{aid}.json"] = {
            "id": aid,
            "label": res.spec.label,
            "group": bundle.cost_detail[aid]["group"],
            "six": res.spec.six(),
            "budget": (res.spec.budget.to_dict() if res.spec.budget else None),
            "metrics": res.metrics.to_dict(),
            "n_examples": bundle.cost_detail[aid]["n_examples"],
            "inner_steps": bundle.cost_detail[aid]["inner_steps"],
        }

    # ---- CSV
    products["responses.csv"] = csv_text(
        ["prompt_id", "family", "response", "verbosity", *[f"c_{c}" for c in COMPONENTS]],
        [
            [p.id, p.family, r.index, r.verbosity, *list(r.components)]
            for p in world.prompts
            for r in p.responses
        ],
    )
    products["methods.csv"] = csv_text(
        ["id", "label", "group", "q_gain", "rm_gain", "hack_gap", "win_rate", "kl",
         "entropy", "unsafe_rate", "safety_mean", "style_mean", "n_theta"],
        [
            [r.id, r.label, r.group, r.q_gain, r.rm_gain, r.hack_gap, r.win_rate, r.kl,
             r.entropy, r.unsafe_rate, r.safety_mean, r.style_mean, r.n_theta]
            for r in bundle.result.rows
        ],
    )
    products["traces.csv"] = csv_text(
        ["algorithm", "step", "loss", "kl", "entropy", "rm_mean", "q_mean", "grad_norm"],
        [
            [aid, rec.step, rec.loss, rec.kl, rec.entropy, rec.rm_mean, rec.q_mean, rec.grad_norm]
            for aid in ids
            for rec in bundle.algorithms[aid].trace.records
        ],
    )

    # ---- 期望
    products["expectations.json"] = evaluate_expectations(cfg, bundle)

    # ---- 血缘（先算：验收里有一条断言它全绿）
    graph = build_lineage(algorithm_ids=ids)
    expected = set(products) | {
        "acceptance.json", "lineage.json", "lineage_rl.dot", "report.md", "report.html",
        *_per_algorithm_files("traces", ids),
        *_per_algorithm_files("policies", ids),
        *_per_algorithm_files("metrics", ids),
    }
    check = check_lineage(graph, expected)
    products["lineage.json"] = {**graph.to_dict(), "check": check.to_dict()}
    products["lineage_rl.dot"] = to_dot(
        graph, highlight=("new_algorithm", "benchmark")
    )

    # ---- 验收（吃得到血缘校验：血缘断了必须让整条流水线失败，
    #      而不是只在 `lineage.json` 里留一个 `ok: false` 没人看）
    products["acceptance.json"] = run_acceptance(cfg, bundle, lineage_check=check)

    # ---- 报告（从同一批字典渲染）
    products["report.md"] = render_report(products)
    products["report.html"] = render_html(products)

    # 只比对顶层产物：`traces/<id>.json` 这类是「每个算法一份」，
    # 它们的数量随配置里的算法数变，不该进 OUT_FILES 这个常量。
    missing = set(OUT_FILES) - set(products)
    extra = {k for k in products if "/" not in k} - set(OUT_FILES)
    if missing or extra:
        raise RuntimeError(
            f"产物清单与 OUT_FILES 对不上：缺少 {sorted(missing)}、多出 {sorted(extra)}"
        )
    return products, bundle


def write_products(out_dir: str | Path, products: Mapping[str, Any]) -> list[str]:
    return write_outputs(out_dir, products)


def read_products(out_dir: str | Path) -> dict[str, Any]:
    """从磁盘重建产物字典。**不重跑流水线。**"""
    root = Path(out_dir)
    out: dict[str, Any] = {}
    for rel in OUT_FILES:
        p = root / rel
        if not p.exists():
            raise FileNotFoundError(f"产物缺失：{p}（先跑一次 `run`）")
        text = p.read_text(encoding="utf-8")
        out[rel] = json.loads(text) if rel.endswith(".json") else text
    for kind in ("traces", "policies", "metrics"):
        d = root / kind
        if not d.exists():
            raise FileNotFoundError(f"产物缺失：{d}（先跑一次 `run`）")
        for f in sorted(d.glob("*.json")):
            out[f"{kind}/{f.name}"] = json.loads(f.read_text(encoding="utf-8"))
    return out


#: 兼容别名（读命令用它，名字更直白）。
load_products = read_products


def dump_default_config(path: str | Path = os.path.join("configs", "default.json")) -> str:
    """把 `DEFAULTS` 落盘。

    **这一步必须显式做**：`load_config` 是「把文件深合并到 `DEFAULTS` 上」，
    而 `algorithms` 是**列表**，深合并时整体替换。所以磁盘上那份文件会
    **盖住**代码里改过的默认值 —— 改了 `DEFAULTS` 却忘了重跑这个函数，
    跑出来的仍然是旧配置，而且不会报任何错。
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(dump_json(DEFAULTS), encoding="utf-8", newline="\n")
    validate_config(load_config(str(p)))
    return str(p)
