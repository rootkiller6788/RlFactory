"""血缘：把「哪个产物是哪个的函数」画成一张 DAG，并**钉住三条不变量**。

## 三条不变量

1. **不多**：每个节点的 `inputs` 都必须是已声明的节点。悬空输入会让
   「这个数是怎么来的」这句话在某处断掉，而断掉的地方通常在报告里看不到。
2. **不少**：每个产物文件都必须挂在某个节点上，每个节点声明的文件都必须真的写了。
   一条产物没有节点 = 它没人认领；一个节点没有文件 = 它在图里但不存在。
3. **无环且可达**：从**源头节点**（`config` 与损失项库）出发能走到每一个节点。
   环会让「谁先算」失去意义，孤岛会让「这个数依赖配置吗」变成一个没法回答的问题。

这三条不是文档里的承诺，是 `check_lineage()` 的返回值 —— `acceptance.py` 会断言它全绿。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

__all__ = [
    "Node",
    "LineageGraph",
    "LineageCheck",
    "build_lineage",
    "check_lineage",
    "to_dot",
]


@dataclass(frozen=True)
class Node:
    id: str
    label: str
    #: `source`（配置 / 代码）｜ `derived`（算出来的中间量）｜ `artifact`（落盘的文件）
    kind: str
    inputs: tuple[str, ...]
    files: tuple[str, ...] = ()
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "kind": self.kind,
            "inputs": list(self.inputs),
            "files": list(self.files),
            "note": self.note,
        }


@dataclass(frozen=True)
class LineageGraph:
    nodes: tuple[Node, ...]

    def by_id(self) -> dict[str, Node]:
        return {n.id: n for n in self.nodes}

    def to_dict(self) -> dict[str, Any]:
        return {"nodes": [n.to_dict() for n in self.nodes]}


@dataclass(frozen=True)
class LineageCheck:
    ok: bool
    dangling_inputs: tuple[str, ...]
    unclaimed_files: tuple[str, ...]
    missing_files: tuple[str, ...]
    cycles: tuple[str, ...]
    unreachable: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "dangling_inputs": list(self.dangling_inputs),
            "unclaimed_files": list(self.unclaimed_files),
            "missing_files": list(self.missing_files),
            "cycles": list(self.cycles),
            "unreachable": list(self.unreachable),
        }


def build_lineage(
    *,
    algorithm_ids: Sequence[str],
    extra_nodes: Iterable[Node] = (),
) -> LineageGraph:
    """按「配置 → 世界 → 数据 → 每个算法 → 对比表 → 消融 → 报告」造图。

    每个算法都有自己的一条支线（声明 → 编译 → 轨迹 → 策略 → 指标），
    这些支线**只共享上游**、互不依赖 —— 这正是「加一个算法不动其它算法」的图论形式：
    新增一个 `algo_*` 支线不需要改动任何已有节点的输入集合。
    """
    nodes: list[Node] = [
        Node("config", "配置（口径 / 门槛 / 六字段声明）", "source", ()),
        Node("objective_library", "损失项库（9 个原语）", "source", (),
             (), "加一个**原语**要改代码；加一个**算法**不用"),
    ]

    nodes += [
        Node("world", "真值世界（题面 × 回答 × 五分量）", "derived", ("config",),
             ("world.json",), "只依赖 seed 与 shape；加算法不会改动它"),
        Node("world_check", "世界体检（一致率 / 可薅羊毛 / 相关性）", "derived", ("world",),
             ("world_check.json",), "配置被改坏时早点叫，不是验收"),
        Node("reward_model", "奖励模型的窄接口（权重 + 长度偏差）", "derived", ("world",),
             ("reward_model.json",), "不持有世界对象，于是训练侧回不到真值"),
        Node("dataset", "偏好标注（含标签噪声）", "derived", ("world", "config"),
             ("dataset.json",), "**唯一读真值的地方**：它扮演人类标注员"),
        Node("task", "训练侧视野（无世界、无真值）", "derived", ("world", "dataset"),
             ("task.json",)),
        Node("base_policy", "基座策略 θ=tilt·N(0,1)", "derived", ("config",), ()),
        Node("ceiling", "世界的绝对上界（世界属性，不是算法属性）", "derived", ("world",),
             ("ceiling.json",), "换个算法这三个数不动"),
        Node("version", "版本摘要（协议 + 种子 + 规模）", "derived", ("config",),
             ("version.json",), "唯一不可复现的字段 created_at 只在这里"),
        Node("responses", "候选回答长表（给人看的，不参与计算）", "derived", ("world",),
             ("responses.csv",)),
        Node("algorithms", "八个算法的六字段声明（照抄配置）", "derived", ("config",),
             ("algorithms.json",)),
        Node("grad_scales", "各算法初始梯度量纲（权重是否拉齐的证据）", "derived",
             ("base_policy", "task", "objective_library"), ("grad_scales.json",)),
        Node("reference_metrics", "参考策略指标（增益的同一把尺子）", "derived",
             ("base_policy", "world", "ceiling"), ("reference.json",)),
    ]

    for aid in algorithm_ids:
        nodes += [
            Node(f"decl_{aid}", f"{aid} 的六字段声明", "derived", ("config",), (),
                 "六字段是唯一的行为声明"),
            Node(f"compiled_{aid}", f"{aid} 编译成可执行算法", "derived",
                 (f"decl_{aid}", "objective_library"), (),
                 "只按字段分派，不看算法名"),
            Node(f"trace_{aid}", f"{aid} 的训练轨迹", "derived",
                 (f"compiled_{aid}", "task"), (f"traces/{aid}.json",)),
            Node(f"policy_{aid}", f"{aid} 训练后的策略 θ", "derived",
                 (f"trace_{aid}",), (f"policies/{aid}.json",)),
            Node(f"metrics_{aid}", f"{aid} 的评测指标", "derived",
                 (f"policy_{aid}", "world", "reference_metrics"),
                 (f"metrics/{aid}.json",),
                 "每个算法都过同一把尺子"),
        ]

    nodes += [
        Node("benchmark", "多算法对比表", "derived",
             tuple([f"metrics_{a}" for a in algorithm_ids] + ["ceiling", "reference_metrics"]),
             ("benchmark.json", "methods.csv"), "**验收标准二**的落点"),
        Node("trace_table", "全部轨迹的长表", "derived",
             tuple(f"trace_{a}" for a in algorithm_ids), ("traces.csv",)),
        Node("ablations", "五条消融（KL / 裁剪 / 熵 / 噪声 / 在线噪声对照）", "derived",
             ("benchmark", "config"), ("ablations.json",),
             "每条只拧一个旋钮"),
        Node("new_algorithm", "新算法（只声明六字段，不写流水线代码）", "derived",
             ("objective_library", "task", "config"), ("new_algorithm.json",),
             "**验收标准一**的可执行形式"),
        Node("expectations", "全部期望 vs 实测", "derived",
             ("benchmark", "ablations", "world_check"), ("expectations.json",),
             "被推翻的那几条是报告里最值钱的部分"),
        Node("acceptance", "全部门槛 + 对抗用例", "derived",
             ("benchmark", "ablations", "new_algorithm", "expectations"),
             ("acceptance.json",), "对抗用例不吃产物，只吃配置与源码"),
        Node("lineage", "本文件（血缘 DAG）", "derived", ("config",),
             ("lineage.json", "lineage_rl.dot")),
        Node("report", "markdown 报告", "derived",
             ("benchmark", "ablations", "expectations", "acceptance", "lineage"),
             ("report.md",)),
        Node("html", "自包含 HTML 报告", "derived", ("report", "benchmark"),
             ("report.html",), "零外部资源"),
    ]
    nodes.extend(extra_nodes)
    return LineageGraph(tuple(nodes))


def check_lineage(graph: LineageGraph, present_files: Iterable[str]) -> LineageCheck:
    """跑三条不变量。`present_files` 是**实际写盘的文件名**（相对产物目录）。"""
    ids = {n.id for n in graph.nodes}
    present = {str(f).replace("\\", "/") for f in present_files}

    dangling = sorted(
        f"{n.id} → {i}" for n in graph.nodes for i in n.inputs if i not in ids
    )
    claimed: set[str] = set()
    for n in graph.nodes:
        claimed.update(str(f).replace("\\", "/") for f in n.files)
    unclaimed = sorted(present - claimed)
    missing = sorted(claimed - present)

    # 环：DFS 三色
    adj: dict[str, list[str]] = {n.id: [i for i in n.inputs if i in ids] for n in graph.nodes}
    WHITE, GREY, BLACK = 0, 1, 2
    color = {n.id: WHITE for n in graph.nodes}
    cycles: list[str] = []

    def dfs(u: str, stack: list[str]) -> None:
        color[u] = GREY
        stack.append(u)
        for v in adj[u]:
            if color[v] == GREY:
                cycles.append(" → ".join(stack[stack.index(v):] + [v]))
            elif color[v] == WHITE:
                dfs(v, stack)
        stack.pop()
        color[u] = BLACK

    for n in graph.nodes:
        if color[n.id] == WHITE:
            dfs(n.id, [])

    # 可达性：从**全部源头节点**出发，沿「谁依赖我」反向走。
    #
    # 起点是「没有输入的节点」而不是只有 `config` —— 图里有**两个**源头：
    # `config`（配置）与 `objective_library`（代码里的损失项库）。只从 `config`
    # 出发的话，损失项库会永远被判成孤岛，而它其实是最该被指着的那块地基。
    # 这条判据要回答的是「这个数是怎么来的、有没有断」，不是「配置能不能推出它」。
    sources = [n.id for n in graph.nodes if not [i for i in n.inputs if i in ids]]
    reachable: set[str] = set()
    frontier = list(sources)
    reverse: dict[str, list[str]] = {n.id: [] for n in graph.nodes}
    for n in graph.nodes:
        for i in n.inputs:
            if i in ids:
                reverse[i].append(n.id)
    while frontier:
        cur = frontier.pop()
        if cur in reachable:
            continue
        reachable.add(cur)
        frontier.extend(reverse[cur])
    unreachable = sorted(ids - reachable)

    ok = not (dangling or unclaimed or missing or cycles or unreachable)
    return LineageCheck(
        ok=ok,
        dangling_inputs=tuple(dangling),
        unclaimed_files=tuple(unclaimed),
        missing_files=tuple(missing),
        cycles=tuple(cycles),
        unreachable=tuple(unreachable),
    )


def to_dot(graph: LineageGraph, *, highlight: Sequence[str] = ()) -> str:
    """DOT。**`highlight` 里的节点用粗框** —— 用来把「验收标准一/二」在图上点出来。"""
    hl = set(highlight)
    lines = [
        "digraph rlfactory {",
        '  rankdir=LR;',
        '  graph [fontname="Helvetica", bgcolor="white"];',
        '  node [shape=box, style="rounded,filled", fillcolor="#eef2ff",',
        '        color="#4f46e5", fontname="Helvetica", fontsize=10];',
        '  edge [color="#94a3b8", arrowsize=0.7];',
    ]
    for n in graph.nodes:
        fill = {
            "source": "#fef3c7",
            "derived": "#eef2ff",
            "artifact": "#dcfce7",
        }.get(n.kind, "#eef2ff")
        pen = "2.4" if n.id in hl else "1.0"
        lines.append(
            f'  "{n.id}" [label="{n.id}\\n{n.label}", fillcolor="{fill}", penwidth={pen}];'
        )
    for n in graph.nodes:
        for i in n.inputs:
            lines.append(f'  "{i}" -> "{n.id}";')
    lines.append("}")
    return "\n".join(lines) + "\n"
