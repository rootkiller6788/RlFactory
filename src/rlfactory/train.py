"""**唯一一份**训练循环。它不认识任何一个算法名字。

## 这个文件为什么这么短

因为「算法」这件事已经被 `algorithms.py` 编译成了一个 `CompiledAlgorithm`，
而「数据从哪来」被压成了 `Task`。剩下的事情对全部算法都一样：

```
取批 → 冻结 π_old（若声明了 ratio）→ 重复 epochs 次（前向 → 裁剪 → 一步下降）
```

`dpo` / `ppo` / `grpo` 在这里**长得完全一样**。这不是抽象过度 ——
这正是验收标准一要证明的东西：**新增一个算法不新增流水线代码**。
有一条对抗用例读这个文件的源码，断言里面不出现任何算法 id 字面量。

## 真值从哪来（答案：从外面注入）

训练循环要记一条「这一步的期望真质量」给报告用。但它**不能自己去取** ——
一旦它 import 了世界，「训练侧看不见真值」就成了一句空话。

所以真值是一个**注入的探针**：`truth_probe(policy) -> float`。
`train.py` 不知道那个可调用对象读了什么，它只是把它返回的数记进轨迹里。
`benchmark.py` 注入一个真读世界的探针，对抗用例则断言这个文件里
不出现 `quality(` 与 `true_weights`。

这个设计的副产品是：**真值侧的诊断量在训练循环眼里，与任何一行日志没有区别。**
它没有特权，也就没有机会影响训练。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from .algorithms import CompiledAlgorithm, compile_algorithm
from .data import Task
from .policy import Policy
from .rng import Rng, derive_seed
from .schema import AlgorithmSpec, StepRecord, TrainTrace
from .stats import mean

__all__ = ["TrainOutcome", "initial_policy", "train_algorithm", "clip_grad"]


@dataclass(frozen=True)
class TrainOutcome:
    """训练产物。**评测不在这里做** —— 评测要读真值，那是 `benchmark.py` 的活。"""

    spec: AlgorithmSpec
    policy: Policy
    trace: TrainTrace
    n_examples: int
    group: str
    derived: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.spec.id,
            "group": self.group,
            "six": self.spec.six(),
            "n_examples": self.n_examples,
            "trace": self.trace.to_dict(),
        }


def initial_policy(cfg: Mapping[str, Any], n_prompts: int, k: int) -> Policy:
    """基座策略：`θ_base = tilt · N(0, 1)`。

    **只依赖种子，不依赖算法 id。** 全部算法从同一个基座出发 ——
    否则「谁的增益大」里会混进「谁的初始点好」，而后者与算法无关。
    它被刻意做成无信息先验：一个已经很好的基座会让全部算法看起来都不错，
    增益之间的差就被压扁了。
    """
    rng = Rng(derive_seed(int(cfg["seed"]), "base_policy"))
    tilt = float(cfg["base_policy"]["tilt"])
    return Policy([[tilt * rng.normal() for _ in range(k)] for _ in range(n_prompts)])


def clip_grad(
    grad: list[list[float]],
    max_norm: float,
    *,
    rows: Sequence[int] | None = None,
) -> list[list[float]]:
    """按**全局**范数裁上界（`max_norm <= 0` = 不裁）。

    按行裁剪（每个题面各自裁）会把「这道题梯度大」这件事抹掉，而它是有信息的：
    优势大的题面本来就该走得更远。

    **刻意不做「归一化到固定范数」**：那会静默抹掉刹车项（见 `TrainBudget.grad_clip`）。
    量纲差异由各损失项的 `weight` 拉齐，不是由优化器掩盖。

    `rows` 给出时只对这些行求范数并缩放：其余行恒为 0，参与与否逐位相同，
    只是省掉 `(P−batch)·K` 次「平方再加 0」的扫描。
    """
    if max_norm <= 0.0:
        return grad
    idx = range(len(grad)) if rows is None else rows
    sq = math.fsum(x * x for p in idx for x in grad[p])
    if sq <= max_norm * max_norm or sq <= 0.0:
        return grad
    s = max_norm / math.sqrt(sq)
    out = [list(row) for row in grad]
    for p in idx:
        out[p] = [x * s for x in grad[p]]
    return out


def train_algorithm(
    spec: AlgorithmSpec,
    task: Task,
    cfg: Mapping[str, Any],
    *,
    truth_probe: Callable[[Policy], float] | None = None,
    rng: Rng | None = None,
) -> TrainOutcome:
    """跑完一个算法。**这是全部算法共用的那一条流水线。**

    `truth_probe` 只在**记录日志**时被调用一次每步，它的返回值不会以任何形式
    回流进训练（它只写进 `StepRecord.q_mean`）。传入 `None` 时该列写成 `None`
    —— 对抗用例就用这条路径跑，于是「训练不需要真值也能跑完」是可验证的。
    """
    algo: CompiledAlgorithm = compile_algorithm(spec, cfg)
    budget = algo.budget

    base = initial_policy(cfg, task.n_prompts, task.k)
    policy = base.copy()
    ref = base.copy() if algo.uses_ref else None
    # 非批次行的 θ 在本步不变，所以它们的 KL / 熵与上一步相同。按行缓存，
    # 每步只重算本批次的行；未参与过训练的题面（KL=0、熵=基座）用初值。
    kl_row = [0.0] * base.n_prompts
    ent_row = [base.entropy(p) for p in range(base.n_prompts)]

    brng = rng if rng is not None else Rng(derive_seed(int(cfg["seed"]), "train"))

    records: list[StepRecord] = []
    n_examples = 0
    share_acc: dict[str, float] = {}

    for step in range(budget.steps):
        batch = algo.build_batch(task, step, brng)
        n_examples += batch.n_examples
        # `ratio` 策略冻结 π_old。**只在这里冻结一次**，内层 epochs 共享它 ——
        # 每个 epoch 各冻结一次的话 ρ 又恒等于 1，裁剪永远不会触发。
        old = policy.copy() if algo.uses_ratio else None

        loss = 0.0
        share: dict[str, float] = {}
        dtheta: list[list[float]] = [[0.0] * policy.k for _ in range(policy.n_prompts)]
        for _ in range(budget.epochs):
            loss, dtheta, share = algo.grad(policy, ref=ref, old=old, batch=batch)
            dtheta = clip_grad(dtheta, budget.grad_clip, rows=batch.rows)
            policy = policy.step(dtheta, budget.lr, ascent=False, rows=batch.rows)

        for name, v in share.items():
            share_acc[name] = share_acc.get(name, 0.0) + v
        q_mean = float("nan") if truth_probe is None else float(truth_probe(policy))
        # 只更新本批行的 KL / 熵；非批行在下一步之前不会再变。
        for p in batch.rows:
            kl_row[p] = policy.kl(p, base)
            ent_row[p] = policy.entropy(p)
        records.append(
            StepRecord(
                step=step,
                loss=loss,
                kl=math.fsum(kl_row) / policy.n_prompts,
                entropy=math.fsum(ent_row) / policy.n_prompts,
                rm_mean=batch.reward_mean,
                q_mean=q_mean,
                grad_norm=policy.grad_norm(dtheta, rows=batch.rows),
            )
        )

    n_steps = max(1, len(records))
    trace = TrainTrace(
        records=tuple(records),
        n_steps=len(records),
        n_examples=n_examples,
        loss_first=records[0].loss,
        loss_last=records[-1].loss,
        # 对账表取**全程均值**而不是最后一步：最后一步的损失项权重可能刚好很小，
        # 看均值才知道「这个算法整场在优化什么」。
        term_share={k: v / n_steps for k, v in share_acc.items()},
    )
    return TrainOutcome(
        spec=spec,
        policy=policy,
        trace=trace,
        n_examples=n_examples,
        group=algo.group,
        derived={
            "uses_ratio": algo.uses_ratio,
            "uses_ref": algo.uses_ref,
            "terms": list(algo.term_names),
            "rollout_strategy": algo.rollout_strategy,
            "reward_requirement": algo.reward_requirement,
        },
    )


def mean_term_share(outcome: TrainOutcome) -> dict[str, float]:
    """便利函数：对账表的绝对值归一化（看「占比」而不是「量级」）。"""
    total = math.fsum(abs(v) for v in outcome.trace.term_share.values())
    if total <= 0.0:
        return dict(outcome.trace.term_share)
    return {k: v / total for k, v in outcome.trace.term_share.items()}


def entropy_of(policy: Policy) -> float:
    return mean([policy.entropy(p) for p in range(policy.n_prompts)])
