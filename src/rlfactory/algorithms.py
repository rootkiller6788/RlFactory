"""六字段声明 → 可执行算法。**注册表完全来自配置。**

## 「按字段分派」不等于「硬编码算法」

这个文件里有 `"group"` / `"ratio"` / `"frozen_snapshot"` 这样的字符串，但**没有**
`"dpo"` / `"ppo"` / `"grpo"`。区别不是风格：

- `if spec.rollout_strategy == "group"` —— 加第 9 个算法时**不需要改这个文件**；
- `if spec.id == "grpo"` —— 加第 9 个算法时**必须改这个文件**。

判据是「**加算法要不要改这个文件**」，不是「这个文件里有没有字符串」。
有一条对抗用例读 `algorithms.py` 与 `train.py` 的源码文本，断言里面不出现
任何已声明算法的 id 字面量。

## 编译期检查：声明的损失项能不能凑齐数据

`compile_algorithm` 把「六个字段」翻译成一个 `CompiledAlgorithm`，并顺手检查
每个损失项需要的上下文成分是否被字段组合提供。这一层检查与 `config.py` 的
14 条交叉约束**刻意重复**：`config.py` 守的是「配置文件的语义」，
这里守的是「一个直接构造的 `AlgorithmSpec` 也不能绕过」——
验收标准一是「只用六个字段构造一个新算法」，那条路径**不经过配置文件**。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

from .data import Batch, Task, batch_rows, chosen_for_rows, pairs_for_rows
from .objectives import TERMS, TermContext, evaluate_term
from .policy import GradBuffer, Policy
from .reward import compute_advantages
from .rng import Rng
from .schema import AlgorithmSpec, LossTerm, TrainBudget

__all__ = [
    "CompiledAlgorithm",
    "compile_algorithm",
    "compile_registry",
    "parse_spec",
    "spec_from_six",
]


class CompileError(ValueError):
    """声明的六字段组合凑不齐数据。**在跑之前抛出。**"""


# ------------------------------------------------------------------ 编译


@dataclass(frozen=True)
class CompiledAlgorithm:
    """一个**可执行**的算法。全部行为都从下面这六个字段派生出来。

    注意这里没有 `if spec.id == ...` 这种分支：`id` 只出现在日志与产物里，
    从不参与行为决策。这是「六字段定义一个算法」在类型层面的样子。
    """

    spec: AlgorithmSpec
    budget: TrainBudget
    data_requirement: str
    rollout_strategy: str
    reward_requirement: str
    reference_model: str
    update_strategy: str

    # ---- 派生属性（全部是六个字段的函数）

    @property
    def group(self) -> str:
        """`offline` / `online`。**只由 `rollout_strategy` 决定。**"""
        return "offline" if self.rollout_strategy == "none" else "online"

    @property
    def uses_ratio(self) -> bool:
        return self.update_strategy == "ratio"

    @property
    def uses_ref(self) -> bool:
        return self.reference_model != "none"

    @property
    def term_names(self) -> tuple[str, ...]:
        return tuple(t.term for t in self.spec.loss)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.spec.id,
            "label": self.spec.label,
            "group": self.group,
            "six": self.spec.six(),
            "budget": self.budget.to_dict(),
            "derived": {
                "uses_ratio": self.uses_ratio,
                "uses_ref": self.uses_ref,
                "terms": list(self.term_names),
            },
        }

    # ---- 数据

    def build_batch(self, task: Task, step: int, rng: Rng) -> Batch:
        """按 `data_requirement` + `rollout_strategy` 取一个批次。

        **三个分支对应三种数据需求，而不是三个算法。** 同一个分支服务的算法
        可以有完全不同的损失项（`sft` 与 `orpo` 都走 `chosen`/`pairs` 分支，
        `ppo` 与 `grpo` 都走 `group` 分支）。
        """
        rows = batch_rows(task.n_prompts, self.budget.batch_prompts, step=step, rng=rng)

        if self.data_requirement == "prompts":
            # rollout：把该题面的候选整组取出来打分。
            # 这里是**枚举**而不是采样 —— 见 `data.Task` 的文档。
            n, k = task.n_prompts, task.k
            adv = [[0.0] * k for _ in range(n)]
            rewards: list[float] = []
            groups: list[int] = []
            for r in rows:
                # 奖励只依赖固定的 rm 与候选回答，Task 已经缓存了整张表；
                # 这里按行拼接，顺序与「逐回答打分」完全一致。
                rewards.extend(task.reward_matrix[r])
                groups.extend([r] * k)
            flat = compute_advantages(
                rewards, mode=self.reward_requirement, groups=groups
            )
            i = 0
            for r in rows:
                for j in range(k):
                    adv[r][j] = flat[i]
                    i += 1
            return Batch(
                rows=rows,
                advantages=tuple(tuple(row) for row in adv),
                chosen=None,
                pairs=None,
                n_examples=len(rewards),
                reward_mean=(math.fsum(rewards) / len(rewards)) if rewards else 0.0,
            )

        if self.data_requirement == "pairs":
            # **`pairs` 数据里同时带着 chosen。** 这不是顺手给的：ORPO 的损失就是
            # 「SFT 项 + odds-ratio 项」，而它的 `data_requirement` 只能是 `pairs`
            # （odds_ratio 要成对数据）。如果这里只给 pairs，ORPO 的 SFT 项会安静地
            # 拿到空数据、贡献 0 梯度 —— 跑得通、不报错，只是 ORPO 变成了纯 OR。
            prs = pairs_for_rows(task, rows, self.budget.pair_batch, step=step, rng=rng)
            return Batch(
                rows=rows,
                advantages=None,
                chosen=chosen_for_rows(task, rows),
                pairs=prs,
                n_examples=len(prs),
                reward_mean=0.0,
            )

        ch = chosen_for_rows(task, rows)
        return Batch(
            rows=rows,
            advantages=None,
            chosen=ch,
            pairs=None,
            n_examples=sum(len(v) for v in ch.values()),
            reward_mean=0.0,
        )

    # ---- 前向 + 反向

    def grad(
        self,
        policy: Policy,
        *,
        ref: Policy | None,
        old: Policy | None,
        batch: Batch,
    ) -> tuple[float, list[list[float]], dict[str, float]]:
        """把全部损失项先加在 `logπ` 空间，再**统一过一次** softmax 反向。

        先加再反向（而不是逐项反向再相加）有两个好处：只算一次 `Σ_k g_k`，
        以及**每一项贡献了多少是可对账的** —— 返回的第三个值就是那张对账表。
        """
        ctx = TermContext(
            policy=policy,
            n_prompts=policy.n_prompts,
            k=policy.k,
            rows=batch.rows,
            ref=ref,
            old=old,
            advantages=batch.advantages,
            chosen=batch.chosen,
            pairs=batch.pairs,
        )
        acc = GradBuffer.zeros(policy.n_prompts, policy.k, rows=batch.rows)
        loss = 0.0
        share: dict[str, float] = {}
        for t in self.spec.loss:
            value, g = evaluate_term(t.term, ctx, t)
            weighted = t.weight * value
            loss += weighted
            share[t.term] = share.get(t.term, 0.0) + weighted
            g.scale(t.weight, rows=batch.rows)
            # 损失项只写 `batch.rows` 这些行（`TermContext.rows` 就是它），
            # 其余行的梯度恒为 0 —— 跳过它们只是省掉「把 0 加到 0 上」，
            # 累加结果逐位不变。
            for p in batch.rows:
                acc_row = acc.data[p]
                g_row = g.data[p]
                for j in range(policy.k):
                    acc_row[j] += g_row[j]
        return loss, policy.grad_from_logpi(acc.data), share


def parse_spec(raw: Mapping[str, Any], cfg: Mapping[str, Any]) -> AlgorithmSpec:
    """把配置里的一段字典变成 `AlgorithmSpec`。

    `budget` 缺省取 `cfg["train"]` —— **这不是算法差异**，所以新算法不写它。
    """
    loss = tuple(
        LossTerm(
            term=str(t["term"]),
            weight=float(t.get("weight", 1.0)),
            params={k: float(v) for k, v in (t.get("params") or {}).items()},
        )
        for t in raw["loss"]
    )
    b = raw.get("budget") or cfg["train"]
    budget = TrainBudget(
        steps=int(b["steps"]),
        lr=float(b["lr"]),
        batch_prompts=int(b["batch_prompts"]),
        group_size=int(b["group_size"]),
        pair_batch=int(b["pair_batch"]),
        epochs=int(b["epochs"]),
        grad_clip=float(b.get("grad_clip", 0.0)),
    )
    return AlgorithmSpec(
        id=str(raw["id"]),
        label=str(raw.get("label", raw["id"])),
        note=str(raw.get("note", "")),
        data_requirement=str(raw["data_requirement"]),
        rollout_strategy=str(raw["rollout_strategy"]),
        reward_requirement=str(raw["reward_requirement"]),
        loss=loss,
        reference_model=str(raw["reference_model"]),
        update_strategy=str(raw["update_strategy"]),
        budget=budget,
    )


def spec_from_six(
    six: Mapping[str, Any],
    *,
    id: str,
    label: str = "",
    note: str = "",
    cfg: Mapping[str, Any],
) -> AlgorithmSpec:
    """**只用六个字段**构造一个算法。预算走共享默认值。

    这个函数就是验收标准一的可执行形式：`acceptance.py` 拿它现场造一个
    配置里没有的算法，然后**不写任何新代码**把它跑完。
    """
    raw = {
        "id": id,
        "label": label or id,
        "note": note,
        **{k: six[k] for k in AlgorithmSpec.SIX},
    }
    return parse_spec(raw, cfg)


def compile_algorithm(spec: AlgorithmSpec, cfg: Mapping[str, Any]) -> CompiledAlgorithm:
    """编译。**凑不齐数据就抛，不留到训练时才发现。**"""
    data = spec.data_requirement
    rollout = spec.rollout_strategy
    reward = spec.reward_requirement
    ref = spec.reference_model
    upd = spec.update_strategy

    if not spec.loss:
        raise CompileError(f"算法 {spec.id!r} 的 loss 是空的 —— 没有损失项就没有算法")

    available: set[str] = set()
    if data == "chosen":
        available.add("chosen")
    elif data == "pairs":
        available |= {"pairs", "chosen"}
    elif data == "prompts":
        available.add("advantages")
    if ref != "none":
        available.add("ref")
    if upd == "ratio":
        available.add("old")

    for t in spec.loss:
        ts = TERMS.get(t.term)
        if ts is None:
            raise CompileError(
                f"算法 {spec.id!r} 声明了未登记的损失项 {t.term!r}（可选：{tuple(TERMS)}）"
            )
        missing = [n for n in ts.needs if n not in available]
        if missing:
            raise CompileError(
                f"算法 {spec.id!r} 的损失项 {t.term!r} 需要 {missing}，"
                f"但六字段给出的上下文只有 {sorted(available)}。"
                "「六字段是契约」的意思就是：声明了就要凑得齐，凑不齐必须在这里炸"
            )

    b = spec.budget or TrainBudget(
        steps=int(cfg["train"]["steps"]),
        lr=float(cfg["train"]["lr"]),
        batch_prompts=int(cfg["train"]["batch_prompts"]),
        group_size=int(cfg["train"]["group_size"]),
        pair_batch=int(cfg["train"]["pair_batch"]),
        epochs=int(cfg["train"]["epochs"]),
        grad_clip=float(cfg["train"].get("grad_clip", 0.0)),
    )

    return CompiledAlgorithm(
        spec=spec,
        budget=b,
        data_requirement=data,
        rollout_strategy=rollout,
        reward_requirement=reward,
        reference_model=ref,
        update_strategy=upd,
    )


def compile_registry(cfg: Mapping[str, Any]) -> dict[str, CompiledAlgorithm]:
    """**注册表完全来自配置。** 没有一行是「内置算法」。

    这意味着「配置里删掉 ppo」不会留下一个跑不了的死引用 —— 它真的就不跑了。
    """
    out: dict[str, CompiledAlgorithm] = {}
    for raw in cfg["algorithms"]:
        spec = parse_spec(raw, cfg)
        out[spec.id] = compile_algorithm(spec, cfg)
    return out
