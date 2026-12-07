"""策略：`θ ∈ R^{P×K}` 上的 softmax 分布。

## 为什么这个项目可以只用标准库就做出真的 RL 循环

因为把策略限制成**每个题面一个 K 路 categorical 分布**之后，所有量都是精确可算的：
概率、对数概率、熵、KL、以及**解析梯度**。没有采样估计、没有自动微分、没有框架。
120 步 × 8 个算法 × 40 个题面的全部前向反向，在纯 Python 里是毫秒级。

这不是「玩具化」——它是**受控的机制演示**：所有会掩盖机制的噪声都被拿掉了，
所以「哪个算法在薅奖励模型的羊毛」这件事能一眼看见。

## 唯一的数学不变量：通用 softmax 反向

全部损失项都只声明一件事：**`g = ∂L/∂logπ`（一个 P×K 的矩阵）**。
然后

```
∂L/∂θ_pj = g_pj − π_pj · Σ_k g_pk
```

这一条把「损失项库」的规模压掉了一个数量级，也把一个容易写错的地方
（每个项各写一遍链式法则）变成了**一个只需要验证一次的地方**。
有一条对抗用例对**每一个损失项**做「解析梯度 vs 数值梯度」的比对 ——
所以这个公式不是「我觉得对」，是被逐项钉住的。

推导：`∂logπ_k/∂θ_j = δ_jk − π_j`，于是
`∂L/∂θ_j = Σ_k g_k(δ_jk − π_j) = g_j − π_j Σ_k g_k`。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

from .stats import mean

__all__ = [
    "softmax",
    "log_softmax",
    "Policy",
    "GradBuffer",
    "policy_from_logits",
]


def _lse(xs: Sequence[float]) -> float:
    """`log Σ exp(x)`，数值稳定版。减去最大值是**必须的**：
    θ 在训练里会长到 ±30，直接 `exp` 会溢出成 `inf`，而 `inf/inf` 是 `nan`，
    `nan` 会一路污染到损失、梯度、以及最终产物。"""
    m = max(xs)
    if m == float("-inf"):
        return m
    return m + math.log(math.fsum(math.exp(x - m) for x in xs))


def log_softmax(xs: Sequence[float]) -> list[float]:
    z = _lse(xs)
    return [x - z for x in xs]


def softmax(xs: Sequence[float]) -> list[float]:
    return [math.exp(v) for v in log_softmax(xs)]


@dataclass
class GradBuffer:
    """`∂L/∂logπ` 的累加器。

    **必须能累加**：一个算法声明了多个损失项，它们的梯度要先在 `logπ` 空间相加，
    再统一过 softmax 反向。逐项过反向再相加虽然线性上等价，但会多算 N 次
    `Σ_k g_k`，而且更重要的是：**先在 `logπ` 空间相加，才能让「每一项贡献了多少」
    这件事可对账**（`TrainTrace.term_share` 就是这么来的）。

    用 `zeros(..., rows=...)` 构造时，非 `rows` 行共享同一个零行 —— 调用方只许
    写 `rows`（全部损失项都只写 `TermContext.rows` / 其子集）。
    """

    n_prompts: int
    k: int
    data: list[list[float]]

    @classmethod
    def zeros(
        cls, n_prompts: int, k: int, *, rows: Iterable[int] | None = None
    ) -> "GradBuffer":
        """全零缓冲。

        `rows` 给出时只有这些行各拿一份独立的零行，其余行**共享同一个零行**：
        损失项只会写 `rows`，非 `rows` 行只会在 `grad_from_logpi` 里被读到
        「是不是全零」然后原样复制。省掉 `(P−|rows|)` 次长度为 K 的分配。
        """
        if rows is None:
            return cls(n_prompts, k, [[0.0] * k for _ in range(n_prompts)])
        shared = [0.0] * k
        data = [shared] * n_prompts
        for p in rows:
            data[p] = [0.0] * k
        return cls(n_prompts, k, data)

    def scale(self, s: float, *, rows: Iterable[int] | None = None) -> None:
        """整块乘以标量。`rows` 给出时只缩放这些行 —— **调用方必须保证其余行是 0**，
        于是「跳过它们」与「逐个乘 0」逐位相同（`β·0 = 0`）。"""
        for p in range(len(self.data)) if rows is None else rows:
            row = self.data[p]
            for j in range(self.k):
                row[j] *= s


class Policy:
    """一个 softmax 策略。**不可变语义**：`step` 返回新对象，不改自己。

    不可变是有意的：训练循环里要同时持有 `π`（当前）、`π_ref`（参考）、
    `π_old`（批次开始时的快照）。如果 `step` 原地改，`π_old` 会跟着一起变，
    于是重要性比 `ρ ≡ 1`，**PPO 的裁剪永远不会触发** —— 而裁剪不触发时
    PPO 就退化成 REINFORCE，实验看起来「跑通了」，实际什么都没测。
    """

    __slots__ = ("theta", "n_prompts", "k", "_lp", "_pr")

    def __init__(self, theta: Sequence[Sequence[float]]) -> None:
        self.theta: list[list[float]] = [list(row) for row in theta]
        self.n_prompts = len(self.theta)
        self.k = len(self.theta[0]) if self.theta else 0
        # 每行的 `logπ` / `π` 惰性缓存。**只有不可变语义才允许这样做**：
        # θ 一旦构造就不再变，所以同一行在一轮前向里被多个损失项反复读取时，
        # `log_softmax` 只算一次。返回给调用方的仍然是**新列表**，缓存不会被外部改坏。
        self._lp: list[list[float] | None] = [None] * self.n_prompts
        self._pr: list[list[float] | None] = [None] * self.n_prompts

    @classmethod
    def _from_owned(cls, theta: list[list[float]]) -> "Policy":
        """用**已经属于新对象**的行列表构造，不再逐行复制。

        公开构造函数 `Policy(...)` 必须防御性地复制入参；但 `step` / `from_flat`
        是刚刚新建了整张 θ，再复制一遍纯属浪费。仅内部热路径使用。
        """
        self = cls.__new__(cls)
        self.theta = theta
        self.n_prompts = len(theta)
        self.k = len(theta[0]) if theta else 0
        self._lp = [None] * self.n_prompts
        self._pr = [None] * self.n_prompts
        return self

    # ---- 构造

    @classmethod
    def from_flat(cls, flat: Sequence[float], n_prompts: int, k: int) -> "Policy":
        return cls._from_owned(
            [list(flat[i * k : (i + 1) * k]) for i in range(n_prompts)]
        )

    def flat(self) -> list[float]:
        return [x for row in self.theta for x in row]

    def copy(self) -> "Policy":
        return Policy(self.theta)

    # ---- 前向

    def log_probs_cached(self, p: int) -> list[float]:
        """`logπ` 的内部缓存本身。**只读** —— 调用方不得修改这个列表。

        热点路径（损失项、评测、反向）用它避免每次复制一份长度 K 的列表；
        需要独立副本的外部调用请用 `log_probs`。
        """
        hit = self._lp[p]
        if hit is None:
            hit = log_softmax(self.theta[p])
            self._lp[p] = hit
        return hit

    def probs_cached(self, p: int) -> list[float]:
        """`π` 的内部缓存本身（**只读**）。值与 `probs` 逐位相同。"""
        hit = self._pr[p]
        if hit is None:
            # `π` 由缓存的 `logπ` 取 exp 得到 —— 与 `softmax(θ)` 逐位相同。
            hit = [math.exp(v) for v in self.log_probs_cached(p)]
            self._pr[p] = hit
        return hit

    def log_probs(self, p: int) -> list[float]:
        return list(self.log_probs_cached(p))

    def probs(self, p: int) -> list[float]:
        return list(self.probs_cached(p))

    def log_prob(self, p: int, j: int) -> float:
        return self.log_probs_cached(p)[j]

    def entropy(self, p: int) -> float:
        return -math.fsum(lp * math.exp(lp) for lp in self.log_probs_cached(p))

    def mean_entropy(self) -> float:
        return mean([self.entropy(p) for p in range(self.n_prompts)])

    def kl(self, p: int, ref: "Policy") -> float:
        """`KL(π(·|p) ‖ π_ref(·|p))`。精确枚举，不采样。"""
        a = self.log_probs_cached(p)
        b = ref.log_probs_cached(p)
        return math.fsum(math.exp(x) * (x - y) for x, y in zip(a, b))

    def mean_kl(self, ref: "Policy") -> float:
        return mean([self.kl(p, ref) for p in range(self.n_prompts)])

    def expectation(self, p: int, values: Sequence[float]) -> float:
        """`E_{π(·|p)}[values]`。精确枚举。"""
        return math.fsum(pr * v for pr, v in zip(self.probs_cached(p), values))

    def mean_expectation(self, values_by_prompt: Sequence[Sequence[float]]) -> float:
        return mean(
            [self.expectation(p, values_by_prompt[p]) for p in range(self.n_prompts)]
        )

    # ---- 反向：**唯一的 softmax 反向**

    def grad_from_logpi(self, g: Sequence[Sequence[float]]) -> list[list[float]]:
        """把 `∂L/∂logπ` 变成 `∂L/∂θ`。

        `∂L/∂θ_pj = g_pj − π_pj · Σ_k g_pk`
        """
        out: list[list[float]] = []
        for p in range(self.n_prompts):
            row = g[p]
            if not any(row):
                # 非批次行的 ∂L/∂logπ 全为 ±0.0 ⇒ ∂L/∂θ 也全为 ±0.0
                # （row[j] − π_j·0 = row[j]）。跳过这一行的 `probs`，
                # 省掉一次 softmax；值逐位不变（符号零也保留）。
                out.append(list(row))
                continue
            s = math.fsum(row)
            pr = self.probs_cached(p)
            out.append([row[j] - pr[j] * s for j in range(self.k)])
        return out

    def step(
        self,
        grad: Sequence[Sequence[float]],
        lr: float,
        *,
        ascent: bool = True,
        rows: Iterable[int] | None = None,
    ) -> "Policy":
        """`θ ← θ ∓ lr·grad`。返回**新对象**（见类文档）。

        `rows` 给出时只更新这些题面行，其余行原样复制。训练里梯度只写本批次的
        题面行，未给出的行 `grad` 恒为 0 —— 复制与「加 0」逐位相同，但省掉
        `(P−batch)·K` 次浮点乘法。不传 `rows` 时行为与之前完全一致。
        """
        sign = 1.0 if ascent else -1.0
        new = [list(row) for row in self.theta]
        for p in range(self.n_prompts) if rows is None else rows:
            thr = self.theta[p]
            grow = grad[p]
            dst = new[p]
            for j in range(self.k):
                dst[j] = thr[j] + sign * lr * grow[j]
        return Policy._from_owned(new)

    def grad_norm(
        self, grad: Sequence[Sequence[float]], *, rows: Iterable[int] | None = None
    ) -> float:
        """梯度范数。`rows` 给出时只统计这些行 —— 其余行恒为 0，参与与否
        对 `fsum`（精确求和）的结果没有影响。"""
        idx = range(len(grad)) if rows is None else rows
        return math.sqrt(math.fsum(x * x for p in idx for x in grad[p]))

    def to_flat_rows(self) -> list[list[float]]:
        return [list(r) for r in self.theta]


def policy_from_logits(rows: Iterable[Sequence[float]]) -> Policy:
    return Policy(list(rows))
