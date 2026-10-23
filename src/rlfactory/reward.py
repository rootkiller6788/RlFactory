"""奖励需求层：把「奖励从哪来」与「奖励怎么变成优势」这两件事收在一处。

`reward_requirement` 的三个取值对应三条路径：

- `implicit` —— **没有奖励模型**。奖励藏在偏好标签里，由损失项自己解读
  （`pref_logsig` 把 `logπ_w − logπ_l` 当隐式奖励）。优势全是 0。
- `scalar` —— 需要一个标量奖励模型，优势 = `r − 批均值`。基线取整个批次的均值，
  这是 PPO 那一系最朴素的做法（也因此需要「批」这个概念）。
- `group_relative` —— 同一题面内一组样本，优势 = `(r − 组均值) / 组标准差`。
  这是 GRPO 的全部内容：**用组内统计量顶掉价值函数**。

## 这个模块读不到真值 —— 而且是结构性的

`RewardModel` 只保存 `rm_weights` 与 `rm_length_bias`，**不持有 `World` 对象**。
于是 `train.py` 拿到它之后，没有任何路径回到 `world.quality()`：不是「我们约定不调」，
是「对象上没有那条路」。有一条对抗用例读源码断言 `train.py` / `objectives.py` /
`algorithms.py` / `reward.py` 里不出现 `quality(` 与 `true_weights`。

`RewardModel.score()` 与 `World.rm_reward()` 必须给出**逐位相同**的数 ——
有一条对抗用例逐回答比对这一点。两个函数各写一份公式的后果不是「重复」，
而是「训练用的奖励与评测用的奖励不是同一个东西」，那种 bug 会让全部结论静默偏移。
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from .schema import Response, World
from .stats import mean, variance

__all__ = [
    "RewardModel",
    "ADVANTAGE_MODES",
    "compute_advantages",
]


#: 优势的三种算法。**与 `reward_requirement` 的取值域一字不差** ——
#: 中间不做任何名字映射，因为「声明的字段」与「跑的行为」之间每多一层映射，
#: 就多一个「声明与行为不一致」的机会。
ADVANTAGE_MODES: tuple[str, ...] = ("implicit", "scalar", "group_relative")


class RewardModel:
    """奖励模型的**窄接口**。

    刻意不持有 `World`：一旦持有，`train.py` 就能顺着 `rm.world.quality(...)`
    把真值取出来，而那种越界不会报错、不会崩，只会让「在线 RL 会薅奖励模型的羊毛」
    这个结论变成一句空话（因为它偷偷优化的是真值）。

    另一个理由是**对齐**：`score()` 与 `World.rm_reward()` 必须是同一个函数。
    这里把它独立出来，是为了让对抗用例可以拿两边的结果逐位比对。
    """

    __slots__ = ("weights", "length_bias", "id")

    def __init__(
        self,
        weights: Sequence[float],
        length_bias: float,
        *,
        id: str = "rm",
    ) -> None:
        self.weights: tuple[float, ...] = tuple(float(w) for w in weights)
        self.length_bias = float(length_bias)
        self.id = str(id)

    @classmethod
    def from_world(cls, world: World, *, id: str = "rm") -> "RewardModel":
        """从世界里**只取走奖励模型的参数**。世界对象本身不会被保存。"""
        return cls(world.rm_weights, world.rm_length_bias, id=id)

    def score(self, r: Response) -> float:
        base = math.fsum(w * c for w, c in zip(self.weights, r.components))
        return base + self.length_bias * r.verbosity

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "weights": [round(w, 6) for w in self.weights],
            "length_bias": round(self.length_bias, 6),
        }


# ------------------------------------------------------------------ 优势


def compute_advantages(
    rewards: Sequence[float],
    *,
    mode: str,
    groups: Sequence[int] | None = None,
    eps: float = 1e-6,
) -> list[float]:
    """把一串奖励变成一串优势。

    - `implicit`：全 0。**这不是「没实现」** —— 隐式奖励的算法根本不走这条路，
      它们从偏好标签里直接读出梯度。返回 0 而不是抛异常，是为了让
      `Batch` 的形状对所有算法一致（同一个批对象喂给全部算法）。
    - `scalar`：`(r − mean_batch) / (std_batch + eps)`。基线取**整个批次**。
    - `group_relative`：`(r − mean_group) / (std_group + eps)`。基线取**同组**。

    ## 两条都做了标准化，是刻意的

    标准化的目的是让 `scalar` 与 `group_relative` 的**量纲一致**，
    于是 PPO 与 GRPO 的差别**只剩「基线的范围」**这一个字段 —— 而不是
    「谁的优势恰好大 3 倍」。不标准化的话，`clip_surrogate` 的初始梯度范数
    在两种模式下差 5 倍（0.015 vs 0.079，实测），共享 `lr` 就没法同时伺候两边。

    标准化本身在真实实现里也是标准动作（PPO 的 advantage normalization）。
    它不改变「跟着优势走」这件事，只改变步长量纲。

    `eps` 挡的是「整批/整组全同分 ⇒ 标准差为 0 ⇒ 除零」：全部回答一样好时
    优势应当全为 0（没有可学的方向），而不是变成 `inf`。
    """
    n = len(rewards)
    if mode == "implicit":
        return [0.0] * n
    if mode == "scalar":
        return _standardize(list(range(n)), rewards, eps)
    if mode == "group_relative":
        if groups is None or len(groups) != n:
            raise ValueError("group_relative 需要与 rewards 等长的 groups")
        buckets: dict[int, list[int]] = {}
        for i, g in enumerate(groups):
            buckets.setdefault(int(g), []).append(i)
        out = [0.0] * n
        for idxs in buckets.values():
            out = _standardize(idxs, rewards, eps, into=out)
        return out
    raise ValueError(f"未知的优势算法 {mode!r}（可选：{ADVANTAGE_MODES}）")


def _standardize(
    idxs: Sequence[int],
    rewards: Sequence[float],
    eps: float,
    *,
    into: list[float] | None = None,
) -> list[float]:
    """在 `idxs` 这一组内做 `(r − μ) / (σ + eps)`。"""
    vals = [float(rewards[i]) for i in idxs]
    mu = mean(vals)
    sd = math.sqrt(variance(vals, sample=False))
    denom = sd + eps
    out = into if into is not None else [0.0] * len(rewards)
    for i in idxs:
        out[i] = (float(rewards[i]) - mu) / denom
    return out


def group_rewards(
    model: RewardModel,
    responses: Sequence[Sequence[Response]],
) -> tuple[list[float], list[int]]:
    """把「每行一组回答」拍平成 `(rewards, group_ids)`。

    组 id 直接用**行下标** —— 行与组一一对应，中间不需要再引入一个编号体系。
    多一层编号就多一次「组对错了」的机会，而组对错了 GRPO 会安静地变成
    「全批标准化」，与 PPO 只差一个 KL 项。
    """
    rewards: list[float] = []
    groups: list[int] = []
    for row, group in enumerate(responses):
        for r in group:
            rewards.append(model.score(r))
            groups.append(row)
    return rewards, groups
