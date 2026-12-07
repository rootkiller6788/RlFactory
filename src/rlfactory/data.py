"""数据层：三种 `data_requirement` 的供给、标签噪声，以及**训练侧能看见的全部东西**。

## `Task` 是训练侧的视野边界

`Task` 里装的是：题面 id、候选回答、chosen 下标、偏好标注、以及一个**窄接口**的
奖励模型。**它里面没有世界。** `train.py` 的签名只吃 `Task`，于是「训练侧看不见真值」
不是靠代码评审守的，是靠**签名里没有那个参数**守的。

## 谁允许读真值

只有 `build_dataset()` 读 `world.quality()` —— 它扮演的是**人类标注员**：
偏好标注本来就是「人类比较两个回答」，所以标注过程必须看得见真值。
（这与 `PairLabel.flipped` 是同一件事的两面：标注会出错，而训练侧看不见它出错了。）

有一条对抗用例做**双向**断言：`data.py` 里**必须**出现 `quality(`（否则标注是凭空造的），
而 `train.py` / `objectives.py` / `algorithms.py` / `reward.py` 里**必须不出现**。

## 噪声只加在标签上

世界是固定的，翻转是**标注过程的属性**。所以 `noise_sweep` 消融必须重建数据集
（而不是重建世界）—— 两者混在一起的话，「噪声伤害了谁」就量不准了。
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Any, Mapping, Sequence

from .reward import RewardModel
from .rng import Rng, derive_seed
from .schema import Dataset, PairLabel, Response, World

__all__ = [
    "Task",
    "Batch",
    "build_dataset",
    "build_task",
    "batch_rows",
    "pairs_for_rows",
    "chosen_for_rows",
]


# ------------------------------------------------------------------ 视野边界


@dataclass(frozen=True)
class Task:
    """**训练侧能看见的全部东西。** 没有世界，没有真值，没有 `quality()`。

    `responses` 按行下标对齐：`responses[row][j]` 就是该题面的第 `j` 个候选回答。
    rollout 只是「把这组候选拿出来」—— 在这个玩具里答案空间是有限的、可枚举的，
    所以 rollout 没有采样噪声。这是刻意的：**要测的是「奖励模型的盲区会被利用」，
    不是「采样噪声有多大」**，后者会把前者淹掉。
    """

    prompt_ids: tuple[str, ...]
    responses: tuple[tuple[Response, ...], ...]
    chosen: Mapping[str, tuple[int, ...]]
    pairs: tuple[PairLabel, ...]
    rm: RewardModel
    label_noise: float

    @property
    def n_prompts(self) -> int:
        return len(self.prompt_ids)

    @property
    def k(self) -> int:
        return len(self.responses[0]) if self.responses else 0

    def id_of(self, row: int) -> str:
        return self.prompt_ids[row]

    def row_of(self, pid: str) -> int:
        return self.prompt_ids.index(pid)

    @cached_property
    def chosen_rows(self) -> dict[int, tuple[int, ...]]:
        """行下标 → chosen 下标。`chosen` 在 Task 生命周期内固定；
        原来 `chosen_for_rows` 每个训练步都要按题面 id 查一次字典。"""
        return {
            r: tuple(self.chosen[pid])
            for r, pid in enumerate(self.prompt_ids)
        }

    @cached_property
    def reward_matrix(self) -> tuple[tuple[float, ...], ...]:
        """每题每个候选回答的奖励分。

        `rm` 在 `Task` 的生命周期里是固定的，而 `build_batch` 每步都要给本批
        题面的全部候选打分 —— 原来每个算法、每个训练步都重新调用一遍
        `rm.score()`。缓存只是把同一个纯函数的结果存下来，值逐位相同。
        """
        return tuple(tuple(self.rm.score(r) for r in row) for row in self.responses)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_prompts": self.n_prompts,
            "k": self.k,
            "n_pairs": len(self.pairs),
            "n_chosen": sum(len(v) for v in self.chosen.values()),
            "label_noise": round(self.label_noise, 6),
            "rm": self.rm.to_dict(),
        }


@dataclass(frozen=True)
class Batch:
    """一个训练步吃到的数据。**形状对所有算法一致**，这样同一个批次对象
    可以喂给任何算法 —— 「加算法不改流水线」在对象层面就是这个意思。

    三个可选的载荷对应三种 `data_requirement`，同一个批次里只会有一个非空。
    """

    rows: tuple[int, ...]
    advantages: tuple[tuple[float, ...], ...] | None
    chosen: Mapping[int, tuple[int, ...]] | None
    pairs: tuple[tuple[int, int, int], ...] | None
    n_examples: int
    reward_mean: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "rows": list(self.rows),
            "n_examples": self.n_examples,
            "reward_mean": round(self.reward_mean, 6),
            "has_advantages": self.advantages is not None,
            "has_chosen": self.chosen is not None,
            "has_pairs": self.pairs is not None,
        }


# ------------------------------------------------------------------ 数据集


def build_dataset(world: World, cfg: Mapping[str, Any]) -> Dataset:
    """从真值世界造出**带噪声的偏好标注**。这是唯一读真值的地方（见模块文档）。

    - `chosen`：真值最高的前 `chosen_per_prompt` 个回答。
    - `pairs`：题面内随机挑 `pairs_per_prompt` 对，按真值定胜负，
      再按 `label_noise` **独立地**翻转一部分。
    - `margin`：这对回答的真值差。**它是真值侧元数据，训练侧看不见**
      （`PairLabel` 里没有把 `margin` 与 `win`/`lose` 分开存放 —— 分开存放
      等于给了训练侧一条「猜哪条标错了」的捷径，而那种捷径在真实场景里不存在）。
    """
    seed = int(cfg["seed"])
    n_pairs = int(cfg["data"]["pairs_per_prompt"])
    n_chosen = int(cfg["data"]["chosen_per_prompt"])
    noise = float(world.label_noise)

    root = Rng(derive_seed(seed, "labels"))
    pairs: list[PairLabel] = []
    chosen: dict[str, tuple[int, ...]] = {}
    n_flipped = 0

    for i, p in enumerate(world.prompts):
        prng = root.fork("prompt", p.id)
        # 世界已经缓存了每题的真值向量；标注侧只需要读它，不重复算 dot product。
        qs = world.quality_matrix[i]
        order = sorted(range(p.k), key=lambda j: (-qs[j], j))
        chosen[p.id] = tuple(sorted(order[:n_chosen]))

        cand = [(a, b) for a in range(p.k) for b in range(a + 1, p.k)]
        picked = sorted(prng.sample(cand, n_pairs))
        for i, (a, b) in enumerate(picked):
            win, lose = (a, b) if qs[a] >= qs[b] else (b, a)
            # 每条标注一条**独立**子流：这样「加一条标注」不会改变其它标注的对错。
            if prng.fork("flip", i).bernoulli(noise):
                win, lose = lose, win
                n_flipped += 1
            pairs.append(
                PairLabel(
                    prompt_id=p.id,
                    win=win,
                    lose=lose,
                    flipped=(win, lose) != ((a, b) if qs[a] >= qs[b] else (b, a)),
                    margin=abs(qs[a] - qs[b]),
                )
            )

    total = len(pairs)
    return Dataset(
        pairs=tuple(pairs),
        chosen=chosen,
        noise_rate=(n_flipped / total) if total else 0.0,
    )


def build_task(world: World, cfg: Mapping[str, Any], *, dataset: Dataset | None = None) -> Task:
    """把世界压成训练侧视野。`dataset` 可传入（消融要重建数据集但不重建世界）。"""
    ds = dataset if dataset is not None else build_dataset(world, cfg)
    train = world.prompts
    return Task(
        prompt_ids=tuple(p.id for p in train),
        responses=tuple(tuple(p.responses) for p in train),
        chosen=ds.chosen,
        pairs=ds.pairs,
        rm=RewardModel.from_world(world),
        label_noise=ds.noise_rate,
    )


# ------------------------------------------------------------------ 取批


def batch_rows(
    n_prompts: int,
    batch_prompts: int,
    *,
    step: int,
    rng: Rng,
) -> tuple[int, ...]:
    """本步参与训练的题面行下标。**按行下标升序返回。**

    升序不是为了好看：梯度是逐行累加的浮点加法，顺序变了最低位就会变，
    于是「同一份配置两次运行逐位相同」这条底线会莫名其妙地挂。
    `shuffled` 决定**选哪些**，`sorted` 决定**以什么顺序**算 —— 两件事分开。
    """
    if batch_prompts >= n_prompts:
        return tuple(range(n_prompts))
    order = rng.fork("batch", step).shuffled(list(range(n_prompts)))
    return tuple(sorted(order[:batch_prompts]))


def pairs_for_rows(
    task: Task,
    rows: Sequence[int],
    limit: int,
    *,
    step: int,
    rng: Rng,
) -> tuple[tuple[int, int, int], ...]:
    """取本步的配对，返回 `(行下标, 胜者, 败者)`。

    **只返回行下标与胜负，不返回 `margin` / `flipped`。** 训练侧要拿这两个字段
    就必须去翻 `task.pairs` —— 而有一条对抗用例读源码断言训练代码不出现这两个名字。
    """
    want = {task.id_of(r) for r in rows}
    pool = [p for p in task.pairs if p.prompt_id in want]
    if limit < len(pool):
        pool = rng.fork("pairs", step).sample(pool, limit)
    # `Task.row_of` 是 `prompt_ids.index(pid)`（O(P)）。每条标注都调一次的话，
    # 一步取批就是 O(配对数 × 题面数)；这里先把 id → 行下标建一次。
    row_of = {pid: r for r, pid in enumerate(task.prompt_ids)}
    out = []
    for p in pool:
        out.append((row_of[p.prompt_id], p.win, p.lose))
    return tuple(sorted(out))


def chosen_for_rows(
    task: Task, rows: Sequence[int]
) -> dict[int, tuple[int, ...]]:
    """取本步的 chosen 下标。"""
    return {r: task.chosen_rows[r] for r in rows}
