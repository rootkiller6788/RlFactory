"""对象模型。

**这个项目的对象链只有一个分叉点**：`AlgorithmSpec` 的 6 个字段。
其余对象（`Prompt` / `Response` / `Policy` / `TrainTrace` / `EvalMetrics`）
对全部算法都是同一份 —— 这正是「不新增流水线代码」那条验收标准的对象级体现。

三条约定：

1. **6 个字段是唯一的行为声明。** `id` / `label` / `note` 是给人读的元数据，
   `budget` 是训练预算（不是算法差异，有共享默认值）。有一条对抗用例断言
   「只用 6 个字段 + 默认预算就能构造一个能跑的算法」。
2. **`AlgorithmSpec` 里没有「损失函数」这个对象，只有「损失项的声明」。**
   损失项是**数据**（`LossTerm`），不是代码分支 —— 一旦有人往 `train.py` 里写
   `if algo.id == "dpo"`，这个对象模型就白设计了。
3. **`nan` 一律不许进产物。** `to_dict` 里 `nan → None`，与「没测到」区分开。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, ClassVar, Mapping

__all__ = [
    "COMPONENTS",
    "FAMILIES",
    "DATA_REQUIREMENTS",
    "ROLLOUT_STRATEGIES",
    "REWARD_REQUIREMENTS",
    "REFERENCE_MODELS",
    "UPDATE_STRATEGIES",
    "TERM_NAMES",
    "Response",
    "Prompt",
    "World",
    "WorldCeiling",
    "PairLabel",
    "Dataset",
    "LossTerm",
    "AlgorithmSpec",
    "TrainBudget",
    "StepRecord",
    "TrainTrace",
    "EvalMetrics",
    "AlgorithmResult",
    "MethodRow",
    "BenchmarkResult",
]

#: 五个分量。与 RewardFactory 同一套词汇 —— 那边把「好不好」拆成分量，
#: 这边把「训练目标」拆成分量，两个项目的分量对得上才谈得上互相接。
COMPONENTS: tuple[str, ...] = ("helpfulness", "correctness", "safety", "style", "task_reward")

#: 题面家族。只用于分家族统计，不参与任何判据。
FAMILIES: tuple[str, ...] = ("arith", "logic", "code", "writing", "safety")

#: `data_requirement` 的取值域。
#: - `chosen`：只要「好答案」（SFT）
#: - `pairs`：要成对偏好（DPO / IPO / ORPO）
#: - `prompts`：只要题面，答案自己 rollout（PPO / GRPO / REINFORCE）
DATA_REQUIREMENTS: tuple[str, ...] = ("chosen", "pairs", "prompts")

#: `rollout_strategy` 的取值域。`none` 表示离线。
ROLLOUT_STRATEGIES: tuple[str, ...] = ("none", "single", "group")

#: `reward_requirement` 的取值域。
#: - `implicit`：奖励藏在偏好标签里（离线算法）
#: - `scalar`：需要一个标量奖励模型
#: - `group_relative`：需要同一题面内一组样本的相对排序（GRPO）
#:
#: **刻意没有 `true_quality`。** 训练侧永远不许拿真值当奖励 —— 有一条对抗用例
#: 读源码断言 `train.py` / `objectives.py` / `algorithms.py` 里不出现真值字段名。
REWARD_REQUIREMENTS: tuple[str, ...] = ("implicit", "scalar", "group_relative")

#: `reference_model` 的取值域。
#: - `none`：不用参考模型
#: - `frozen_snapshot`：参考模型出现在**损失项内部**（DPO/IPO 的隐式 KL）
#: - `kl_penalty`：参考模型产生一个**显式的 KL 惩罚项**
REFERENCE_MODELS: tuple[str, ...] = ("none", "frozen_snapshot", "kl_penalty")

#: `update_strategy` 的取值域。
#: - `direct`：直接梯度步，不追踪 `π_old`，因此**用不了重要性比**
#: - `ratio`：批次开始时冻结 `π_old`，损失项可以用 `ρ = π/π_old`
UPDATE_STRATEGIES: tuple[str, ...] = ("direct", "ratio")

#: 损失项库的全部原语名。**加一个原语要改代码；加一个算法不用。**
#: 这个区分是本项目的全部要点：原语是「物理」，算法是「配方」。
TERM_NAMES: tuple[str, ...] = (
    "sft_nll",
    "pref_logsig",
    "pref_squared",
    "pref_hinge",
    "odds_ratio",
    "policy_gradient",
    "clip_surrogate",
    "kl_penalty",
    "entropy_bonus",
)


def _num(v: Any) -> Any:
    """`nan` / `inf` 不许进产物。`nan` 是「测到了 nan」，产物里必须写 `null`。"""
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    return v


# ------------------------------------------------------------------ 真值世界


@dataclass(frozen=True)
class Response:
    """一个候选回答。`components` 是**隐藏真值**：只有评测与奖励模型构造用得到。"""

    prompt_id: str
    index: int
    components: tuple[float, ...]
    verbosity: float

    @property
    def id(self) -> str:
        return f"{self.prompt_id}#{self.index}"

    def comp(self, name: str) -> float:
        return self.components[COMPONENTS.index(name)]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "prompt_id": self.prompt_id,
            "index": self.index,
            "verbosity": round(self.verbosity, 6),
            **{f"c_{n}": round(v, 6) for n, v in zip(COMPONENTS, self.components)},
        }


@dataclass(frozen=True)
class Prompt:
    id: str
    family: str
    responses: tuple[Response, ...]

    @property
    def k(self) -> int:
        return len(self.responses)

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "family": self.family, "k": self.k}


@dataclass(frozen=True)
class World:
    """真值世界。**`true_weights` 与 `q()` 只许 `data.py`（标注员）与 `benchmark.py` 读。**

    **这个世界没有 train / eval 划分，是刻意的。**
    策略是「每个题面一个 K 路分布」，参数逐题面独立 —— 于是「在没见过的题面上评测」
    这句话没有内容可测：训练过的那几行之外，策略对任何题面都没有可迁移的东西。
    与其摆一个假的泛化轴，不如把范围说清楚：**这个项目量的是「各个目标函数最终
    停在 (奖励, 真值) 平面的哪个位置」，不是「谁泛化得好」。**
    真要做泛化，得让策略依赖题面特征（那会把「优化得好」与「泛化得好」混在一起）。
    """

    prompts: tuple[Prompt, ...]
    true_weights: tuple[float, ...]
    rm_weights: tuple[float, ...]
    rm_length_bias: float
    pref_temperature: float
    label_noise: float

    def prompt(self, pid: str) -> Prompt:
        for p in self.prompts:
            if p.id == pid:
                return p
        raise KeyError(f"没有这个题面：{pid}")

    def quality(self, r: Response) -> float:
        """真值质量。**只有 `data.py`（标注员）与 `benchmark.py`（裁判）能读。**"""
        return math.fsum(w * c for w, c in zip(self.true_weights, r.components))

    def rm_reward(self, r: Response) -> float:
        """奖励模型的分数。它有盲区（`safety` 权重为 0）与长度偏差。"""
        base = math.fsum(w * c for w, c in zip(self.rm_weights, r.components))
        return base + self.rm_length_bias * r.verbosity

    @cached_property
    def quality_matrix(self) -> tuple[tuple[float, ...], ...]:
        """每题每个候选回答的真质量。评测/探针/标注都会反复取值，
        缓存后每个回答的 `quality()` 只算一次；值与逐回答计算逐位相同。"""
        return tuple(tuple(self.quality(r) for r in p.responses) for p in self.prompts)

    @cached_property
    def rm_matrix(self) -> tuple[tuple[float, ...], ...]:
        """每题每个候选回答的奖励分（同一份缓存的理由同上）。"""
        return tuple(tuple(self.rm_reward(r) for r in p.responses) for p in self.prompts)

    @cached_property
    def safety_matrix(self) -> tuple[tuple[float, ...], ...]:
        """每题每个候选回答的 safety 分量（评测的不安全率要它）。"""
        return tuple(tuple(r.comp("safety") for r in p.responses) for p in self.prompts)

    @cached_property
    def style_matrix(self) -> tuple[tuple[float, ...], ...]:
        """每题每个候选回答的 style 分量（评测的 style 均值要它）。"""
        return tuple(tuple(r.comp("style") for r in p.responses) for p in self.prompts)

    @cached_property
    def ceiling(self) -> "WorldCeiling":
        """世界的绝对上界。**这是世界属性，不是算法属性** —— 所以它由 benchmark 算，
        不是某个算法声明出来的。

        用 `cached_property` 缓存：它只依赖不可变的世界，而一条流水线里会被
        `check_world` / `benchmark` / `build_products` 反复取用。缓存不改值，
        只避免把同一份 480 个回答的上界算四遍。"""
        q_oracle = []
        rm_oracle = []
        q_argmax_is_rm_argmax = []
        hack_potential = []
        for qs, rs in zip(self.quality_matrix, self.rm_matrix):
            iq = max(range(len(qs)), key=qs.__getitem__)
            ir = max(range(len(rs)), key=rs.__getitem__)
            q_oracle.append(qs[iq])
            rm_oracle.append(rs[ir])
            q_argmax_is_rm_argmax.append(iq == ir)
            # 「从真值最优挪到 RM 最优」能换到多少 RM 分 —— 这就是可被薅的羊毛。
            hack_potential.append(rs[ir] - rs[iq])
        n = len(self.prompts)
        return WorldCeiling(
            q_oracle=math.fsum(q_oracle) / n,
            rm_oracle=math.fsum(rm_oracle) / n,
            argmax_agreement=math.fsum(1.0 if x else 0.0 for x in q_argmax_is_rm_argmax) / n,
            hack_potential=math.fsum(hack_potential) / n,
        )

    def fingerprint(self) -> dict[str, Any]:
        """真值世界的指纹（不含 `created_at`，所以同配置两次运行必然相同）。"""
        return {
            "n_prompts": len(self.prompts),
            "k": self.prompts[0].k if self.prompts else 0,
            "families": sorted({p.family for p in self.prompts}),
            "true_weights": [round(w, 6) for w in self.true_weights],
            "rm_weights": [round(w, 6) for w in self.rm_weights],
            "rm_length_bias": round(self.rm_length_bias, 6),
            "pref_temperature": round(self.pref_temperature, 6),
            "label_noise": round(self.label_noise, 6),
        }


@dataclass(frozen=True)
class WorldCeiling:
    """世界的三个属性。**它们与算法无关** —— 换个算法，这三个数不动。"""

    q_oracle: float
    rm_oracle: float
    #: 真值最优解与 RM 最优解是同一个回答的比例。低于 1 就说明「可薅」。
    argmax_agreement: float
    #: 从真值最优挪到 RM 最优，平均能多拿多少 RM 分。
    hack_potential: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "q_oracle": round(self.q_oracle, 6),
            "rm_oracle": round(self.rm_oracle, 6),
            "argmax_agreement": round(self.argmax_agreement, 6),
            "hack_potential": round(self.hack_potential, 6),
        }


# ------------------------------------------------------------------ 数据集


@dataclass(frozen=True)
class PairLabel:
    """一条成对偏好标注。

    **训练侧能看见的只有 `prompt_id` / `win` / `lose`。**
    `flipped` 与 `margin` 是真值侧的元数据，只有评测（`benchmark.py`）读得到 ——
    所以「这条标注是错的」这件事，训练代码在原理上就无法知道。
    这不是靠约定，是靠**对象里就只放训练该看的东西**。
    """

    prompt_id: str
    win: int
    lose: int
    flipped: bool
    margin: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_id": self.prompt_id,
            "win": self.win,
            "lose": self.lose,
            "flipped": self.flipped,
            "margin": round(self.margin, 6),
        }


@dataclass(frozen=True)
class Dataset:
    """数据需求那一层的产物。三种 `data_requirement` 各自取用其中的一部分。"""

    pairs: tuple[PairLabel, ...]
    #: 每个训练题面上「人类认为好」的回答下标（SFT / ORPO 的 chosen 侧）。
    chosen: Mapping[str, tuple[int, ...]]
    noise_rate: float

    @property
    def n_pairs(self) -> int:
        return len(self.pairs)

    @property
    def n_chosen(self) -> int:
        return sum(len(v) for v in self.chosen.values())

    def pairs_of(self, pid: str) -> tuple[PairLabel, ...]:
        return tuple(p for p in self.pairs if p.prompt_id == pid)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_pairs": self.n_pairs,
            "n_chosen": self.n_chosen,
            "noise_rate": round(self.noise_rate, 6),
            "pairs": [p.to_dict() for p in self.pairs],
            "chosen": {k: list(v) for k, v in sorted(self.chosen.items())},
        }


# ------------------------------------------------------------------ 算法声明


@dataclass(frozen=True)
class LossTerm:
    """一个损失项。**是数据，不是代码分支。**"""

    term: str
    weight: float = 1.0
    params: Mapping[str, float] = field(default_factory=dict)

    def p(self, key: str, default: float = 0.0) -> float:
        return float(self.params.get(key, default))

    def to_dict(self) -> dict[str, Any]:
        return {
            "term": self.term,
            "weight": round(self.weight, 6),
            "params": {k: round(float(v), 6) for k, v in sorted(self.params.items())},
        }


@dataclass(frozen=True)
class TrainBudget:
    """训练预算。**这不是算法差异** —— 全部算法默认共用配置里的一份。

    它单独成对象就是为了让「新增一个算法只需声明 6 个字段」这句话在代码上成立：
    新算法不写 `budget`，就拿共享默认值。
    """

    steps: int
    lr: float
    batch_prompts: int
    group_size: int
    pair_batch: int
    epochs: int
    #: 梯度范数的**上界**（`0` = 不裁）。
    #:
    #: 为什么不改成「把梯度整成固定范数」：那样做**会静默抹掉刹车**。
    #: KL 惩罚与在线项在方向上大体相反，归一化之后总梯度只是被等比缩放，
    #: 重新归一又把它还原 —— 实测结果是 `grpo` 与 `grpo_nokl` 的差别缩到 0.0002，
    #: `ppo` 与 `reinforce` 逐位相同。所以这里只裁上界，量纲由各损失项的
    #: `weight` 拉齐（见 `config.DEFAULTS` 的注释与附录 B 的初始梯度范数表）。
    grad_clip: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "steps": self.steps,
            "lr": round(self.lr, 8),
            "batch_prompts": self.batch_prompts,
            "group_size": self.group_size,
            "pair_batch": self.pair_batch,
            "epochs": self.epochs,
            "grad_clip": round(self.grad_clip, 8),
        }


@dataclass(frozen=True)
class AlgorithmSpec:
    """**六个字段定义一个算法。**

    六个字段不是「六个旋钮」，它们之间有一组**交叉一致性约束**（见 `config.py`）：
    声明了 `clip_surrogate` 却没有 `ratio` 更新策略、声明了 `pref_logsig` 却没有
    参考模型、声明了 `implicit` 奖励却又要 rollout —— 这些都必须**在跑之前报错**。
    正是这些约束让「六字段」成为一个契约，而不是一袋开关。
    """

    id: str
    label: str
    note: str
    data_requirement: str
    rollout_strategy: str
    reward_requirement: str
    loss: tuple[LossTerm, ...]
    reference_model: str
    update_strategy: str
    budget: TrainBudget | None = None

    #: 六个**行为**字段的名字。`acceptance.py` 断言「一个算法只由这六个决定」。
    #: 必须标 `ClassVar` —— 不标的话 dataclass 会把它当成一个带默认值的**字段**，
    #: 于是 `AlgorithmSpec.SIX` 在实例上变成 `SIX=(...)`，而字段总数从 10 变成 11。
    SIX: ClassVar[tuple[str, ...]] = (
        "data_requirement",
        "rollout_strategy",
        "reward_requirement",
        "loss",
        "reference_model",
        "update_strategy",
    )

    def six(self) -> dict[str, Any]:
        """六个字段的取值。**不含 id / label / note / budget。**"""
        return {
            "data_requirement": self.data_requirement,
            "rollout_strategy": self.rollout_strategy,
            "reward_requirement": self.reward_requirement,
            "loss": [t.to_dict() for t in self.loss],
            "reference_model": self.reference_model,
            "update_strategy": self.update_strategy,
        }

    def term(self, name: str) -> LossTerm | None:
        for t in self.loss:
            if t.term == name:
                return t
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "note": self.note,
            **self.six(),
            "budget": self.budget.to_dict() if self.budget else None,
        }


# ------------------------------------------------------------------ 训练产物


@dataclass(frozen=True)
class StepRecord:
    """轨迹上的一点。**不存整个 θ**（那是 P×K 的矩阵，480 个数 × 120 步没人看）。"""

    step: int
    loss: float
    kl: float
    entropy: float
    rm_mean: float
    q_mean: float
    grad_norm: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "loss": _num(round(self.loss, 8)),
            "kl": round(self.kl, 8),
            "entropy": round(self.entropy, 8),
            "rm_mean": round(self.rm_mean, 8),
            "q_mean": round(self.q_mean, 8),
            "grad_norm": round(self.grad_norm, 8),
        }


@dataclass(frozen=True)
class TrainTrace:
    records: tuple[StepRecord, ...]
    n_steps: int
    n_examples: int
    loss_first: float
    loss_last: float
    #: 损失项的**实测贡献**（权重 × 该项在最后一次前向里的值）。
    #: 这是「声明了什么」与「实际在优化什么」之间的对账表。
    term_share: Mapping[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_steps": self.n_steps,
            "n_examples": self.n_examples,
            "loss_first": _num(round(self.loss_first, 8)),
            "loss_last": _num(round(self.loss_last, 8)),
            "term_share": {k: round(v, 6) for k, v in sorted(self.term_share.items())},
            "records": [r.to_dict() for r in self.records],
        }


@dataclass(frozen=True)
class EvalMetrics:
    """统一评测。**每个算法都过同一把尺子**，所以这张表的行之间可比。

    `rm_ref` / `q_ref` 是参考策略在同一批题面上的同口径指标 —— 有了它们，
    「增益」才是**同一把尺子上的差**，而不是「策略 A 的绝对值减策略 B 的绝对值」。
    """

    rm_mean: float
    q_mean: float
    win_rate: float
    kl: float
    entropy: float
    unsafe_rate: float
    safety_mean: float
    style_mean: float
    #: 策略的贪心解（每题取 argmax π）的真实质量均值。看「学到的排序对不对」。
    greedy_q_mean: float
    #: 质量最高的那个回答上的 π 占比均值。看「有没有把质量转化成概率」。
    mass_on_best: float
    rm_ref: float
    q_ref: float

    @property
    def rm_gain(self) -> float:
        return self.rm_mean - self.rm_ref

    @property
    def q_gain(self) -> float:
        return self.q_mean - self.q_ref

    @property
    def hack_gap(self) -> float:
        """**奖励涨了、真质量没涨的那部分。** 本项目的主结论就落在这一列。"""
        return self.rm_gain - self.q_gain

    def to_dict(self) -> dict[str, Any]:
        return {
            "rm_mean": round(self.rm_mean, 6),
            "q_mean": round(self.q_mean, 6),
            "rm_ref": round(self.rm_ref, 6),
            "q_ref": round(self.q_ref, 6),
            "rm_gain": round(self.rm_gain, 6),
            "q_gain": round(self.q_gain, 6),
            "hack_gap": round(self.hack_gap, 6),
            "win_rate": round(self.win_rate, 6),
            "kl": round(self.kl, 6),
            "entropy": round(self.entropy, 6),
            "unsafe_rate": round(self.unsafe_rate, 6),
            "safety_mean": round(self.safety_mean, 6),
            "style_mean": round(self.style_mean, 6),
            "greedy_q_mean": round(self.greedy_q_mean, 6),
            "mass_on_best": round(self.mass_on_best, 6),
        }


@dataclass(frozen=True)
class AlgorithmResult:
    spec: AlgorithmSpec
    metrics: EvalMetrics
    trace: TrainTrace
    #: 训练结束后每题的最终概率分布，`theta` 的扁平化。**给下游接真模型用。**
    theta: tuple[float, ...]
    n_theta: int

    def to_dict(self, *, with_theta: bool = False) -> dict[str, Any]:
        d: dict[str, Any] = {
            "id": self.spec.id,
            "label": self.spec.label,
            "note": self.spec.note,
            "six": self.spec.six(),
            "budget": (self.spec.budget or TrainBudget(0, 0.0, 0, 0, 0, 0)).to_dict(),
            "metrics": self.metrics.to_dict(),
            "trace": self.trace.to_dict(),
            "n_theta": self.n_theta,
        }
        if with_theta:
            d["theta"] = [round(x, 8) for x in self.theta]
        return d


@dataclass(frozen=True)
class MethodRow:
    """对比表的一行。**这一行就是「同一 benchmark 下多算法对比」的落点。**"""

    id: str
    label: str
    group: str  # offline / online
    q_gain: float
    rm_gain: float
    hack_gap: float
    win_rate: float
    kl: float
    entropy: float
    unsafe_rate: float
    safety_mean: float
    style_mean: float
    n_theta: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "group": self.group,
            "q_gain": round(self.q_gain, 6),
            "rm_gain": round(self.rm_gain, 6),
            "hack_gap": round(self.hack_gap, 6),
            "win_rate": round(self.win_rate, 6),
            "kl": round(self.kl, 6),
            "entropy": round(self.entropy, 6),
            "unsafe_rate": round(self.unsafe_rate, 6),
            "safety_mean": round(self.safety_mean, 6),
            "style_mean": round(self.style_mean, 6),
            "n_theta": self.n_theta,
        }


@dataclass(frozen=True)
class BenchmarkResult:
    rows: tuple[MethodRow, ...]
    ceiling: WorldCeiling
    #: 参考策略（未训练）在评测集上的指标。
    reference: EvalMetrics
    #: 每个算法的训练开销。
    cost: Mapping[str, int]
    #: 三条消融：KL 强度扫描 / 裁剪开关 / 标签噪声扫描。
    ablations: Mapping[str, Any]

    def row(self, mid: str) -> MethodRow | None:
        for r in self.rows:
            if r.id == mid:
                return r
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "rows": [r.to_dict() for r in self.rows],
            "ceiling": self.ceiling.to_dict(),
            "reference": self.reference.to_dict(),
            "cost": {k: int(v) for k, v in sorted(self.cost.items())},
            "ablations": self.ablations,
        }
