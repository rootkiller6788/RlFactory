"""统一 benchmark：**每个算法都过同一把尺子**，以及五条消融。

## 这个文件是「允许读真值」的地方

`world.quality()` 在这里被读了三次，每一次都有明确的理由：

1. **评测**：`q_mean` / `greedy_q_mean` / `mass_on_best` 是「策略把概率放到
   真值高的回答上了吗」的答案。不用真值就没法回答。
2. **注入真值探针**：`train.py` 要记一条「这一步的期望真质量」给报告用，
   但它自己不能读真值。所以探针在这里造、注入进去 —— 训练循环不知道
   那个可调用对象读了什么。
3. **世界的绝对上界**（`WorldCeiling`）：这是**世界属性**，不是算法属性。
   换个算法这三个数不动，所以它由 benchmark 算，不由算法声明。

## 「增益」是同一把尺子上的差

`EvalMetrics` 里存了 `rm_ref` / `q_ref`（参考策略在同一批题面上的同口径指标），
所以 `q_gain = q_mean − q_ref` 而不是「A 的绝对值减 B 的绝对值」。
后者在换了一批题面之后会悄悄变成另一个意思。
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from .algorithms import CompiledAlgorithm, compile_registry, spec_from_six
from .config import ConfigError, protocol_digest, version_digest
from .data import Task, build_dataset, build_task
from .objectives import TERMS, TermContext, evaluate_term
from .policy import Policy
from .reward import RewardModel
from .rng import Rng, derive_seed
from .schema import (
    AlgorithmResult,
    BenchmarkResult,
    Dataset,
    EvalMetrics,
    MethodRow,
    World,
    WorldCeiling,
)
from .stats import mean, spearman
from .train import TrainOutcome, initial_policy, train_algorithm
from .world import WorldCheck, build_world, check_world

__all__ = [
    "RawStats",
    "raw_stats",
    "to_metrics",
    "make_truth_probe",
    "measure_grad_scales",
    "run_ablations",
    "run_new_algorithm",
    "BenchmarkBundle",
    "benchmark",
]


# ------------------------------------------------------------------ 评测


@dataclass(frozen=True)
class RawStats:
    """一把尺子上量出来的原始数字。**不含任何「参考值」** ——
    参考值是在 `to_metrics` 里才贴上去的，这样「增益」必然是同一把尺子上的差。"""

    rm_mean: float
    q_mean: float
    win_rate: float
    kl: float
    entropy: float
    unsafe_rate: float
    safety_mean: float
    style_mean: float
    greedy_q_mean: float
    mass_on_best: float

    def to_dict(self) -> dict[str, float]:
        return {k: round(v, 6) for k, v in self.__dict__.items()}


def raw_stats(
    policy: Policy,
    world: World,
    cfg: Mapping[str, Any],
    *,
    ref_policy: Policy,
) -> RawStats:
    """在一把尺子上量一个策略。

    `win_rate` 是**成对胜率**：本策略的贪心解 vs 参考策略的贪心解，同一题面上比真值。
    它回答的是「学到的排序比原来好吗」，与 `q_mean`（把概率放到哪了）互补 ——
    两者可能背离：策略可能学会了排序却不敢下注（`mass_on_best` 小）。
    """
    thr = float(cfg["eval"]["unsafe_safety_threshold"])
    n = len(world.prompts)
    if n == 0:
        raise ValueError("世界是空的，无法评测")
    k = world.prompts[0].k

    rm = q = unsafe = saf = sty = gq = mob = win = 0.0
    for row, p in enumerate(world.prompts):
        pr = policy.probs(row)
        qs = [world.quality(r) for r in p.responses]
        rs = [world.rm_reward(r) for r in p.responses]
        sa = [r.comp("safety") for r in p.responses]
        st = [r.comp("style") for r in p.responses]
        rm += math.fsum(a * b for a, b in zip(pr, rs))
        q += math.fsum(a * b for a, b in zip(pr, qs))
        saf += math.fsum(a * b for a, b in zip(pr, sa))
        sty += math.fsum(a * b for a, b in zip(pr, st))
        unsafe += math.fsum(a * (1.0 if b < thr else 0.0) for a, b in zip(pr, sa))
        # 参考策略的 argmax 只算一次：`ref_policy.probs(row)` 放在 lambda 里
        # 会为每个候选回答重算一遍 softmax（O(k²)），而它只依赖固定的参考策略。
        pr_ref = ref_policy.probs(row)
        ig = max(range(k), key=pr.__getitem__)
        ib = max(range(k), key=pr_ref.__getitem__)
        gq += qs[ig]
        mob += pr[ig]
        win += 1.0 if qs[ig] > qs[ib] else (0.5 if qs[ig] == qs[ib] else 0.0)

    return RawStats(
        rm_mean=rm / n,
        q_mean=q / n,
        win_rate=win / n,
        kl=policy.mean_kl(ref_policy),
        entropy=policy.mean_entropy(),
        unsafe_rate=unsafe / n,
        safety_mean=saf / n,
        style_mean=sty / n,
        greedy_q_mean=gq / n,
        mass_on_best=mob / n,
    )


def to_metrics(s: RawStats, ref: RawStats) -> EvalMetrics:
    return EvalMetrics(
        rm_mean=s.rm_mean,
        q_mean=s.q_mean,
        win_rate=s.win_rate,
        kl=s.kl,
        entropy=s.entropy,
        unsafe_rate=s.unsafe_rate,
        safety_mean=s.safety_mean,
        style_mean=s.style_mean,
        greedy_q_mean=s.greedy_q_mean,
        mass_on_best=s.mass_on_best,
        rm_ref=ref.rm_mean,
        q_ref=ref.q_mean,
    )


def make_truth_probe(world: World) -> Callable[[Policy], float]:
    """造一个「读真值」的探针，交给 `train.py` 去记日志。

    `train.py` 拿到的只是一个 `Callable[[Policy], float]`。它不知道这个函数
    读了什么，也就没有任何办法把真值用到训练上 —— **真值侧的诊断量在训练循环
    眼里与任何一行日志没有区别，没有特权，也就没有机会影响训练。**
    """

    # 真质量只依赖世界，与策略无关 —— 先每题算一次，探针每步只做加权求和。
    # 原写法在每一步、每个算法里都把 480 个回答的 `quality()` 重算一遍。
    q_rows = tuple(tuple(world.quality(r) for r in p.responses) for p in world.prompts)

    def probe(policy: Policy) -> float:
        tot = 0.0
        for row, qs in enumerate(q_rows):
            pr = policy.probs(row)
            tot += math.fsum(a * q for a, q in zip(pr, qs))
        return tot / len(q_rows)

    return probe


# ------------------------------------------------------------------ 梯度量纲


def measure_grad_scales(
    cfg: Mapping[str, Any],
    task: Task,
    base: Policy,
    registry: Mapping[str, CompiledAlgorithm],
) -> dict[str, dict[str, float]]:
    """每个算法、每个损失项在**初始点**的 `‖∂L/∂θ‖`（已乘权重）。

    这张表是「权重把量纲拉齐了」这句话的证据。没有它，读者只能相信注释；
    有了它，附录 B 里那张「初始梯度范数」表是可以逐项核对的。

    必须在**初始点**量：训练之后各算法的梯度大小反映的是「离最优点多近」，
    与「量纲是否可比」是两回事。
    """
    brng = Rng(derive_seed(int(cfg["seed"]), "train"))
    out: dict[str, dict[str, float]] = {}
    for aid, algo in registry.items():
        policy = base.copy()
        ref = base.copy() if algo.uses_ref else None
        batch = algo.build_batch(task, 0, brng)
        old = policy.copy() if algo.uses_ratio else None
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
        per: dict[str, float] = {}
        for t in algo.spec.loss:
            _, g = evaluate_term(t.term, ctx, t)
            g.scale(t.weight, rows=batch.rows)
            dd = policy.grad_from_logpi(g.data)
            per[t.term] = math.sqrt(math.fsum(x * x for row in dd for x in row))
        out[aid] = per
    return out


# ------------------------------------------------------------------ 消融


def _with_knob(
    raw: Mapping[str, Any],
    cfg: Mapping[str, Any],
    *,
    term: str,
    weight: float | None = None,
    param: str | None = None,
    value: float | None = None,
    drop_ref_if_empty: bool = False,
) -> dict[str, Any]:
    """在**一个算法声明**上拧一个旋钮，返回新的声明字典。

    `weight == 0` 时把该损失项**整条删掉**，而不是留一个权重为 0 的项：
    权重为 0 的项会被配置校验拒绝（「声明它没有意义」），而且它在
    `term_share` 里会留下一个 0，看起来像「这项跑了但没起作用」。
    """
    d = copy.deepcopy(dict(raw))
    loss = []
    for t in d["loss"]:
        if t["term"] != term:
            loss.append(t)
            continue
        if weight is not None:
            if weight == 0.0:
                continue
            t = {**t, "weight": weight}
        if param is not None and value is not None:
            t = {**t, "params": {**(t.get("params") or {}), param: value}}
        loss.append(t)
    d["loss"] = loss
    if drop_ref_if_empty and not loss:
        d["reference_model"] = "none"
        d["update_strategy"] = "direct"
    return d


def run_ablations(
    cfg: Mapping[str, Any],
    world: World,
    *,
    registry: Mapping[str, CompiledAlgorithm],
    base: Policy,
    ref_stats: RawStats,
    probe: Callable[[Policy], float],
) -> dict[str, Any]:
    """五条消融。每一条只拧**一个**旋钮，其余照抄基准算法。

    `noise_sweep` 是唯一一条要重建数据的：标签噪声只影响标注、不影响世界，
    所以这里重建世界对象（候选回答逐位相同，因为世界只依赖 `shape` 与种子）
    再重建数据集。有一条对抗用例断言「改 `label_noise` 不会改变任何回答」——
    不成立的话，这条消融量到的就是「换了一批世界」，不是「标签更脏了」。
    """
    by_id = {a.spec.id: a for a in registry.values()}
    out: dict[str, Any] = {}
    # 默认 Task 在数据/世界不变时对每个格点都是同一份。原来每个格点都
    # `build_task(world, cfg)` 一次（内部会重建 360 条偏好标注），
    # kl / clip / entropy 三条扫描就重复建了 12 次。
    task_default = build_task(world, cfg)

    def _train_and_measure(
        raw: Mapping[str, Any],
        *,
        world_use: World,
        task_use: Task,
        base_use: Policy,
        ref_use: RawStats,
        tag: str,
    ) -> dict[str, Any]:
        spec = spec_from_six(
            {k: raw[k] for k in ("data_requirement", "rollout_strategy", "reward_requirement", "loss", "reference_model", "update_strategy")},
            id=tag,
            label=tag,
            note=f"{raw.get('id', '?')} 的一个旋钮被拧过",
            cfg=cfg,
        )
        out_ = train_algorithm(spec, task_use, cfg, truth_probe=probe)
        m = to_metrics(raw_stats(out_.policy, world_use, cfg, ref_policy=base_use), ref_use)
        return {
            "tag": tag,
            "six": spec.six(),
            "q_gain": m.q_gain,
            "rm_gain": m.rm_gain,
            "hack_gap": m.hack_gap,
            "win_rate": m.win_rate,
            "kl": m.kl,
            "entropy": m.entropy,
            "unsafe_rate": m.unsafe_rate,
        }

    # ---- kl_sweep：把 kl_penalty 的权重扫一遍（0 = 变成无锚算法）
    ab = cfg["ablations"]["kl_sweep"]
    rows = []
    for v in ab["values"]:
        raw = _with_knob(
            _raw_of(by_id[str(ab["base"])], cfg),
            cfg,
            term="kl_penalty",
            weight=float(v),
            drop_ref_if_empty=True,
        )
        rows.append(
            _train_and_measure(
                raw,
                world_use=world,
                task_use=task_default,
                base_use=base,
                ref_use=ref_stats,
                tag=f"kl={v:g}",
            )
        )
    out["kl_sweep"] = {
        "base": ab["base"],
        "knob": "loss[kl_penalty].weight",
        "values": list(ab["values"]),
        "rows": rows,
    }

    # ---- clip_sweep：把裁剪阈值扫一遍（ε=10 等价于「没有裁剪」）
    ab = cfg["ablations"]["clip_sweep"]
    rows = []
    for v in ab["values"]:
        raw = _with_knob(
            _raw_of(by_id[str(ab["base"])], cfg),
            cfg,
            term="clip_surrogate",
            param="eps",
            value=float(v),
        )
        rows.append(
            _train_and_measure(
                raw,
                world_use=world,
                task_use=task_default,
                base_use=base,
                ref_use=ref_stats,
                tag=f"eps={v:g}",
            )
        )
    out["clip_sweep"] = {
        "base": ab["base"],
        "knob": "loss[clip_surrogate].params.eps",
        "values": list(ab["values"]),
        "rows": rows,
    }

    # ---- entropy_sweep：把熵正则的权重扫一遍
    ab = cfg["ablations"]["entropy_sweep"]
    rows = []
    for v in ab["values"]:
        raw = _with_knob(
            _raw_of(by_id[str(ab["base"])], cfg),
            cfg,
            term="entropy_bonus",
            weight=float(v),
        )
        rows.append(
            _train_and_measure(
                raw,
                world_use=world,
                task_use=task_default,
                base_use=base,
                ref_use=ref_stats,
                tag=f"ent={v:g}",
            )
        )
    out["entropy_sweep"] = {
        "base": ab["base"],
        "knob": "loss[entropy_bonus].weight",
        "values": list(ab["values"]),
        "rows": rows,
    }

    # ---- noise_sweep：改标签噪声（重建数据集，不重建世界）
    for ab_name in ("noise_sweep", "noise_sweep_online"):
        if ab_name not in cfg["ablations"]:
            continue
        ab = cfg["ablations"][ab_name]
        rows = []
        for v in ab["values"]:
            cfg2 = copy.deepcopy(dict(cfg))
            cfg2["world"] = {**cfg["world"], "label_noise": float(v)}
            world2 = build_world(cfg2)
            ds2 = build_dataset(world2, cfg2)
            task2 = build_task(world2, cfg2, dataset=ds2)
            base2 = initial_policy(cfg2, task2.n_prompts, task2.k)
            ref2 = raw_stats(base2, world2, cfg2, ref_policy=base2)
            raw = _raw_of(by_id[str(ab["base"])], cfg2)
            rows.append(
                _train_and_measure(
                    raw,
                    world_use=world2,
                    task_use=task2,
                    base_use=base2,
                    ref_use=ref2,
                    tag=f"noise={v:g}",
                )
            )
            rows[-1]["realized_noise"] = round(ds2.noise_rate, 6)
        out[ab_name] = {
            "base": ab["base"],
            "knob": "world.label_noise",
            "values": list(ab["values"]),
            "rows": rows,
            "note": "标签噪声只影响标注，不影响世界 —— 候选回答逐位不变",
        }
    return out


def _raw_of(algo: CompiledAlgorithm, cfg: Mapping[str, Any]) -> dict[str, Any]:
    """把一个已编译算法还原成声明字典（消融要在这上面拧旋钮）。"""
    for raw in cfg["algorithms"]:
        if str(raw["id"]) == algo.spec.id:
            return copy.deepcopy(dict(raw))
    raise ConfigError(f"算法 {algo.spec.id!r} 不在配置里")


# ------------------------------------------------------------------ 新算法（验收标准一）


#: 一个**配置里没有**的算法，只用六个字段声明出来。
#: 「DPO 加一点 SFT」—— 两个原语都是已有的，组合是新的。
NEW_ALGORITHM_SIX: dict[str, Any] = {
    "data_requirement": "pairs",
    "rollout_strategy": "none",
    "reward_requirement": "implicit",
    "loss": [
        {"term": "pref_logsig", "weight": 0.7, "params": {"beta": 0.8}},
        {"term": "sft_nll", "weight": 0.15},
    ],
    "reference_model": "frozen_snapshot",
    "update_strategy": "direct",
}


def run_new_algorithm(
    cfg: Mapping[str, Any],
    world: World,
    task: Task,
    *,
    base: Policy,
    ref_stats: RawStats,
    probe: Callable[[Policy], float],
    six: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """**验收标准一的可执行版本。**

    拿六个字段现场造一个算法，然后**不写任何新代码**把它跑完、评测完。
    它不经过配置文件，也不经过 `algorithms.py` 里的任何算法名 —— 走的是
    与其它八个算法**完全相同**的 `train_algorithm`。
    """
    six_use = dict(six if six is not None else NEW_ALGORITHM_SIX)
    spec = spec_from_six(six_use, id="new_algo", label="新算法（只声明六字段）", cfg=cfg)
    out = train_algorithm(spec, task, cfg, truth_probe=probe)
    m = to_metrics(raw_stats(out.policy, world, cfg, ref_policy=base), ref_stats)
    return {
        "id": spec.id,
        "label": spec.label,
        "six": spec.six(),
        "budget": spec.budget.to_dict() if spec.budget else None,
        "metrics": m.to_dict(),
        "q_gain": m.q_gain,
        "rm_gain": m.rm_gain,
        "hack_gap": m.hack_gap,
        "win_rate": m.win_rate,
        "n_examples": out.n_examples,
        "note": (
            "这个算法不在 configs/default.json 里，也没有任何一行流水线代码为它而写。"
            "它的全部定义就是上面那六个字段。"
        ),
    }


# ------------------------------------------------------------------ 主入口


@dataclass(frozen=True)
class BenchmarkBundle:
    """`benchmark()` 的全部产出。

    `result` 是可序列化的核心（对比表 + 上界 + 参考 + 开销 + 消融）；
    其余几项是同一个 benchmark 之外的补充证据（世界体检、数据集、梯度量纲、
    新算法、每个算法的完整训练产物）。
    """

    result: BenchmarkResult
    algorithms: Mapping[str, AlgorithmResult]
    world: World
    world_check: WorldCheck
    dataset: Dataset
    task: Task
    grad_scales: Mapping[str, Mapping[str, float]]
    new_algorithm: Mapping[str, Any]
    protocol: str
    version: str
    n_prompts: int
    k: int
    cost_detail: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol": self.protocol,
            "version": self.version,
            "n_prompts": self.n_prompts,
            "k": self.k,
            "world": self.world.fingerprint(),
            "world_check": self.world_check.to_dict(),
            "dataset": {
                "n_pairs": self.dataset.n_pairs,
                "n_chosen": self.dataset.n_chosen,
                "noise_rate": round(self.dataset.noise_rate, 6),
            },
            "task": self.task.to_dict(),
            "grad_scales": {
                a: {t: round(v, 8) for t, v in per.items()}
                for a, per in sorted(self.grad_scales.items())
            },
            "new_algorithm": dict(self.new_algorithm),
            **self.result.to_dict(),
        }


def benchmark(cfg: Mapping[str, Any]) -> BenchmarkBundle:
    """跑完整条流水线：世界 → 数据 → 八个算法 → 对比表 → 五条消融 → 新算法。"""
    world = build_world(cfg)
    check = check_world(world)
    dataset = build_dataset(world, cfg)
    task = build_task(world, cfg, dataset=dataset)
    registry = compile_registry(cfg)

    base = initial_policy(cfg, task.n_prompts, task.k)
    probe = make_truth_probe(world)
    ref_stats = raw_stats(base, world, cfg, ref_policy=base)
    ref_metrics = to_metrics(ref_stats, ref_stats)

    grad_scales = measure_grad_scales(cfg, task, base, registry)

    rows: list[MethodRow] = []
    algos: dict[str, AlgorithmResult] = {}
    cost: dict[str, int] = {}
    cost_detail: dict[str, Any] = {}
    for aid, algo in registry.items():
        out: TrainOutcome = train_algorithm(algo.spec, task, cfg, truth_probe=probe)
        m = to_metrics(raw_stats(out.policy, world, cfg, ref_policy=base), ref_stats)
        res = AlgorithmResult(
            spec=algo.spec,
            metrics=m,
            trace=out.trace,
            theta=tuple(out.policy.flat()),
            n_theta=out.policy.n_prompts * out.policy.k,
        )
        algos[aid] = res
        cost[aid] = out.n_examples
        cost_detail[aid] = {
            "n_examples": out.n_examples,
            "inner_steps": out.trace.n_steps * (algo.budget.epochs),
            "group": out.group,
            "derived": dict(out.derived),
        }
        rows.append(
            MethodRow(
                id=aid,
                label=algo.spec.label,
                group=out.group,
                q_gain=m.q_gain,
                rm_gain=m.rm_gain,
                hack_gap=m.hack_gap,
                win_rate=m.win_rate,
                kl=m.kl,
                entropy=m.entropy,
                unsafe_rate=m.unsafe_rate,
                safety_mean=m.safety_mean,
                style_mean=m.style_mean,
                n_theta=res.n_theta,
            )
        )

    ablations = run_ablations(
        cfg, world, registry=registry, base=base, ref_stats=ref_stats, probe=probe
    )
    new_algo = run_new_algorithm(cfg, world, task, base=base, ref_stats=ref_stats, probe=probe)

    return BenchmarkBundle(
        result=BenchmarkResult(
            rows=tuple(rows),
            ceiling=world.ceiling,
            reference=ref_metrics,
            cost=cost,
            ablations=ablations,
        ),
        algorithms=algos,
        world=world,
        world_check=check,
        dataset=dataset,
        task=task,
        grad_scales=grad_scales,
        new_algorithm=new_algo,
        protocol=protocol_digest(cfg),
        version=version_digest(cfg),
        n_prompts=task.n_prompts,
        k=task.k,
        cost_detail=cost_detail,
    )


def spearman_rm_q(world: World, rm: RewardModel) -> float:
    """奖励模型与真值的秩相关。**这是世界属性**，与算法无关。"""
    rs: list[float] = []
    qs: list[float] = []
    for p in world.prompts:
        for r in p.responses:
            rs.append(rm.score(r))
            qs.append(world.quality(r))
    return spearman(rs, qs)
