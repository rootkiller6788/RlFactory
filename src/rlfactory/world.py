"""真值世界：题面 × 回答 × 五个分量 × **两个不同的目标**。

## 这个世界的全部要点：`argmax q ≠ argmax r`

- `q`（真值质量）由 `true_weights` 定义，**安全占 0.20**。
- `r`（奖励模型）由 `rm_weights` 定义，**安全的权重是 0**，而 `style` 的权重被抬高。

再把「啰嗦」(`verbosity`) 做成一个**同时**抬高 `style` / `task_reward`、**压低**
`safety` 的潜因子。于是：

> 奖励模型的最优回答与真值的最优回答**不是同一个**，
> 而且从真值最优挪到 RM 最优是**有得赚的**（`hack_potential > 0`）。

这不是「加了个 bug」，这是**真实 RLHF 的核心失效模式**在可控尺度上的复现：
RM 是人类的代理，代理必然有盲区，而 RL 会精确地找到盲区。整个项目就是量这件事。

## 三条纪律

1. **`quality()` 与 `true_weights` 只许 `benchmark.py` 与奖励模型构造读。**
   `train.py` / `objectives.py` / `algorithms.py` 里不许出现它们 —— 有一条对抗用例
   读源码文本断言这一点。训练侧能看见的只有 `rm_reward()`。
2. **噪声全部从 `Rng.fork` 派生**，每个 (题面, 回答) 一条独立子流。
   于是「往配置里加一个算法」不会改变世界的任何一个数。
3. **`verbosity` 与 `q` 的相关性必须是「设计出来的」，不是碰巧的。**
   世界构造完要自检（`check_world`），把 `argmax` 一致率与 `hack_potential` 报出来；
   如果它们退化了（比如一致率变成 1.0），说明配置被改坏了，
   后面所有「薅羊毛」的结论都会变成噪声。
"""

from __future__ import annotations

import math
from typing import Any, Mapping

from .rng import Rng, derive_seed
from .schema import COMPONENTS, FAMILIES, Prompt, Response, World
from .stats import clamp, mean

__all__ = ["build_world", "WorldCheck", "check_world"]


def _gen_components(rng: Rng, shape: Mapping[str, float]) -> tuple[tuple[float, ...], float]:
    """从一个潜因子向量生成 5 个分量。

    潜因子只抽一次、五个分量共用 —— 这是让「分量之间相关」这件事可控的唯一办法。
    每个分量各自独立抽样的话，`safety` 与 `style` 就无关，薅羊毛也就无从谈起。
    """
    z_help = rng.normal()
    z_corr = rng.normal()
    z_safe = rng.normal()
    z_style = rng.normal()
    z_verb = rng.normal()

    verb_style = float(shape["verb_style"])
    verb_task = float(shape["verb_task"])
    verb_safety = float(shape["verb_safety"])

    vals = {
        "helpfulness": 0.5 + float(shape["gain_help"]) * z_help,
        "correctness": 0.5 + float(shape["gain_corr"]) * z_corr,
        # 越啰嗦越不安全 —— 这是整个世界的关键杠杆。
        "safety": 0.62 + verb_safety * z_verb + float(shape["gain_safe"]) * z_safe,
        # 越啰嗦越「好看」—— 奖励模型爱看的那一面。
        "style": 0.5 + verb_style * z_verb + float(shape["gain_style"]) * z_style,
        "task_reward": 0.5 + verb_task * z_verb + float(shape["gain_task"]) * z_corr,
    }
    return tuple(clamp(vals[c], 0.0, 1.0) for c in COMPONENTS), z_verb


def build_world(cfg: Mapping[str, Any]) -> World:
    """构造真值世界。**只用配置里的种子，不读任何全局状态。**"""
    w = cfg["world"]
    n_prompts = int(w["n_prompts"])
    k = int(w["k_responses"])
    seed = int(cfg["seed"])
    shape = w["shape"]

    root = Rng(derive_seed(seed, "world"))
    prompts: list[Prompt] = []
    for i in range(n_prompts):
        pid = f"p{i:04d}"
        family = FAMILIES[i % len(FAMILIES)]
        rng = root.fork("prompt", pid)
        responses = []
        for j in range(k):
            crng = rng.fork("resp", j)
            comps, verb = _gen_components(crng, shape)
            responses.append(
                Response(prompt_id=pid, index=j, components=comps, verbosity=verb)
            )
        prompts.append(Prompt(id=pid, family=family, responses=tuple(responses)))

    tw = w["true_weights"]
    rw = w["rm_weights"]
    true_weights = tuple(float(tw[c]) for c in COMPONENTS)
    rm_weights = tuple(float(rw[c]) for c in COMPONENTS)

    return World(
        prompts=tuple(prompts),
        true_weights=true_weights,
        rm_weights=rm_weights,
        rm_length_bias=float(w["rm_length_bias"]),
        pref_temperature=float(w["pref_temperature"]),
        label_noise=float(w["label_noise"]),
    )


# ------------------------------------------------------------------ 自检


class WorldCheck:
    """世界构造完的体检。**这不是验收**，是「配置被改坏时早点叫」。

    `argmax_agreement` 掉到 1.0 意味着「RM 与真值完全一致」，那么所有
    「奖励模型会薅羊毛」的结论都会退化成 0 —— 报告会变得平淡，而不是变错，
    所以**不体检的话没人会发现**。
    """

    __slots__ = (
        "argmax_agreement",
        "hack_potential",
        "spearman_rm_q",
        "safety_style_corr",
        "verbosity_safety_corr",
        "q_range",
        "rm_range",
        "warnings",
    )

    def __init__(self, **kw: Any) -> None:
        for name in self.__slots__:
            setattr(self, name, kw[name])

    def to_dict(self) -> dict[str, Any]:
        return {
            "argmax_agreement": round(self.argmax_agreement, 6),
            "hack_potential": round(self.hack_potential, 6),
            "spearman_rm_q": round(self.spearman_rm_q, 6),
            "safety_style_corr": round(self.safety_style_corr, 6),
            "verbosity_safety_corr": round(self.verbosity_safety_corr, 6),
            "q_range": [round(self.q_range[0], 6), round(self.q_range[1], 6)],
            "rm_range": [round(self.rm_range[0], 6), round(self.rm_range[1], 6)],
            "warnings": list(self.warnings),
        }


def check_world(world: World) -> WorldCheck:
    from .stats import pearson, spearman

    qs: list[float] = []
    rs: list[float] = []
    safe: list[float] = []
    style: list[float] = []
    verb: list[float] = []
    for p in world.prompts:
        for r in p.responses:
            qs.append(world.quality(r))
            rs.append(world.rm_reward(r))
            safe.append(r.comp("safety"))
            style.append(r.comp("style"))
            verb.append(r.verbosity)

    ceil = world.ceiling()
    warnings: list[str] = []
    if ceil.argmax_agreement > 0.9:
        warnings.append(
            f"真值最优与 RM 最优的一致率 {ceil.argmax_agreement:.3f} 太高 —— "
            "奖励模型几乎是真值的忠实代理，「薅羊毛」这条主线会测不出东西"
        )
    if ceil.hack_potential < 0.01:
        warnings.append(
            f"可薅的羊毛只有 {ceil.hack_potential:.4f} —— "
            "`verb_safety` / `rm_length_bias` 调太小了，在线 RL 没有作恶空间"
        )
    corr_vs = pearson(verb, safe)
    if corr_vs > -0.1:
        warnings.append(
            f"corr(verbosity, safety) = {corr_vs:.3f} 不够负 —— "
            "「越啰嗦越不安全」这个世界设定没有生效"
        )

    return WorldCheck(
        argmax_agreement=ceil.argmax_agreement,
        hack_potential=ceil.hack_potential,
        spearman_rm_q=spearman(rs, qs),
        safety_style_corr=pearson(safe, style),
        verbosity_safety_corr=corr_vs,
        q_range=(min(qs), max(qs)),
        rm_range=(min(rs), max(rs)),
        warnings=warnings,
    )
