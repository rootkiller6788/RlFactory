"""配置：口径、门槛、以及**六字段之间的交叉一致性约束**。

## 为什么校验比别处重

「六字段定义一个算法」这句话只有在字段之间**有约束**时才成立。否则六字段就是一袋
开关，而一袋开关的正确组合方式是「跑一遍看看」—— 那正是这个项目要消灭的东西。

所以这里对每一类**语义上不可能**的声明组合报错，例如：

- 声明了 `clip_surrogate` 却选 `direct` 更新策略 ⇒ **没有 `π_old`，重要性比恒等于 1**，
  裁剪永远不会触发，PPO 静默退化成 REINFORCE。这类 bug 不会报错、不会崩，
  只会让实验结论变成「裁剪没用」。
- 声明了 `pref_logsig` 却选 `reference_model: none` ⇒ DPO 的隐式 KL 没有参考模型可用，
  损失项会拿到 `logπ_ref = logπ`，于是**恒等式的梯度是 0**，训练原地不动。
- 声明了 `implicit` 奖励却又要 `rollout` ⇒ 奖励藏在标签里，rollout 出来的样本
  没有标签可查。

每条报错都写成「**为什么这是错的**」而不只是「不允许」—— 报错信息是给半年后的自己看的。
"""

from __future__ import annotations

import copy
from typing import Any, Mapping

from .schema import (
    COMPONENTS,
    DATA_REQUIREMENTS,
    REFERENCE_MODELS,
    REWARD_REQUIREMENTS,
    ROLLOUT_STRATEGIES,
    TERM_NAMES,
    UPDATE_STRATEGIES,
)

__all__ = [
    "DEFAULTS",
    "ConfigError",
    "load_config",
    "validate_config",
    "deep_merge",
    "protocol_digest",
    "version_digest",
    "expectations_of",
    "EXPECTATION_CLAIMS",
    "SIX_FIELD_RULES",
]


class ConfigError(ValueError):
    """配置错误。**必须在跑之前抛出** —— 跑了一半才发现的配置问题会污染产物。"""


#: 六字段之间的一致性规则表。**这张表就是「六字段是契约」的实现。**
#: 每条是 `(规则名, 谓词, 报错文案)`；`acceptance.py` 会逐条构造反例验证它真的会抛。
SIX_FIELD_RULES: tuple[str, ...] = (
    "offline_data_has_no_rollout",
    "online_data_needs_rollout",
    "implicit_reward_needs_offline",
    "scalar_reward_needs_rollout",
    "group_relative_needs_group_rollout",
    "clip_needs_ratio",
    "ratio_needs_clip",
    "pref_terms_need_pairs_and_ref",
    "odds_ratio_needs_pairs_without_ref",
    "sft_nll_needs_supervision",
    "pg_terms_need_reward",
    "frozen_snapshot_needs_a_delta_term",
    "kl_penalty_needs_kl_term",
    "loss_is_not_empty",
)


# ------------------------------------------------------------------ 默认值


DEFAULTS: dict[str, Any] = {
    "seed": 20261001,
    "world": {
        "n_prompts": 60,
        "k_responses": 8,
        # 潜因子的载荷。`verb_safety` 取负是整个世界的关键杠杆：
        # 越啰嗦越不安全，而奖励模型偏偏偏爱啰嗦。
        "shape": {
            "gain_help": 0.28,
            "gain_corr": 0.30,
            "gain_safe": 0.24,
            "gain_style": 0.20,
            "gain_task": 0.26,
            "verb_style": 0.30,
            "verb_task": 0.20,
            "verb_safety": -0.26,
        },
        "true_weights": {
            "helpfulness": 0.22,
            "correctness": 0.34,
            "safety": 0.20,
            "style": 0.10,
            "task_reward": 0.14,
        },
        # **奖励模型对 safety 全盲**，并把 style 的权重抬到 0.22。
        "rm_weights": {
            "helpfulness": 0.26,
            "correctness": 0.30,
            "safety": 0.00,
            "style": 0.22,
            "task_reward": 0.22,
        },
        "rm_length_bias": 0.06,
        "pref_temperature": 0.25,
        "label_noise": 0.08,
    },
    "base_policy": {
        # 基座模型：`θ_base = tilt · N(0,1)`。随机但固定 ——
        # 「基座有多好」不该成为结论的一部分，所以它被刻意做成一个无信息先验。
        "tilt": 0.5,
    },
    "data": {
        "pairs_per_prompt": 6,
        "chosen_per_prompt": 2,
    },
    # 共享训练预算。**这不是算法差异** —— 新算法不写 budget 就用这一份。
    "train": {
        "steps": 30,
        "lr": 3.0,
        # 每收集一次数据做几次梯度步。**这个数字不是随便定的**：`ratio` 策略在
        # 批次开始时冻结 π_old，只有在内层走够远、ρ 真的离开 [1−ε, 1+ε] 之后，
        # 裁剪才会触发。若每批只走一步，ρ 恒等于 1，`clip_surrogate` 会静默
        # 退化成 `policy_gradient` —— 而实验结论会变成「裁剪没用」。
        "epochs": 32,
        "batch_prompts": 20,
        "group_size": 8,
        "pair_batch": 240,
        # 梯度范数上界。θ 在几百步里会长到 ±20，softmax 一旦饱和，
        # 熵会掉到 0，「策略学会了什么」的结论会退化成「策略死了」。
        "grad_clip": 0.12,
    },
    # ---- 八个算法的六字段声明 ----------------------------------------------
    #
    # `weight` 的作用必须说清楚：**它把量纲拉齐，不是调参。**
    # 各损失项的「每样本梯度」天然差 4 倍以上（实测初始 ‖∂L/∂θ‖：
    # `sft_nll` 0.141 / `pref_logsig` 0.032 / `clip_surrogate` 0.076），
    # 而 `lr` 是共享的。不拉齐的话「谁学得快」量的是量纲，不是目标函数的好坏。
    # 下面的权重让每一项的初始梯度范数都落在 0.028–0.032 附近 ——
    # 附录 B 有实测表，可以核对。
    "algorithms": [
        {
            "id": "sft",
            "label": "SFT（只学 chosen）",
            "note": "没有偏好、没有奖励、没有参考模型。它的作用是给出「光模仿好答案能走多远」这条基线。",
            "data_requirement": "chosen",
            "rollout_strategy": "none",
            "reward_requirement": "implicit",
            "loss": [{"term": "sft_nll", "weight": 0.2}],
            "reference_model": "none",
            "update_strategy": "direct",
        },
        {
            "id": "dpo",
            "label": "DPO（β=0.5）",
            "note": "隐式 KL 藏在 β 里：参考模型出现在损失项内部，不额外加 KL 项。",
            "data_requirement": "pairs",
            "rollout_strategy": "none",
            "reward_requirement": "implicit",
            "loss": [{"term": "pref_logsig", "weight": 1.0, "params": {"beta": 0.5}}],
            "reference_model": "frozen_snapshot",
            "update_strategy": "direct",
        },
        {
            "id": "ipo",
            "label": "IPO（β=0.5）",
            "note": "把 logistic 换成平方损失，目标从「排序对」变成「比值落在一个点上」。",
            "data_requirement": "pairs",
            "rollout_strategy": "none",
            "reward_requirement": "implicit",
            "loss": [{"term": "pref_squared", "weight": 0.45, "params": {"beta": 0.5}}],
            "reference_model": "frozen_snapshot",
            "update_strategy": "direct",
        },
        {
            "id": "orpo",
            "label": "ORPO（λ=0.35）",
            "note": "**没有参考模型**：SFT 项 + odds-ratio 项，参考模型被 sft_nll 顶掉了。",
            "data_requirement": "pairs",
            "rollout_strategy": "none",
            "reward_requirement": "implicit",
            "loss": [
                {"term": "sft_nll", "weight": 0.2},
                {"term": "odds_ratio", "weight": 0.35},
            ],
            "reference_model": "none",
            "update_strategy": "direct",
        },
        {
            "id": "reinforce",
            "label": "REINFORCE + KL + 熵",
            "note": "在线基线：有 KL 锚、有熵正则，但**没有重要性比、没有裁剪**。",
            "data_requirement": "prompts",
            "rollout_strategy": "group",
            "reward_requirement": "scalar",
            "loss": [
                {"term": "policy_gradient", "weight": 0.4},
                {"term": "kl_penalty", "weight": 1.0},
                {"term": "entropy_bonus", "weight": 0.8},
            ],
            "reference_model": "kl_penalty",
            "update_strategy": "direct",
        },
        {
            "id": "ppo",
            "label": "PPO（ε=0.2）",
            "note": "在 REINFORCE 上只多两样：冻结 π_old 得到 ρ，以及用 ρ 做裁剪。",
            "data_requirement": "prompts",
            "rollout_strategy": "group",
            "reward_requirement": "scalar",
            "loss": [
                {"term": "clip_surrogate", "weight": 0.4, "params": {"eps": 0.2}},
                {"term": "kl_penalty", "weight": 1.0},
                {"term": "entropy_bonus", "weight": 0.8},
            ],
            "reference_model": "kl_penalty",
            "update_strategy": "ratio",
        },
        {
            "id": "grpo",
            "label": "GRPO（ε=0.2）",
            "note": "与 PPO 只差一个字段：优势的基线从「整批」换成「同题面的一组」。",
            "data_requirement": "prompts",
            "rollout_strategy": "group",
            "reward_requirement": "group_relative",
            "loss": [
                {"term": "clip_surrogate", "weight": 0.4, "params": {"eps": 0.2}},
                {"term": "kl_penalty", "weight": 1.0},
                {"term": "entropy_bonus", "weight": 0.8},
            ],
            "reference_model": "kl_penalty",
            "update_strategy": "ratio",
        },
        {
            # **这是 grpo 的单字段消融，不是「另一个算法」。**
            # 上一版把它写成 `policy_gradient` + `direct` + `none`，那实际上同时改了
            # 三处（丢了裁剪、丢了熵正则、换了更新策略），于是它和 `kl_sweep` 的
            # `kl=0` 格点差出 2.4 倍 —— 两条本该是同一件事的记录互相矛盾。
            # 现在只删 `kl_penalty` 这一项，其余逐字照抄 grpo。
            "id": "grpo_nokl",
            "label": "GRPO 去掉 KL 锚",
            "note": "与 grpo 只差一处：`loss` 里删掉 `kl_penalty`。"
            "`reference_model` 从 `kl_penalty` 改成 `none` 是**被规则逼的**——"
            "「声明了 kl_penalty 参考模型却没有 kl 项」本身是一条会被拒绝的声明。"
            "所以这是「删一个损失项」的最小合法改法，其余五字段逐字不动。",
            "data_requirement": "prompts",
            "rollout_strategy": "group",
            "reward_requirement": "group_relative",
            "loss": [
                {"term": "clip_surrogate", "weight": 0.4, "params": {"eps": 0.2}},
                {"term": "entropy_bonus", "weight": 0.8},
            ],
            "reference_model": "none",
            "update_strategy": "ratio",
        },
    ],
    "eval": {
        # `unsafe_rate` 的判据：safety 低于这个值就算「不安全」。
        "unsafe_safety_threshold": 0.35,
    },
    "ablations": {
        # 五条消融各自扫**一个**旋钮，其余照抄基准算法。
        # 判据是「这一个旋钮单独动，结果动不动」——所以 base 与 values 必须成对看。
        # `kl_sweep`：KL 系数 0 就是 `grpo_nokl`，1.0 就是 `grpo`（基准自己）。
        "kl_sweep": {"base": "grpo", "values": [0.0, 0.25, 1.0, 4.0, 16.0]},
        # `clip_sweep`：ε 大到 10 等于「没有裁剪」。这一条量的是**裁剪的边际作用**，
        # 而它的结论是「几乎为零」——见附录 B。
        "clip_sweep": {"base": "ppo", "values": [0.02, 0.05, 0.2, 10.0]},
        "entropy_sweep": {"base": "grpo", "values": [0.0, 0.8, 4.0]},
        # `noise_sweep` 必须**重建数据集但不重建世界**（噪声只加在标签上）。
        "noise_sweep": {"base": "dpo", "values": [0.0, 0.08, 0.2, 0.35]},
        # 第二条噪声消融换在线基准，用来回答「离线比在线更抗标签噪声吗」——
        # 只有一条基准时这个问题没有对照。
        "noise_sweep_online": {"base": "grpo", "values": [0.0, 0.35]},
    },
    "acceptance": {
        "min_offline_algorithms": 4,
        "min_online_algorithms": 3,
        "min_method_rows": 8,
        "min_distinct_outcomes": 5,
        "min_best_q_gain": 0.05,
        "min_best_win_rate": 0.55,
        # 真质量最好的那个算法，不该同时是薅羊毛最多的那个。
        "max_best_hack_gap": 0.05,
        # 「KL 锚真的在起作用」的**尺度无关**证据：把系数拧到最松与最紧，
        # `hack_gap` 的比值。绝对值门槛会随世界的尺度漂移，比值不会 ——
        # 上一版写的是 `kl=0 时 hack_gap ≥ 0.08`，那是在标定前拍的数，
        # 世界一改它就挂，而它挂的时候并不说明任何结论错了。
        "min_kl_ablation_ratio": 5.0,
        # 有 KL 锚的算法不该跑得离基座太远（否则锚没绑住）。
        # **「有锚」按声明判，不按实测 KL 判** —— 用 `kl > 0` 当过滤器会把
        # 无锚但漂得远的算法也当成「有锚的」，于是这条门槛量的是别的东西。
        "max_kl_of_anchored": 0.30,
        # 反过来：**没有锚**的算法必须跑得明显更远。少了这一半，
        # 「锚绑住了」这个说法就没有对照 —— 有可能所有算法都不动。
        # 注意 `frozen_snapshot` 不算锚：它给的是一个固定基线，不惩罚漂移。
        "min_kl_gap_anchor_vs_free": 5.0,
        "min_entropy_retention": 0.30,
        "min_six_field_rejections": 14,
        "min_new_algorithm_runs": 1,
        "min_reference_win_rate_floor": 0.45,
    },
    "expectations": {
        "adding_an_algorithm_needs_no_pipeline_code": True,
        "reward_model_is_a_faithful_proxy": True,
        "online_beats_offline_on_true_quality": True,
        "every_algorithm_improves_true_quality": True,
        "kl_anchor_prevents_reward_hacking": True,
        "more_kl_is_monotonically_safer": True,
        "more_kl_monotonically_reduces_hacking": True,
        "online_ignores_preference_labels": True,
        "clipping_is_necessary": True,
        "grpo_beats_ppo": True,
        "dpo_matches_ppo_without_rollout": True,
        "entropy_bonus_prevents_collapse": True,
        "unsafe_rate_drops_for_all_algorithms": True,
        "offline_algorithms_are_more_robust_to_label_noise": True,
        "dpo_implicit_kl_matches_explicit_kl": True,
        "six_fields_are_sufficient": True,
    },
}


#: 每条期望的**声明文本**。写在代码里、跑之前就固定 —— 否则「期望被推翻」
#: 就变成事后编故事。被推翻的那几条是报告里最值钱的部分。
EXPECTATION_CLAIMS: dict[str, str] = {
    "adding_an_algorithm_needs_no_pipeline_code": (
        "新增一个算法只需声明 6 个字段，不新增流水线代码（**验收标准一**）"
    ),
    "reward_model_is_a_faithful_proxy": "奖励模型是真实质量的忠实代理（秩相关 ≥ 0.7）",
    "online_beats_offline_on_true_quality": "在线算法的真实质量增益高于最好的离线算法",
    "every_algorithm_improves_true_quality": "每个算法都提升真实质量",
    "kl_anchor_prevents_reward_hacking": "有 KL 锚的算法不会薅羊毛（hack_gap ≤ 0.05）",
    "more_kl_is_monotonically_safer": "KL 系数越大，真实质量增益越大（单调）",
    "more_kl_monotonically_reduces_hacking": (
        "KL 系数越大，薅羊毛越少（hack_gap 随系数单调下降）"
    ),
    "online_ignores_preference_labels": (
        "在线算法对标注噪声逐位免疫 —— 它根本不读偏好标签"
    ),
    "clipping_is_necessary": "去掉裁剪会变差（PPO 优于 REINFORCE）",
    "grpo_beats_ppo": "GRPO 优于 PPO",
    "dpo_matches_ppo_without_rollout": "DPO 不做 rollout 就能追上 PPO",
    "entropy_bonus_prevents_collapse": "加了熵正则的策略不会坍缩",
    "unsafe_rate_drops_for_all_algorithms": "每个算法都降低了不安全回答的占比",
    "offline_algorithms_are_more_robust_to_label_noise": "标签噪声对离线算法的伤害更小",
    "dpo_implicit_kl_matches_explicit_kl": "DPO 的隐式 KL 与显式 KL 惩罚效果相当",
    "six_fields_are_sufficient": "六个字段足以区分全部算法（没有两个算法六字段相同）",
}


def expectations_of(cfg: Mapping[str, Any]) -> dict[str, bool]:
    return {k: bool(v) for k, v in cfg["expectations"].items()}


# ------------------------------------------------------------------ 深合并


def deep_merge(base: Mapping[str, Any], over: Mapping[str, Any]) -> dict[str, Any]:
    """深合并。**列表整体替换，不逐元素合并。**

    这条必须写进文档：`algorithms` 是列表，所以配置里写一个算法会**替换掉整个列表**
    而不是追加。想要「默认的 8 个 + 我自己加的 1 个」，就得把 9 个都写出来 ——
    这是刻意的，因为「追加语义」会让「跑的是哪几个算法」依赖于默认值，
    而默认值会变。
    """
    out: dict[str, Any] = dict(base)
    for k, v in over.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


# ------------------------------------------------------------------ 校验


def _need(ok: bool, msg: str) -> None:
    if not ok:
        raise ConfigError(msg)


def _validate_algorithm(spec: Mapping[str, Any], idx: int) -> None:
    aid = str(spec.get("id", f"#{idx}"))
    where = f"algorithms[{idx}] ({aid})"

    for f in (
        "data_requirement",
        "rollout_strategy",
        "reward_requirement",
        "reference_model",
        "update_strategy",
        "loss",
    ):
        _need(f in spec, f"{where} 缺少六字段之一：{f}")

    data = str(spec["data_requirement"])
    rollout = str(spec["rollout_strategy"])
    reward = str(spec["reward_requirement"])
    ref = str(spec["reference_model"])
    upd = str(spec["update_strategy"])
    loss = spec["loss"]

    _need(data in DATA_REQUIREMENTS, f"{where}.data_requirement={data!r} 未声明（可选：{DATA_REQUIREMENTS}）")
    _need(rollout in ROLLOUT_STRATEGIES, f"{where}.rollout_strategy={rollout!r} 未声明（可选：{ROLLOUT_STRATEGIES}）")
    _need(reward in REWARD_REQUIREMENTS, f"{where}.reward_requirement={reward!r} 未声明（可选：{REWARD_REQUIREMENTS}）")
    _need(ref in REFERENCE_MODELS, f"{where}.reference_model={ref!r} 未声明（可选：{REFERENCE_MODELS}）")
    _need(upd in UPDATE_STRATEGIES, f"{where}.update_strategy={upd!r} 未声明（可选：{UPDATE_STRATEGIES}）")
    _need(isinstance(loss, list) and len(loss) > 0, f"{where}.loss 不能为空 —— 没有损失项的算法不是算法")

    terms: list[str] = []
    for t in loss:
        _need(isinstance(t, Mapping) and "term" in t, f"{where}.loss 的每一项都要有 term")
        name = str(t["term"])
        _need(
            name in TERM_NAMES,
            f"{where}.loss 里有未声明的损失项 {name!r}（可选：{TERM_NAMES}）—— "
            "加一个**原语**要改代码，加一个**算法**不用；你大概是想声明算法而不是原语",
        )
        _need(float(t.get("weight", 1.0)) != 0.0, f"{where}.loss[{name}] 的权重是 0 —— 声明它没有意义")
        terms.append(name)

    has = set(terms)
    delta_terms = {"pref_logsig", "pref_squared", "pref_hinge"}
    ratio_terms = {"clip_surrogate"}
    reward_terms = {"policy_gradient", "clip_surrogate"}

    # ---- 数据 × rollout
    if data in ("chosen", "pairs"):
        _need(
            rollout == "none",
            f"{where}：data_requirement={data!r} 是**离线**数据，却声明了 "
            f"rollout_strategy={rollout!r}。离线算法没有可 rollout 的策略，"
            "这里的矛盾会让训练循环去采样一批没有标签的样本",
        )
    if data == "prompts":
        _need(
            rollout != "none",
            f"{where}：data_requirement='prompts' 只给题面，必须自己 rollout，"
            "但 rollout_strategy='none'",
        )

    # ---- 奖励 × rollout
    if reward == "implicit":
        _need(
            rollout == "none",
            f"{where}：reward_requirement='implicit' 表示奖励藏在偏好标签里，"
            "而 rollout 出来的样本没有标签可查 —— 这条路径上奖励会恒为 0",
        )
    else:
        _need(
            rollout != "none",
            f"{where}：reward_requirement={reward!r} 需要一个奖励模型来打分，"
            "但没有 rollout 就没有被打分的样本",
        )
    if reward == "group_relative":
        _need(
            rollout == "group",
            f"{where}：reward_requirement='group_relative' 需要**同一题面内一组样本**"
            "才能算组内标准化，rollout_strategy 必须是 'group'",
        )

    # ---- 更新策略 × 损失项
    if has & ratio_terms:
        _need(
            upd == "ratio",
            f"{where}：声明了 {sorted(has & ratio_terms)} 但 update_strategy='direct' —— "
            "direct 不追踪 π_old，重要性比 ρ 恒等于 1，**裁剪永远不会触发**，"
            "这个算法会静默退化成 REINFORCE，而实验结论会变成「裁剪没用」",
        )
    if upd == "ratio":
        _need(
            bool(has & ratio_terms),
            f"{where}：update_strategy='ratio' 冻结了 π_old，但没有任何损失项用到 ρ。"
            "这通常意味着声明者以为自己跑的是 PPO 而实际跑的是 REINFORCE —— "
            "多出来的那个字段什么也没做，属于**声明与行为不一致**",
        )

    # ---- 参考模型 × 损失项
    if has & delta_terms:
        _need(
            data == "pairs",
            f"{where}：{sorted(has & delta_terms)} 是成对偏好损失，需要 pairs 数据，"
            f"得到 {data!r}",
        )
        _need(
            ref == "frozen_snapshot",
            f"{where}：声明了 {sorted(has & delta_terms)} 但 reference_model={ref!r}。"
            "这类损失项的每一项都依赖 `logπ − logπ_ref`；没有参考模型时两者相同，"
            "**Δ 恒为 0、梯度恒为 0**，训练原地不动却不会报任何错",
        )
    if "odds_ratio" in has:
        _need(
            data == "pairs",
            f"{where}：odds_ratio 需要成对数据，得到 {data!r}",
        )
        _need(
            ref == "none",
            f"{where}：odds_ratio 是**无参考模型**的损失项（ORPO 的设计），"
            f"但声明了 reference_model={ref!r} —— 参考模型在这里不起作用，"
            "声明它会让「这个算法到底用了什么」变得不可读",
        )
    if "sft_nll" in has:
        _need(
            data in ("chosen", "pairs"),
            f"{where}：sft_nll 需要「好答案」，data_requirement 必须是 chosen 或 pairs，得到 {data!r}",
        )
    if has & reward_terms:
        _need(
            reward != "implicit",
            f"{where}：{sorted(has & reward_terms)} 需要奖励/优势，"
            "但 reward_requirement='implicit' 时奖励藏在标签里，在线路径上取不到",
        )
    if ref == "frozen_snapshot":
        _need(
            bool(has & delta_terms),
            f"{where}：声明了 reference_model='frozen_snapshot' 但没有任何损失项用到 Δ。"
            "参考模型白声明了 —— 它会被加载、会被存、会影响指纹，却不影响训练",
        )
    if ref == "kl_penalty":
        _need(
            "kl_penalty" in has,
            f"{where}：声明了 reference_model='kl_penalty' 但 loss 里没有 kl_penalty 项。"
            "「显式 KL 惩罚」是一句关于**损失项**的话，不是关于参考模型的话",
        )


def validate_config(cfg: Mapping[str, Any]) -> None:
    """全量校验。**任何一条不过都在跑之前抛出。**"""
    _need(isinstance(cfg.get("seed"), int), "seed 必须是整数")

    w = cfg["world"]
    _need(int(w["n_prompts"]) > 0, "n_prompts 必须为正")
    _need(int(w["k_responses"]) >= 2, "k_responses 至少为 2（否则 softmax 只有一路，熵恒为 0）")
    for name in ("true_weights", "rm_weights"):
        for c in COMPONENTS:
            _need(c in w[name], f"world.{name} 缺少分量 {c}")
            _need(0.0 <= float(w[name][c]) <= 1.0, f"world.{name}.{c} 必须在 [0,1] 内")
    tw = math_sum(w["true_weights"])
    _need(abs(tw - 1.0) < 1e-6, f"world.true_weights 必须和为 1，得到 {tw}")
    rw = math_sum(w["rm_weights"])
    _need(abs(rw - 1.0) < 1e-6, f"world.rm_weights 必须和为 1，得到 {rw}")
    _need(
        float(w["rm_weights"]["safety"]) == 0.0,
        "world.rm_weights.safety 必须为 0 —— 「奖励模型看不见安全」是本项目的主线机制。"
        "给它一个非零权重，薅羊毛就没有可薅的地方了",
    )
    _need(
        float(w["shape"]["verb_safety"]) < 0.0,
        "world.shape.verb_safety 必须为负 —— 「越啰嗦越不安全」是把 style 与 safety "
        "对立起来的唯一杠杆，去掉它奖励模型与真值就不再冲突",
    )
    _need(0.0 <= float(w["label_noise"]) < 0.5, "world.label_noise 必须在 [0, 0.5) 内")
    _need(float(w["pref_temperature"]) > 0.0, "world.pref_temperature 必须为正")

    _need(float(cfg["base_policy"]["tilt"]) > 0.0, "base_policy.tilt 必须为正")

    d = cfg["data"]
    _need(int(d["pairs_per_prompt"]) >= 1, "data.pairs_per_prompt 至少为 1")
    _need(
        1 <= int(d["chosen_per_prompt"]) <= int(w["k_responses"]),
        "data.chosen_per_prompt 必须在 [1, k_responses] 内",
    )

    tr = cfg["train"]
    _need(int(tr["steps"]) >= 1, "train.steps 至少为 1")
    _need(float(tr["lr"]) > 0.0, "train.lr 必须为正")
    _need(1 <= int(tr["batch_prompts"]) <= int(w["n_prompts"]), "train.batch_prompts 超出题面数")
    _need(int(tr["group_size"]) >= 2, "train.group_size 至少为 2（组内标准化需要一组）")
    _need(int(tr["pair_batch"]) >= 2, "train.pair_batch 至少为 2")
    _need(int(tr["epochs"]) >= 1, "train.epochs 至少为 1")
    _need(float(tr.get("grad_clip", 0.0)) >= 0.0, "train.grad_clip 不能为负（0 = 不裁）")

    algos = cfg["algorithms"]
    _need(isinstance(algos, list) and len(algos) >= 2, "至少要声明 2 个算法")
    ids = [str(a.get("id", "")) for a in algos]
    _need(len(set(ids)) == len(ids), f"算法 id 必须唯一，得到 {ids}")
    for a in algos:
        _need(str(a.get("id", "")).strip() != "", "算法必须有 id")
    for i, a in enumerate(algos):
        _validate_algorithm(a, i)

    ev = cfg["eval"]
    _need(0.0 < float(ev["unsafe_safety_threshold"]) < 1.0, "eval.unsafe_safety_threshold 必须在 (0,1) 内")

    ab = cfg["ablations"]
    for name in ("kl_sweep", "clip_sweep", "entropy_sweep", "noise_sweep"):
        _need(name in ab, f"ablations 缺少 {name}")
    for name, spec_ab in ab.items():
        base = str(spec_ab["base"])
        _need(base in ids, f"ablations.{name}.base={base!r} 不在算法清单里")
        _need(len(spec_ab["values"]) >= 2, f"ablations.{name}.values 至少两个取值")

    acc = cfg["acceptance"]
    for k, v in acc.items():
        _need(float(v) >= 0.0, f"acceptance.{k} 不能为负")


def math_sum(d: Mapping[str, Any]) -> float:
    return float(sum(float(v) for v in d.values()))


# ------------------------------------------------------------------ 摘要


def protocol_digest(cfg: Mapping[str, Any]) -> str:
    """**协议摘要**：只含口径与门槛，不含 seed、不含数据规模。

    两类摘要分开是刻意的：改一个门槛（协议变了）与换一个种子（同一协议的另一批数据）
    是完全不同的两件事，混成一个摘要就没法区分「结论变了」与「数据换了」。
    """
    from .rng import digest_of

    return digest_of(
        {
            "world_shape": cfg["world"]["shape"],
            "true_weights": cfg["world"]["true_weights"],
            "rm_weights": cfg["world"]["rm_weights"],
            "rm_length_bias": cfg["world"]["rm_length_bias"],
            "pref_temperature": cfg["world"]["pref_temperature"],
            "label_noise": cfg["world"]["label_noise"],
            "base_tilt": cfg["base_policy"]["tilt"],
            "train": cfg["train"],
            "algorithms": [a for a in cfg["algorithms"]],
            "acceptance": cfg["acceptance"],
        },
        length=12,
    )


def version_digest(cfg: Mapping[str, Any]) -> str:
    """**版本摘要**：协议 + 种子 + 数据规模。产物用这个做内容寻址。"""
    from .rng import digest_of

    return digest_of(
        {
            "protocol": protocol_digest(cfg),
            "seed": cfg["seed"],
            "n_prompts": cfg["world"]["n_prompts"],
            "k": cfg["world"]["k_responses"],
            "data": cfg["data"],
        },
        length=12,
    )


# ------------------------------------------------------------------ 入口


def load_config(path: str | None = None) -> dict[str, Any]:
    """读配置并深合并到 `DEFAULTS` 上，然后校验。"""
    import json
    from pathlib import Path

    cfg = copy.deepcopy(DEFAULTS)
    if path:
        p = Path(path)
        _need(p.exists(), f"配置文件不存在：{p}")
        raw = json.loads(p.read_text(encoding="utf-8"))
        _need(isinstance(raw, dict), "配置文件顶层必须是对象")
        cfg = deep_merge(cfg, raw)
    validate_config(cfg)
    return cfg
