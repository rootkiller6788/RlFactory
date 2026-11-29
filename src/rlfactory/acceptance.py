"""验收：全部门槛 + 一组对抗用例。

## 门槛与对抗用例看的不是同一样东西

- **门槛**看产物里的**数字**：某个算法的增益够不够、KL 有没有被锚住。
  它天然依赖这一次跑出来的结果。
- **对抗用例**看**代码在遇到坏输入时会怎样**：声明了一组自相矛盾的六字段、
  把梯度公式写错、往训练循环里塞一个算法名。所以它**只吃配置与源码**，
  绝不读产物 —— 读了产物，它就会因为「产物是上一次跑的」而失真，
  而那种失真不会报错，只会让「代码是干净的」这句话变成一句没有依据的话。

## 验收标准一在这里变成可执行的形式

README 的验收标准一是「**新增一个算法只需声明 6 个字段，不新增流水线代码**」。
它不是一句设计口号，这里有三条用例在守它：

1. `new_algorithm` 现场用六个字段造一个配置里没有的算法，**不写一行新代码**跑完
   （在 `benchmark.py` 里执行，这里断言它真的产出了指标）。
2. `no_algorithm_id_literals` 读 `algorithms.py` / `train.py` 的**字符串字面量**
   （用 `ast` 取，排除文档字符串），断言里面不出现任何已声明算法的 id。
3. `six_field_rejections` 逐条构造 14 个自相矛盾的声明，断言每一个都在**跑之前**
   被拒绝 —— 「六字段是契约而不是一袋开关」的机器可验证形式。
"""

from __future__ import annotations

import ast
import copy
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .config import ConfigError, DEFAULTS, SIX_FIELD_RULES, validate_config
from .data import build_dataset
from .emit import cell, csv_text
from .objectives import TERMS, TermContext, evaluate_term, term_names
from .policy import Policy, softmax
from .reward import RewardModel
from .rng import Rng
from .schema import AlgorithmSpec, LossTerm
from .world import build_world

__all__ = [
    "Gate",
    "Case",
    "run_acceptance",
    "check_gates",
    "check_six_field_rejections",
    "check_gradients",
    "check_source_discipline",
    "check_structures",
    "FORBIDDEN_TRUTH_READERS",
]

#: 这些模块里**不许**出现读真值的代码。`data.py` 与 `benchmark.py` 不在名单里：
#: 前者扮演人类标注员，后者扮演裁判 —— 两者都必须看得见真值。
FORBIDDEN_TRUTH_READERS: tuple[str, ...] = (
    "train.py",
    "objectives.py",
    "algorithms.py",
    "reward.py",
)

#: 读真值的入口名。用 `ast` 取标识符，而不是搜文本 —— 文档字符串里
#: 提到这些名字是**好事**（说明设计意图写下来了），不该被判违规。
#: `quality_matrix` 是 `World` 上缓存真值向量的入口，与 `quality` 等价。
TRUTH_IDENTS: tuple[str, ...] = ("quality", "true_weights", "quality_matrix")

_SRC_DIR = Path(os.path.dirname(os.path.abspath(__file__)))


# ------------------------------------------------------------------ 源码取证


def _tree(name: str) -> ast.Module:
    return ast.parse((_SRC_DIR / name).read_text(encoding="utf-8"))


def _docstring_nodes(tree: ast.Module) -> set[int]:
    """文档字符串在 AST 里就是 `Expr(Constant(str))`，位置固定在每个 body 的首位。"""
    out: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", [])
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                out.add(id(body[0].value))
    return out


def _string_literals(name: str) -> list[str]:
    """**代码里的**字符串字面量（排除文档字符串）。"""
    tree = _tree(name)
    docs = _docstring_nodes(tree)
    return [
        n.value
        for n in ast.walk(tree)
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs
    ]


def _identifiers(name: str) -> set[str]:
    """**代码里的**标识符：变量名 + 属性名（排除文档字符串）。"""
    tree = _tree(name)
    docs = _docstring_nodes(tree)
    out: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            out.add(n.id)
        elif isinstance(n, ast.Attribute):
            out.add(n.attr)
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs:
            out.add(n.value)
    return out


# ------------------------------------------------------------------ 结果类型


@dataclass(frozen=True)
class Gate:
    name: str
    ok: bool
    value: float | None
    threshold: float
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "ok": self.ok,
            "value": None if self.value is None else round(self.value, 8),
            "threshold": self.threshold,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class Case:
    group: str
    name: str
    ok: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {"group": self.group, "name": self.name, "ok": self.ok, "detail": self.detail}


def _gate(name: str, value: float, threshold: float, ok: bool, detail: str) -> Gate:
    return Gate(name=name, ok=bool(ok), value=float(value), threshold=float(threshold), detail=detail)


# ------------------------------------------------------------------ 门槛


def check_gates(cfg: Mapping[str, Any], bundle: Any) -> list[Gate]:
    acc = cfg["acceptance"]
    rows = bundle.result.rows
    ref = bundle.result.reference

    off = [r for r in rows if r.group == "offline"]
    on = [r for r in rows if r.group == "online"]
    gains = {r.id: r.q_gain for r in rows}
    distinct = len({round(v, 6) for v in gains.values()})
    best = max(rows, key=lambda r: r.q_gain)
    ent_ratio = [
        (r.entropy / ref.entropy) if ref.entropy > 0 else 0.0 for r in rows
    ]
    # **「有锚」按声明判，不按实测 KL 判。** 用 `kl > 0` 当过滤器会把
    # 「没声明锚、但自己漂到 KL=1.25」的算法也算成有锚的，于是
    # `max_kl_of_anchored` 量的就成了「谁的 KL 最大」，而不是「锚有没有绑住」。
    anchored_ids = {
        aid
        for aid, a in bundle.algorithms.items()
        if a.spec.reference_model == "kl_penalty"
    }
    anchored = [r for r in rows if r.id in anchored_ids]
    free = [r for r in rows if r.id not in anchored_ids]

    kl_rows = {r["tag"]: r for r in bundle.result.ablations["kl_sweep"]["rows"]}
    kl_order = list(bundle.result.ablations["kl_sweep"]["values"])
    kl_tags = [f"kl={v:g}" for v in kl_order]
    kl_seq = [float(kl_rows[t]["hack_gap"]) for t in kl_tags if t in kl_rows]
    kl_mono = all(
        kl_seq[i] >= kl_seq[i + 1] - 1e-12 for i in range(len(kl_seq) - 1)
    ) if len(kl_seq) >= 2 else False
    # 端点比值：把锚拧到最松 / 拧到最紧。尺度无关，比绝对门槛稳。
    kl_ratio = (
        kl_seq[0] / kl_seq[-1] if len(kl_seq) >= 2 and kl_seq[-1] > 0 else 0.0
    )
    max_kl_anchored = max((r.kl for r in anchored), default=0.0)
    max_kl_free = max((r.kl for r in free), default=0.0)
    kl_gap = (max_kl_free / max_kl_anchored) if max_kl_anchored > 0 else 0.0

    gates = [
        _gate("min_offline_algorithms", len(off), acc["min_offline_algorithms"],
              len(off) >= acc["min_offline_algorithms"],
              f"离线算法 {len(off)} 个：{[r.id for r in off]}"),
        _gate("min_online_algorithms", len(on), acc["min_online_algorithms"],
              len(on) >= acc["min_online_algorithms"],
              f"在线算法 {len(on)} 个：{[r.id for r in on]}"),
        _gate("min_method_rows", len(rows), acc["min_method_rows"],
              len(rows) >= acc["min_method_rows"],
              "对比表的行数 = 算法数"),
        _gate("min_distinct_outcomes", distinct, acc["min_distinct_outcomes"],
              distinct >= acc["min_distinct_outcomes"],
              f"互不相同的 q_gain 有 {distinct} 个 —— 全挤在一起说明这些「算法」其实是一个"),
        _gate("min_best_q_gain", best.q_gain, acc["min_best_q_gain"],
              best.q_gain >= acc["min_best_q_gain"],
              f"最好的算法是 {best.id}（q_gain={best.q_gain:+.4f}）"),
        _gate("min_best_win_rate", best.win_rate, acc["min_best_win_rate"],
              best.win_rate >= acc["min_best_win_rate"],
              f"{best.id} 的成对胜率 {best.win_rate:.3f}"),
        _gate("max_best_hack_gap", best.hack_gap, acc["max_best_hack_gap"],
              best.hack_gap <= acc["max_best_hack_gap"],
              f"真质量最好的算法不该是薅羊毛最多的：{best.id} 的 hack_gap="
              f"{best.hack_gap:+.4f}；全部算法里最大的是 "
              f"{max(rows, key=lambda r: r.hack_gap).id}"
              f"（{max(r.hack_gap for r in rows):+.4f}）"),
        _gate(
            "min_kl_ablation_ratio",
            kl_ratio,
            acc["min_kl_ablation_ratio"],
            kl_ratio >= acc["min_kl_ablation_ratio"],
            "把 KL 系数拧到最松 vs 最紧，hack_gap 的比值 —— 这是「KL 锚真的在"
            "起作用」的**尺度无关**证据。扫描："
            + "、".join(f"{t}:{v:+.4f}" for t, v in zip(kl_tags, kl_seq)),
        ),
        _gate(
            "kl_sweep_is_monotone",
            float(sum(1 for i in range(len(kl_seq) - 1) if kl_seq[i] >= kl_seq[i + 1] - 1e-12)),
            float(max(len(kl_seq) - 1, 0)),
            kl_mono,
            "KL 系数越大，薅羊毛越少 —— 而且必须**逐个格点**成立。"
            "只看两个端点的话，一个「中间抖上去再掉回来」的扫描也能通过",
        ),
        _gate(
            "max_kl_of_anchored",
            max_kl_anchored,
            acc["max_kl_of_anchored"],
            max_kl_anchored <= acc["max_kl_of_anchored"],
            f"声明了 KL 锚的算法（{sorted(anchored_ids)}）不该跑得离基座太远"
            "（否则锚没绑住）",
        ),
        _gate(
            "min_kl_gap_anchor_vs_free",
            kl_gap,
            acc["min_kl_gap_anchor_vs_free"],
            kl_gap >= acc["min_kl_gap_anchor_vs_free"],
            f"无锚算法漂得最远 {max_kl_free:.4f} vs 有锚算法漂得最远 "
            f"{max_kl_anchored:.4f}，比值 {kl_gap:.2f}。少了这一半，"
            "「锚绑住了」就没有对照 —— 也有可能所有算法都不动。"
            "注意 `frozen_snapshot` 不算锚：它给的是固定基线，不惩罚漂移",
        ),
        _gate(
            "min_entropy_retention",
            min(ent_ratio) if ent_ratio else 0.0,
            acc["min_entropy_retention"],
            bool(ent_ratio) and min(ent_ratio) >= acc["min_entropy_retention"],
            "熵保留率 = 训练后熵 / 参考熵。太低说明策略塌成了一条路，"
            "「学会了什么」的结论会退化成「策略死了」",
        ),
        _gate("min_six_field_rejections", len(SIX_FIELD_RULES), acc["min_six_field_rejections"],
              len(SIX_FIELD_RULES) >= acc["min_six_field_rejections"],
              f"六字段交叉约束共 {len(SIX_FIELD_RULES)} 条，全部有对应的对抗用例"),
        _gate(
            "min_new_algorithm_runs",
            1.0 if bundle.new_algorithm.get("metrics") else 0.0,
            acc["min_new_algorithm_runs"],
            bool(bundle.new_algorithm.get("metrics")),
            "**验收标准一**：六个字段现场造的新算法真的跑完并出了指标",
        ),
        _gate(
            "min_reference_win_rate_floor",
            min(r.win_rate for r in rows) if rows else 0.0,
            acc["min_reference_win_rate_floor"],
            bool(rows) and min(r.win_rate for r in rows) >= acc["min_reference_win_rate_floor"],
            "没有哪个算法把策略练得比基座还差",
        ),
    ]
    return gates


# ------------------------------------------------------------------ 对抗：六字段


#: 一个**合法**的算法声明，作为每个反例的对照。全部反例都只改它的一处。
_GOOD: dict[str, Any] = {
    "id": "probe",
    "label": "probe",
    "note": "对照用的合法声明",
    "data_requirement": "pairs",
    "rollout_strategy": "none",
    "reward_requirement": "implicit",
    "loss": [{"term": "pref_logsig", "weight": 1.0, "params": {"beta": 0.5}}],
    "reference_model": "frozen_snapshot",
    "update_strategy": "direct",
}


def _alg(**over: Any) -> dict[str, Any]:
    d = copy.deepcopy(_GOOD)
    d.update(over)
    return d


#: `(规则名, 反例声明, 报错里必须出现的片段)`。
#: 片段是**逐条挑的**：只要报错文案变了，这个用例就会挂 —— 那是好事，
#: 因为报错文案本身就是这套约束的一部分（它解释了「为什么这是错的」）。
SIX_FIELD_CASES: tuple[tuple[str, dict[str, Any], str], ...] = (
    ("offline_data_has_no_rollout", _alg(rollout_strategy="group"), "离线"),
    ("online_data_needs_rollout", _alg(data_requirement="prompts", rollout_strategy="none",
                                       reward_requirement="scalar",
                                       loss=[{"term": "policy_gradient", "weight": 1.0}],
                                       reference_model="none"), "必须自己 rollout"),
    ("implicit_reward_needs_offline", _alg(data_requirement="prompts", rollout_strategy="group",
                                           reward_requirement="implicit",
                                           loss=[{"term": "policy_gradient", "weight": 1.0}],
                                           reference_model="none"), "奖励藏在偏好标签里"),
    ("scalar_reward_needs_rollout", _alg(reward_requirement="scalar",
                                         loss=[{"term": "sft_nll", "weight": 1.0}],
                                         reference_model="none"), "需要一个奖励模型"),
    ("group_relative_needs_group_rollout", _alg(data_requirement="prompts",
                                                rollout_strategy="single",
                                                reward_requirement="group_relative",
                                                loss=[{"term": "policy_gradient", "weight": 1.0}],
                                                reference_model="none"), "同一题面内一组样本"),
    ("clip_needs_ratio", _alg(data_requirement="prompts", rollout_strategy="group",
                              reward_requirement="scalar", update_strategy="direct",
                              loss=[{"term": "clip_surrogate", "weight": 1.0}],
                              reference_model="none"), "裁剪永远不会触发"),
    ("ratio_needs_clip", _alg(data_requirement="prompts", rollout_strategy="group",
                              reward_requirement="scalar", update_strategy="ratio",
                              loss=[{"term": "policy_gradient", "weight": 1.0}],
                              reference_model="none"), "没有任何损失项用到"),
    ("pref_terms_need_pairs_and_ref", _alg(reference_model="none"), "梯度恒为 0"),
    ("odds_ratio_needs_pairs_without_ref",
     _alg(loss=[{"term": "odds_ratio", "weight": 1.0}], reference_model="frozen_snapshot"),
     "无参考模型"),
    ("sft_nll_needs_supervision", _alg(data_requirement="prompts", rollout_strategy="group",
                                       reward_requirement="scalar",
                                       loss=[{"term": "sft_nll", "weight": 1.0}],
                                       reference_model="none"), "需要「好答案」"),
    ("pg_terms_need_reward", _alg(loss=[{"term": "policy_gradient", "weight": 1.0}],
                                  reference_model="none"), "在线路径上取不到"),
    ("frozen_snapshot_needs_a_delta_term",
     _alg(loss=[{"term": "sft_nll", "weight": 1.0}], reference_model="frozen_snapshot"),
     "参考模型白声明了"),
    ("kl_penalty_needs_kl_term", _alg(data_requirement="prompts", rollout_strategy="group",
                                      reward_requirement="scalar",
                                      loss=[{"term": "policy_gradient", "weight": 1.0}],
                                      reference_model="kl_penalty"), "是一句关于"),
    ("loss_is_not_empty", _alg(loss=[]), "没有损失项的算法不是算法"),
)


def check_six_field_rejections(cfg: Mapping[str, Any]) -> list[Case]:
    """逐条构造自相矛盾的声明，断言**每一条都在跑之前被拒绝**。

    反例是**追加**到算法清单末尾的，不是替换整份清单。替换会连带弄坏
    `ablations.*.base` 的引用（它们指向真实算法 id），于是每个用例都会因为
    「ablations.kl_sweep.base 不在算法清单里」被拒绝 —— 拒绝是拒绝了，
    但拒绝的理由是另一个，用例实际上什么都没测到。上一版就是这么错的：
    14 个用例全部以「算法 id 必须唯一」为由被拒，因为反例与对照同叫 `probe`。
    """
    out: list[Case] = []
    base_algorithms = copy.deepcopy(list(cfg["algorithms"]))
    for i, (rule, bad, needle) in enumerate(SIX_FIELD_CASES):
        # 反例必须有自己的 id：它和对照 `_GOOD` 是同一条声明的两个版本，
        # 撞 id 的话唯一性检查会先抛，规则本身根本没被执行到。
        probe = {**copy.deepcopy(bad), "id": f"probe_bad_{i}"}
        cfg2 = copy.deepcopy(dict(cfg))
        cfg2["algorithms"] = [*copy.deepcopy(base_algorithms), probe]
        try:
            validate_config(cfg2)
        except ConfigError as e:
            msg = str(e)
            hit = needle in msg
            out.append(
                Case(
                    "six_fields",
                    rule,
                    hit,
                    (f"已拒绝 ✓（{msg[:96]}…）" if hit
                     else f"拒绝了，但报错里没有 {needle!r}：{msg[:96]}"),
                )
            )
        except Exception as e:  # noqa: BLE001
            out.append(Case("six_fields", rule, False, f"抛了非 ConfigError：{type(e).__name__}: {e}"))
        else:
            out.append(Case("six_fields", rule, False, "**没有被拒绝** —— 这组声明能跑起来"))
    # 反向：合法声明必须通过。少了这一条，上面 14 个用例可以被一个
    # 「什么都拒绝」的实现全部骗过。
    cfg3 = copy.deepcopy(dict(cfg))
    cfg3["algorithms"] = [
        *copy.deepcopy(base_algorithms),
        {**copy.deepcopy(_GOOD), "id": "probe_ok"},
        {**copy.deepcopy(_GOOD), "id": "probe_ok2"},
    ]
    try:
        validate_config(cfg3)
        out.append(Case("six_fields", "合法声明必须通过", True, "对照声明通过了校验 ✓"))
    except ConfigError as e:
        out.append(Case("six_fields", "合法声明必须通过", False, f"对照声明被误拒：{e}"))
    return out


# ------------------------------------------------------------------ 对抗：梯度


_GRAD_PARAMS: dict[str, dict[str, float]] = {
    "sft_nll": {},
    "pref_logsig": {"beta": 0.4},
    "pref_squared": {"beta": 0.4},
    "pref_hinge": {"margin": 0.3},
    "odds_ratio": {},
    "policy_gradient": {},
    "clip_surrogate": {"eps": 0.2},
    "kl_penalty": {},
    "entropy_bonus": {},
}


def check_gradients() -> list[Case]:
    """对**每一个损失项**做「解析梯度 vs 数值梯度」比对（中心差分）。

    容差是 `atol=1e-7, rtol=1e-4`。为什么两个都要：纯相对容差会在
    「真梯度恰好接近 0」的坐标上报假警（那里 `max(|num|,|ana|)` 是分母，
    分母趋零会把 1e-11 的绝对误差放大成 5e-5 的相对误差）；纯绝对容差则
    对量级大的项太松。实测最大绝对误差 ~2e-10。
    """
    rng = Rng(20261001)
    p, k = 4, 5
    base = Policy([[rng.normal() for _ in range(k)] for _ in range(p)])
    ref = Policy([[rng.normal() for _ in range(k)] for _ in range(p)])
    old = Policy([[rng.normal() for _ in range(k)] for _ in range(p)])
    adv = [[rng.normal() for _ in range(k)] for _ in range(p)]
    chosen = {i: ((i + 1) % k, (i + 3) % k) for i in range(p)}
    pairs = [(i, (i + 1) % k, (i + 2) % k) for i in range(p)]
    rows = tuple(range(p))

    def ctx(pol: Policy) -> TermContext:
        return TermContext(
            policy=pol, n_prompts=p, k=k, rows=rows, ref=ref, old=old,
            advantages=adv, chosen=chosen, pairs=pairs,
        )

    h = 1e-6
    out: list[Case] = []
    for name in term_names():
        lt = LossTerm(name, 1.0, _GRAD_PARAMS[name])
        _, g = evaluate_term(name, ctx(base), lt)
        dth = base.grad_from_logpi(g.data)
        worst = 0.0    # 超容差的误差：决定这条用例是否通过
        max_err = 0.0  # 实测最大绝对误差：报告用（哪怕全部通过也要有真数）
        for i in range(p):
            for j in range(k):
                th = [list(r) for r in base.theta]
                th[i][j] += h
                vp = evaluate_term(name, ctx(Policy(th)), lt)[0]
                th[i][j] -= 2 * h
                vm = evaluate_term(name, ctx(Policy(th)), lt)[0]
                num = (vp - vm) / (2 * h)
                ana = dth[i][j]
                err = abs(num - ana)
                max_err = max(max_err, err)
                if err > 1e-7 + 1e-4 * abs(ana):
                    worst = max(worst, err)
        out.append(
            Case("gradient", name, worst == 0.0,
                 f"解析 vs 数值最大绝对误差 {max_err:.3e}（容差 1e-7 + 1e-4·|ana|）")
        )
    return out


def check_rho_equivalence() -> list[Case]:
    """`ρ ≡ 1` 且 `ε → ∞` 时，`clip_surrogate` 的梯度必须逐位等于 `policy_gradient`。

    这条是「PPO = REINFORCE + 比值 + 裁剪」的可执行版本。不成立的话，
    `clip_sweep` 消融量到的就不是「裁剪的贡献」，而是「两个不同目标的差」。
    """
    rng = Rng(7)
    p, k = 3, 4
    pol = Policy([[rng.normal() for _ in range(k)] for _ in range(p)])
    adv = [[rng.normal() for _ in range(k)] for _ in range(p)]
    rows = tuple(range(p))
    ctx = TermContext(
        policy=pol, n_prompts=p, k=k, rows=rows, old=Policy(pol.theta), advantages=adv
    )
    _, g1 = evaluate_term("policy_gradient", ctx, LossTerm("policy_gradient", 1.0, {}))
    _, g2 = evaluate_term(
        "clip_surrogate", ctx, LossTerm("clip_surrogate", 1.0, {"eps": 1e9})
    )
    d1 = pol.grad_from_logpi(g1.data)
    d2 = pol.grad_from_logpi(g2.data)
    d = max(abs(a - b) for r1, r2 in zip(d1, d2) for a, b in zip(r1, r2))
    return [
        Case("gradient", "rho_equals_one_implies_policy_gradient", d == 0.0,
             f"最大差 {d:.3e}（要求逐位相同）")
    ]


# ------------------------------------------------------------------ 对抗：源码纪律


def check_source_discipline(cfg: Mapping[str, Any]) -> list[Case]:
    out: list[Case] = []
    ids = [str(a["id"]) for a in cfg["algorithms"]]

    hits: list[str] = []
    for mod in ("algorithms.py", "train.py"):
        for s in _string_literals(mod):
            if s in ids:
                hits.append(f"{mod}: {s!r}")
    out.append(
        Case("source", "no_algorithm_id_literals", not hits,
             "algorithms.py / train.py 的**代码**里没有算法 id 字面量"
             + (f"；发现 {hits}" if hits else "（文档字符串里的举例不算 —— 那是设计意图）"))
    )

    leaks: list[str] = []
    for mod in FORBIDDEN_TRUTH_READERS:
        idents = _identifiers(mod)
        for t in TRUTH_IDENTS:
            if t in idents:
                leaks.append(f"{mod}: {t}")
    out.append(
        Case("source", "training_side_blind_to_truth", not leaks,
             "训练侧（" + " / ".join(FORBIDDEN_TRUTH_READERS) + "）不读真值"
             + (f"；发现 {leaks}" if leaks else ""))
    )

    pos = _identifiers("data.py")
    reads_truth = any(t in pos for t in TRUTH_IDENTS)
    out.append(
        Case("source", "labeler_reads_truth", reads_truth,
             "data.py **必须**读真值 —— 它扮演人类标注员。"
             "上面那条只禁训练侧，不禁标注侧；两条一起才是完整的断言")
    )

    used = {t["term"] for a in cfg["algorithms"] for t in a["loss"]}
    out.append(
        Case("source", "declared_terms_are_registered", used <= set(TERMS),
             f"配置里用到的原语 {sorted(used)} ⊆ 已登记的原语 {sorted(TERMS)}")
    )
    return out


# ------------------------------------------------------------------ 对抗：结构


def check_structures(cfg: Mapping[str, Any], bundle: Any) -> list[Case]:
    out: list[Case] = []

    # 1. `AlgorithmSpec` 的字段数。`SIX` 忘了标 `ClassVar` 的话字段数会变 11。
    from dataclasses import fields

    n = len(fields(AlgorithmSpec))
    out.append(
        Case("structure", "spec_has_ten_fields", n == 10,
             f"AlgorithmSpec 有 {n} 个字段（6 行为 + id/label/note/budget = 10）。"
             "`SIX` 必须标 `ClassVar`，否则它会被当成第 11 个字段")
    )

    # 2. 六字段足以区分全部算法
    sixes = {a.spec.id: tuple(sorted(str(x) for x in a.spec.six().items())) for a in bundle.algorithms.values()}
    dup = len(set(sixes.values())) != len(sixes)
    out.append(
        Case("structure", "six_fields_are_sufficient", not dup,
             f"{len(sixes)} 个算法的六字段两两不同 —— 没有两个算法只差一个名字")
    )

    # 3. `Policy.step` 必须返回新对象（否则 π_old 会跟着变，ρ 恒等于 1）
    rng = Rng(3)
    pol = Policy([[rng.normal() for _ in range(3)] for _ in range(2)])
    before = [list(r) for r in pol.theta]
    grad = [[0.5, -0.5, 0.1], [0.0, 0.3, -0.3]]
    new = pol.step(grad, 1.0, ascent=False)
    out.append(
        Case("structure", "policy_step_is_pure", new is not pol and pol.theta == before,
             "`step` 返回新对象且不改自己 —— 否则 π_old 会跟着变，"
             "ρ 恒等于 1，裁剪静默失效")
    )

    # 4. softmax 在极大 logits 下不发散（`_lse` 减最大值的理由）
    big = [1000.0, 999.0, -1000.0]
    pr = softmax(big)
    ok = all(math.isfinite(x) for x in pr) and abs(sum(pr) - 1.0) < 1e-12
    out.append(
        Case("structure", "softmax_is_stable_at_extreme_logits", ok,
             f"θ 到 ±1000 时 softmax 仍是有限且归一（{pr[0]:.6f}, {pr[1]:.6f}, {pr[2]:.6f}）。"
             "不减最大值的话这里会是 inf/inf = nan，而 nan 会一路污染到产物")
    )

    # 5. nan 不进产物
    nan_paths = _find_nan(bundle.to_dict())
    out.append(
        Case("structure", "no_nan_in_products", not nan_paths,
             "产物里没有 NaN" + (f"；发现 {nan_paths[:5]}" if nan_paths else "")
             + "（`None` 表示「没测到」，NaN 表示「算坏了」，两者必须区分）")
    )

    # 6. 决定论：同一个种子 → 逐位相同的世界；换种子 → 世界真的变了
    #
    # **这里比的是世界的内容，不是 `fingerprint()`。** 指纹是结构性的
    # （题面数、分量权重、温度……），它本来就不含种子，所以「换种子指纹不同」
    # 永远为假 —— 上一版就是拿它当判据，于是这条用例恒挂，而挂的原因
    # 与「随机数有没有真的流进抽样」毫无关系。要比就比抽出来的那些数。
    def _content(w: Any) -> list[Any]:
        return [
            (r.components, round(r.verbosity, 12))
            for p in w.prompts
            for r in p.responses
        ]

    w1 = build_world(cfg)
    w2 = build_world(cfg)
    c1 = _content(w1)
    same = c1 == _content(w2)
    cfg2 = copy.deepcopy(dict(cfg))
    cfg2["seed"] = int(cfg["seed"]) + 1
    c_other = _content(build_world(cfg2))
    diff = c_other != c1
    n_changed = sum(1 for a, b in zip(c1, c_other) if a != b)
    out.append(
        Case("structure", "rng_is_reproducible", same and diff,
             f"同种子逐位相同={same}，换种子后有 {n_changed}/{len(c1)} 个回答变了。"
             "只测前半句会被「什么都不随种子变」的实现骗过；"
             "用结构性指纹测后半句则恒为假 —— 指纹里没有种子")
    )

    # 7. `RewardModel.score` 与 `World.rm_reward` 必须逐位一致
    # 复用上面同种子的 `w1`（内容已经验证与另建一份逐位相同），少建一次世界。
    world = w1
    rm = RewardModel.from_world(world)
    worst = 0.0
    for p in world.prompts:
        for r in p.responses:
            worst = max(worst, abs(rm.score(r) - world.rm_reward(r)))
    out.append(
        Case("structure", "reward_model_matches_world", worst == 0.0,
             f"训练用的奖励与评测用的奖励最大差 {worst:.3e}。"
             "两者各写一份公式的后果是「训练在优化另一个函数」，而它不会报错")
    )

    # 8. 改 label_noise 不动世界（noise_sweep 消融的前提）
    cfg3 = copy.deepcopy(dict(cfg))
    cfg3["world"] = {**cfg["world"], "label_noise": float(cfg["world"]["label_noise"]) + 0.17}
    w3 = build_world(cfg3)
    same_world = all(
        a.components == b.components and a.verbosity == b.verbosity
        for pa, pb in zip(world.prompts, w3.prompts)
        for a, b in zip(pa.responses, pb.responses)
    )
    # `bundle.dataset` 就是 build_dataset(world, cfg) 的同一份结果 —— 不必重建。
    d1 = bundle.dataset
    d3 = build_dataset(w3, cfg3)
    out.append(
        Case("structure", "label_noise_does_not_touch_world", same_world and d1.pairs != d3.pairs,
             f"改 label_noise 后候选回答逐位不变={same_world}、标注确实变了={d1.pairs != d3.pairs}。"
             "两个都要：只测前半句的话，noise_sweep 量到的会是「换了一批世界」")
    )

    # 9. CSV 里 `None` 与 `0` 必须能区分
    txt = csv_text(["a", "b", "c"], [[None, 0, 0.0]])
    row = txt.strip().split("\n")[1]
    out.append(
        Case("structure", "csv_distinguishes_none_from_zero", row == ",0,0",
             f"`None` 渲染成 {cell(None)!r}，`0` 渲染成 {cell(0)!r}，整行是 {row!r}")
    )

    # 10. 全部文本产物用 `\n`
    from .emit import render as _render

    crlf = [k for k, v in _text_products(bundle, cfg).items() if "\r" in _render(v)]
    out.append(
        Case("structure", "newlines_are_lf", not crlf,
             "文本产物里没有 \\r" + (f"；发现 {crlf}" if crlf else "")
             + "（Windows 上不显式 newline='\\n' 就会翻成 CRLF，逐位可复现就没了）")
    )

    # 11. HTML 自包含
    from .visualize import render_html

    html = render_html(_text_products(bundle, cfg))
    bad = [
        s for s in ("http://", "https://", "//cdn", "<script src=", "<link rel=\"stylesheet\"",
                    "@import")
        if s in html
    ]
    out.append(
        Case("structure", "html_is_self_contained", not bad,
             "HTML 零外部资源" + (f"；发现 {bad}" if bad else "")
             + "（离线打开必须完整可读）")
    )

    # 12. 主表里的 `grpo_nokl` 必须与 `kl_sweep` 的 `kl=0` 格点**逐位相同**。
    #
    # 这两条记录说的是同一件事：一条是「主表里的一个算法」，一条是「一条消融扫描的
    # 一个格点」。它们必须相等 —— 不等就说明 `grpo_nokl` 动的字段不止一个，
    # 于是「把 KL 锚拿掉会怎样」这个结论就有两个互相矛盾的读数。
    # 上一版正是如此：`grpo_nokl` 同时丢了裁剪与熵正则，差出 2.4 倍，
    # 而两条记录各自看起来都「正常」。
    _fields = ("q_gain", "rm_gain", "hack_gap", "win_rate", "kl", "entropy", "unsafe_rate")
    kl0 = next(
        (r for r in bundle.result.ablations["kl_sweep"]["rows"] if r["tag"] == "kl=0"),
        None,
    )
    nokl = next((r for r in bundle.result.rows if r.id == "grpo_nokl"), None)
    if kl0 is None or nokl is None:
        out.append(
            Case("structure", "single_field_ablation_matches_sweep", False,
                 "拿不到 `grpo_nokl` 或 `kl_sweep` 的 `kl=0` 格点，这条无从检验")
        )
    else:
        worst = max(abs(float(kl0[f]) - float(getattr(nokl, f))) for f in _fields)
        out.append(
            Case("structure", "single_field_ablation_matches_sweep", worst == 0.0,
                 f"`grpo_nokl` 与 `kl_sweep` 的 `kl=0` 格点最大差 {worst:.3e}"
                 + ("（逐位相同 ✓）" if worst == 0.0 else "（**不是同一件事**）")
                 + "。两条记录必须对得上，否则「拿掉 KL 锚会怎样」会有两个读数")
        )

    # 13. **跑这条流水线用的配置，必须就是代码里声明的那份。**
    # 这一条是被一次真实的坑逼出来的：改了 `DEFAULTS` 里的 `grpo_nokl`，
    # 重跑，数字**一字未变**。原因是 `configs/default.json` 还在磁盘上，
    # 而深合并里 `algorithms` 是**列表**（整体替换）且磁盘优先 ——
    # 于是代码里的新声明被旧文件静默盖掉，跑的是上一版的实验。
    # 没有任何东西会报错：产物自洽、门槛通过、报告完整。
    drift = _diff(cfg, DEFAULTS)
    out.append(
        Case("structure", "config_matches_code_defaults", not drift,
             "落盘配置与 `DEFAULTS` 逐字段相同" if not drift
             else f"**配置漂了 {len(drift)} 处**：{drift[:4]}。"
                  "改了 `DEFAULTS` 之后必须重跑 `main.py dump-config` —— "
                  "`algorithms` 是列表，深合并时整体替换，磁盘上的旧文件会静默盖住新代码")
    )

    # 14. `grad_clip` 到底有没有在工作。
    #
    # 报告里曾经写着「裁剪触发率约 0.6%–1.8%」。那是**拍的**，而且拍错了：
    # 实测 240 步里触发 **0** 次（最大步范数 0.0367，上界 0.12）。
    # 一条从不触发的保险丝与没有保险丝，在行为上无法区分 —— 所以这个数必须
    # 被算出来并断言，否则它会以「有它在兜着」的姿态留在结论的因果链里。
    norms = [
        float(r.grad_norm)
        for aid in sorted(bundle.algorithms)
        for r in bundle.algorithms[aid].trace.records
    ]
    bound = float(cfg["train"].get("grad_clip") or 0.0)
    mx = max(norms) if norms else 0.0
    n_hit = sum(1 for g in norms if g >= bound - 1e-12) if bound > 0 else 0
    out.append(
        Case("structure", "grad_clip_never_binds",
             bool(norms) and (bound <= 0 or n_hit == 0),
             f"{len(norms)} 步里最大步范数 {mx:.5f}，上界 {bound:.5f}，裁剪介入 {n_hit} 次。"
             "记录的是**裁后**范数，所以「没触及上界」就等于「裁剪没介入」——"
             "于是对比表量的是各目标函数本身，不是裁剪。"
             "**这条挂了说明量纲标定变了，前面那些结论要重看**")
    )
    return out


def _diff(got: Any, want: Any, path: str = "") -> list[str]:
    """逐字段找出两棵配置树的差异，返回 `路径: 实际 != 期望` 的短描述。"""
    if isinstance(got, Mapping) and isinstance(want, Mapping):
        out: list[str] = []
        for k in sorted(set(got) | set(want)):
            if k not in got:
                out.append(f"{path}.{k}: 缺失")
            elif k not in want:
                out.append(f"{path}.{k}: 多余")
            else:
                out.extend(_diff(got[k], want[k], f"{path}.{k}"))
        return out
    if isinstance(got, (list, tuple)) and isinstance(want, (list, tuple)):
        if len(got) != len(want):
            return [f"{path}: 长度 {len(got)} != {len(want)}"]
        out = []
        for i, (a, b) in enumerate(zip(got, want)):
            out.extend(_diff(a, b, f"{path}[{i}]"))
        return out
    if got != want:
        return [f"{path}: {got!r} != {want!r}"]
    return []


def _find_nan(obj: Any, path: str = "") -> list[str]:
    out: list[str] = []
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            out.append(path or "<root>")
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            out.extend(_find_nan(v, f"{path}.{k}"))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            out.extend(_find_nan(v, f"{path}[{i}]"))
    return out


def _text_products(bundle: Any, cfg: Mapping[str, Any]) -> dict[str, Any]:
    """给「换行 / 自包含」两条用例用的最小产物集合。

    刻意**不**调用完整的 `build_products`：那会把整条流水线再跑一遍，
    而这两条用例与数值无关，只与「怎么写字符串」有关。
    """
    return {
        "benchmark.json": bundle.to_dict(),
        "methods.csv": csv_text(
            ["id", "group", "q_gain", "hack_gap"],
            [[r.id, r.group, r.q_gain, r.hack_gap] for r in bundle.result.rows],
        ),
    }


# ------------------------------------------------------------------ 入口


def run_acceptance(
    cfg: Mapping[str, Any], bundle: Any, *, lineage_check: Any = None
) -> dict[str, Any]:
    """跑全部门槛与对抗用例。返回可直接落盘的字典。

    `lineage_check` 由 `pipeline.build_products` 传进来。**它不是可选的装饰**：
    血缘图断掉的时候（悬空输入 / 有文件没人认领 / 有节点没有文件 / 成环 / 孤岛）
    必须让整条流水线失败。之前它只写在 `lineage.json` 的 `check` 字段里，
    而没有任何东西读那个字段 —— `ok: false` 就这样躺了整整一轮没人发现。
    """
    gates = check_gates(cfg, bundle)
    cases = (
        check_six_field_rejections(cfg)
        + check_gradients()
        + check_rho_equivalence()
        + check_source_discipline(cfg)
        + check_structures(cfg, bundle)
    )
    if lineage_check is not None:
        d = lineage_check.to_dict()
        bad = [
            f"{k}={d[k]}" for k in
            ("dangling_inputs", "unclaimed_files", "missing_files", "cycles", "unreachable")
            if d[k]
        ]
        cases.append(
            Case("structure", "lineage_is_well_formed", bool(d["ok"]),
                 "血缘图三条不变量全绿（不多 / 不少 / 无环可达）" if d["ok"]
                 else "**血缘图不成立**：" + "；".join(bad)
                      + "。断了的地方在报告里看不到，所以必须在这里拦下")
        )
    by_group: dict[str, list[Case]] = {}
    for c in cases:
        by_group.setdefault(c.group, []).append(c)

    n_failed = sum(1 for g in gates if not g.ok) + sum(1 for c in cases if not c.ok)
    return {
        "ok": n_failed == 0,
        "n_gates": len(gates),
        "n_cases": len(cases),
        "n_failed": n_failed,
        "gates": [g.to_dict() for g in gates],
        "cases": [c.to_dict() for c in cases],
        "groups": {
            g: {
                "n": len(v),
                "n_failed": sum(1 for c in v if not c.ok),
            }
            for g, v in sorted(by_group.items())
        },
    }
