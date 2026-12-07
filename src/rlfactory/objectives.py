"""损失项库：9 个只依赖 `logπ` 的原语。

## 每个原语只声明一件事：`g = ∂L/∂logπ`

softmax 的反向由 `policy.Policy.grad_from_logpi` 统一做一次：
`∂L/∂θ_pj = g_pj − π_pj·Σ_k g_pk`。所以这个文件里**没有任何一处**写链式法则 ——
也就没有任何一处会写错链式法则。这是把「9 个损失项 × 每个各写一遍反向」
压成「9 个前向 + 1 个反向」的全部收益。

有一条对抗用例对**每一个原语**做「解析梯度 vs 数值梯度」的比对（中心差分），
所以下面这些 `g` 不是「我觉得对」，是被逐项钉住的。

## 「损失」统一成「要最小化的量」

全部 9 个原语都返回 `L`（越小越好）。`policy_gradient` 与 `clip_surrogate`
写成 `−Σ A·logπ` 的形式，于是「最小化」就是「跟着优势走」。
训练循环统一做**梯度下降**（`Policy.step(..., ascent=False)`）。

## 归一化：每个原语按自己的自然尺度

| 原语类别 | 除以什么 | 为什么 |
| --- | --- | --- |
| 在线项 | `N·K`（题面 × 回答） | 一个批次里有 `N·K` 个 (题面, 回答) 组合 |
| 辅助项（KL / 熵） | `N`（题面数） | KL 与熵都是**每个题面一个数** |
| 配对项 | 配对数 | 每条偏好标注贡献一份 |
| 监督项 | 有 chosen 的题面数 | 每个题面贡献一份 NLL |

权重因此有可比的含义：`weight × 该项的每样本贡献`。也正是因为 KL 的自然尺度
比在线项小 `K` 倍，`kl_penalty` 的权重必须比 `policy_gradient` 大一个量级
才真的绑得住策略（附录 B 有实测）。

## 两条必须成立的结构性等式

1. **`ρ ≡ 1` 时 `clip_surrogate` 逐位等于 `policy_gradient`。**
   这是「PPO = REINFORCE + 比值 + 裁剪」这句话的可执行版本。有一条对抗用例
   在 `ε` 取到极大时逐项比对两者的梯度 —— 不成立的话，`clip_sweep` 消融量到的
   就不是「裁剪的贡献」，而是「两个不同目标的差」。
2. **每一项的 `value` 与 `g` 必须是同一个标量函数的两个面。**
   数值梯度比对守的是这条。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence

from .policy import GradBuffer, Policy
from .schema import LossTerm

__all__ = [
    "TERMS",
    "TERM_KINDS",
    "TermContext",
    "TermSpec",
    "term_names",
    "evaluate_term",
    "softplus",
]


def softplus(x: float) -> float:
    """`log(1 + e^x)`，数值稳定版。

    `−log σ(z) = log(1 + e^{−z}) = softplus(−z)`。直接写 `math.log(1+exp(-z))`
    在 `z` 很负时（优势被裁到很小、`βΔ` 到 −40 那种）会变成 `log(1+0) = 0`，
    丢掉整个损失 —— 而「损失是 0」在报告里长得像「已经收敛」。
    """
    if x > 30.0:
        return x
    if x < -30.0:
        return math.exp(x)
    return math.log1p(math.exp(x))


@dataclass
class TermContext:
    """一次前向需要的全部输入。

    刻意做成一个**扁平的袋子**而不是一组参数：`train.py` 只要把批次里的东西
    全塞进来，`objectives.py` 各取所需。加一个原语不需要改 `train.py` 的签名，
    也不需要改 `algorithms.py` 的调度 —— 这正是「加算法不改流水线」的一半。
    """

    policy: Policy
    n_prompts: int
    k: int
    rows: tuple[int, ...]
    ref: Policy | None = None
    old: Policy | None = None
    #: `n_prompts × k` 的优势矩阵（行下标与 `policy` 对齐，非批次行为 0）。
    advantages: Sequence[Sequence[float]] | None = None
    #: 行下标 → 该题面的 chosen 回答下标。
    chosen: Mapping[int, tuple[int, ...]] | None = None
    #: `(行下标, 胜者, 败者)`。
    pairs: Sequence[tuple[int, int, int]] | None = None

    def new_grad(self) -> GradBuffer:
        return GradBuffer.zeros(self.n_prompts, self.k, rows=self.rows)


# ------------------------------------------------------------------ 原语


def _t_sft_nll(ctx: TermContext, t: LossTerm) -> tuple[float, GradBuffer]:
    """`L = −mean_{j∈chosen} logπ_j`。只学「好答案」，没有偏好、没有奖励。"""
    g = ctx.new_grad()
    total = 0.0
    n = 0
    for row in ctx.rows:
        js = (ctx.chosen or {}).get(row)
        if not js:
            continue
        lps = ctx.policy.log_probs_cached(row)
        inv = 1.0 / len(js)
        total += -math.fsum(lps[j] for j in js) * inv
        grow = g.data[row]
        for j in js:
            grow[j] += -inv
        n += 1
    if n == 0:
        return 0.0, g
    g.scale(1.0 / n, rows=ctx.rows)
    return total / n, g


def _pair_deltas(
    ctx: TermContext, pairs: Sequence[tuple[int, int, int]]
) -> list[tuple[int, int, int, float]]:
    """逐对产出 `(row, win, lose, Δ)`，`Δ = (logπ_w − logπ_ref_w) − (logπ_l − logπ_ref_l)`。

    同一题面通常有多条标注，而 `pairs_for_rows` 返回的配对按行下标有序。
    原来每条标注都重新取一次 `logπ` / `logπ_ref`，这里按行缓存：相邻配对
    共享同一对向量。运算顺序不变，Δ 逐位相同。
    """
    out: list[tuple[int, int, int, float]] = []
    last_row = -1
    lp: list[float] = []
    lr: list[float] = []
    for (row, w, l) in pairs:
        if row != last_row:
            lp = ctx.policy.log_probs_cached(row)
            lr = ctx.ref.log_probs_cached(row) if ctx.ref is not None else [0.0] * ctx.k
            last_row = row
        out.append((row, w, l, (lp[w] - lr[w]) - (lp[l] - lr[l])))
    return out


def _t_pref_logsig(ctx: TermContext, t: LossTerm) -> tuple[float, GradBuffer]:
    """DPO：`L = −log σ(βΔ)`。

    `∂L/∂Δ = −β·σ(−βΔ)`，而 `∂Δ/∂logπ_w = +1`、`∂Δ/∂logπ_l = −1`。
    这就是「隐式 KL」的全部：参考模型出现在 `Δ` 里，所以不需要额外的 KL 项。
    """
    beta = t.p("beta", 0.1)
    g = ctx.new_grad()
    total = 0.0
    pairs = ctx.pairs or ()
    for (row, w, l, delta) in _pair_deltas(ctx, pairs):
        z = beta * delta
        total += softplus(-z)
        d = -beta * (1.0 - _sigmoid(z))
        grow = g.data[row]
        grow[w] += d
        grow[l] += -d
    n = len(pairs)
    if n == 0:
        return 0.0, g
    g.scale(1.0 / n, rows=ctx.rows)
    return total / n, g


def _t_pref_squared(ctx: TermContext, t: LossTerm) -> tuple[float, GradBuffer]:
    """IPO：`L = (βΔ − 0.5)²`。

    把「排序对」换成「比值落在一个点上」——`βΔ` 的目标值从 `+∞` 变成 `0.5`。
    这个改动会顺带治住「越推越远」，代价是它不再对「已经排对但很自信」的样本
    无动于衷。**这是本项目里最容易预测错的项**（见附录 B）。
    """
    beta = t.p("beta", 0.1)
    g = ctx.new_grad()
    total = 0.0
    pairs = ctx.pairs or ()
    for (row, w, l, delta) in _pair_deltas(ctx, pairs):
        e = beta * delta - 0.5
        total += e * e
        d = 2.0 * beta * e
        grow = g.data[row]
        grow[w] += d
        grow[l] += -d
    n = len(pairs)
    if n == 0:
        return 0.0, g
    g.scale(1.0 / n, rows=ctx.rows)
    return total / n, g


def _t_pref_hinge(ctx: TermContext, t: LossTerm) -> tuple[float, GradBuffer]:
    """SLiC 式合页：`L = max(0, m − Δ)`。只有「没排够开」的样本才有梯度。"""
    margin = t.p("margin", 0.1)
    g = ctx.new_grad()
    total = 0.0
    pairs = ctx.pairs or ()
    n_active = 0
    for (row, w, l, d0) in _pair_deltas(ctx, pairs):
        if d0 < margin:
            total += margin - d0
            grow = g.data[row]
            grow[w] += -1.0
            grow[l] += 1.0
            n_active += 1
    if not pairs:
        return 0.0, g
    g.scale(1.0 / len(pairs), rows=ctx.rows)
    return total / len(pairs), g


def _t_odds_ratio(ctx: TermContext, t: LossTerm) -> tuple[float, GradBuffer]:
    """ORPO 的 odds-ratio 项：`L = −log σ(s)`，`s = log odds_w − log odds_l`。

    `odds_j = π_j / (1 − π_j)`，于是 `∂s/∂logπ_j = 1/(1 − π_j)`。
    **它不需要参考模型** —— 这一点是 ORPO 的设计特征，也是配置校验里
    「`odds_ratio` 要求 `reference_model: none`」那条规则的来源。
    """
    g = ctx.new_grad()
    total = 0.0
    pairs = ctx.pairs or ()
    for (row, w, l) in pairs:
        lp = ctx.policy.log_probs_cached(row)
        pr = ctx.policy.probs_cached(row)
        om_w = max(1.0 - pr[w], 1e-12)
        om_l = max(1.0 - pr[l], 1e-12)
        s = (lp[w] - math.log(om_w)) - (lp[l] - math.log(om_l))
        total += softplus(-s)
        d = -(1.0 - _sigmoid(s))
        grow = g.data[row]
        grow[w] += d / om_w
        grow[l] += -d / om_l
    n = len(pairs)
    if n == 0:
        return 0.0, g
    g.scale(1.0 / n, rows=ctx.rows)
    return total / n, g


def _t_policy_gradient(ctx: TermContext, t: LossTerm) -> tuple[float, GradBuffer]:
    """`L = −mean_{row,j}(A_j · logπ_j)`。

    `g_j = −A_j / (N·K)`。注意这个目标**不是** `−E_π[A]`（那个的 `g_j = −π_j A_j`），
    而是「每个回答下标恰好贡献一个样本」的得分函数代理 —— 它才是 REINFORCE
    实际在用的东西，也正是 `ρ ≡ 1` 时 `clip_surrogate` 退化成的东西。

    这两者差一个 `π_j` 因子。选前者（本式）而不是后者，是因为**只有它让
    「PPO = REINFORCE + 比值 + 裁剪」逐位成立**；否则 `clip_sweep` 消融量到的
    会是「目标函数不同」而不是「裁剪的贡献」。
    """
    adv = ctx.advantages
    if adv is None:
        return 0.0, ctx.new_grad()
    g = ctx.new_grad()
    nk = float(len(ctx.rows) * ctx.k)
    if nk <= 0.0:
        return 0.0, g
    total = 0.0
    for row in ctx.rows:
        lps = ctx.policy.log_probs_cached(row)
        arow = adv[row]
        grow = g.data[row]
        for j in range(ctx.k):
            a = float(arow[j])
            total += -a * lps[j]
            grow[j] += -a / nk
    return total / nk, g


def _t_clip_surrogate(ctx: TermContext, t: LossTerm) -> tuple[float, GradBuffer]:
    """PPO 的裁剪代理：`L = −mean_{row,j} min(ρ_j A_j, clip(ρ_j, 1±ε) A_j)`。

    `ρ_j = exp(logπ_j − logπ_old_j)`，`∂ρ_j/∂logπ_j = ρ_j`，所以
    `g_j = −ρ_j A_j / (N·K)` **当且仅当 min 取了未裁剪那一支**；
    裁剪生效时 `clip` 局部是常数，对 `logπ` 的偏导恰好是 0。

    `ε → ∞` 时 `clip(ρ) ≡ ρ`，两支永远相等 ⇒ `g_j = −A_j/(N·K)`，
    与 `policy_gradient` 逐位相同。对抗用例守的就是这条。
    """
    eps = t.p("eps", 0.2)
    adv = ctx.advantages
    if adv is None or ctx.old is None:
        return 0.0, ctx.new_grad()
    g = ctx.new_grad()
    nk = float(len(ctx.rows) * ctx.k)
    if nk <= 0.0:
        return 0.0, g
    total = 0.0
    lo = 1.0 - eps
    hi = 1.0 + eps
    for row in ctx.rows:
        lp = ctx.policy.log_probs_cached(row)
        lpo = ctx.old.log_probs_cached(row)
        arow = adv[row]
        grow = g.data[row]
        for j in range(ctx.k):
            a = float(arow[j])
            rho = math.exp(lp[j] - lpo[j])
            rho_c = lo if rho < lo else (hi if rho > hi else rho)
            raw = rho * a
            cut = rho_c * a
            if raw <= cut:
                total += -raw
                grow[j] += -raw / nk
            else:
                # 裁剪生效：这一支对 logπ 的偏导是 0，只贡献数值、不贡献梯度。
                total += -cut
    return total / nk, g


def _t_kl_penalty(ctx: TermContext, t: LossTerm) -> tuple[float, GradBuffer]:
    """显式 KL 惩罚：`L = mean_row KL(π_row ‖ π_ref_row)`。

    `∂KL/∂logπ_j = π_j(logπ_j − logπ_ref_j + 1)`。
    （推导：把 `logπ_k` 当自由变量，`KL = Σ_k e^{l_k}(l_k − c_k)`，
    于是 `∂/∂l_j = π_j(l_j − c_j) + π_j`。**不要**再乘一遍 softmax 的
    `∂π_k/∂logπ_j = π_k(δ_jk − π_j)` —— 那一步已经由 `grad_from_logpi` 做了，
    乘两遍会得到「正确的梯度的一半」，而它看起来完全像收敛。）
    """
    if ctx.ref is None:
        return 0.0, ctx.new_grad()
    g = ctx.new_grad()
    n = len(ctx.rows)
    if n == 0:
        return 0.0, g
    total = 0.0
    for row in ctx.rows:
        lp = ctx.policy.log_probs_cached(row)
        lr = ctx.ref.log_probs_cached(row)
        pr = ctx.policy.probs_cached(row)
        total += math.fsum(pr[j] * (lp[j] - lr[j]) for j in range(ctx.k))
        grow = g.data[row]
        for j in range(ctx.k):
            grow[j] += pr[j] * (lp[j] - lr[j] + 1.0) / n
    return total / n, g


def _t_entropy_bonus(ctx: TermContext, t: LossTerm) -> tuple[float, GradBuffer]:
    """熵正则：`L = mean_row (Σ_k π_k logπ_k) = −mean_row H`。

    写成 `−H` 而不是 `H`：**全部原语都是「越小越好」**，于是「熵奖励」
    在代码里长得像一个惩罚项。统一符号方向的收益是训练循环只有一处 `ascent=False`，
    不会出现「这一项要加、那一项要减」的隐性约定。

    `∂(−H)/∂logπ_j = π_j(logπ_j + 1)`。
    """
    g = ctx.new_grad()
    n = len(ctx.rows)
    if n == 0:
        return 0.0, g
    total = 0.0
    for row in ctx.rows:
        lp = ctx.policy.log_probs_cached(row)
        pr = ctx.policy.probs_cached(row)
        total += math.fsum(pr[j] * lp[j] for j in range(ctx.k))
        grow = g.data[row]
        for j in range(ctx.k):
            grow[j] += pr[j] * (lp[j] + 1.0) / n
    return total / n, g


def _sigmoid(x: float) -> float:
    """本模块内部的 sigmoid。**不复用 `stats.sigmoid`** 是为了让这个文件
    自足：损失项库的数值稳定性不该依赖另一个模块的实现选择。"""
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


# ------------------------------------------------------------------ 注册表

#: 原语的三种角色。**这个分类只用于「编译期检查数据是否齐」，不参与数值。**
#: 加一个原语要在这里登记一次；加一个算法永远不用改这个文件。
TERM_KINDS: tuple[str, ...] = ("supervised", "pairwise", "online", "aux")


@dataclass(frozen=True)
class TermSpec:
    name: str
    kind: str
    #: 需要的上下文成分。`algorithms.py` 用它检查「声明的算法能不能凑齐数据」。
    needs: tuple[str, ...]
    fn: Callable[[TermContext, LossTerm], tuple[float, GradBuffer]] = field(repr=False)


TERMS: dict[str, TermSpec] = {
    "sft_nll": TermSpec("sft_nll", "supervised", ("chosen",), _t_sft_nll),
    "pref_logsig": TermSpec("pref_logsig", "pairwise", ("pairs", "ref"), _t_pref_logsig),
    "pref_squared": TermSpec("pref_squared", "pairwise", ("pairs", "ref"), _t_pref_squared),
    "pref_hinge": TermSpec("pref_hinge", "pairwise", ("pairs", "ref"), _t_pref_hinge),
    "odds_ratio": TermSpec("odds_ratio", "pairwise", ("pairs",), _t_odds_ratio),
    "policy_gradient": TermSpec("policy_gradient", "online", ("advantages",), _t_policy_gradient),
    "clip_surrogate": TermSpec("clip_surrogate", "online", ("advantages", "old"), _t_clip_surrogate),
    "kl_penalty": TermSpec("kl_penalty", "aux", ("ref",), _t_kl_penalty),
    "entropy_bonus": TermSpec("entropy_bonus", "aux", (), _t_entropy_bonus),
}


def term_names() -> tuple[str, ...]:
    return tuple(TERMS)


def evaluate_term(
    name: str, ctx: TermContext, term: LossTerm
) -> tuple[float, GradBuffer]:
    """跑一个原语。未知名字**立刻抛**，不做兜底 ——
    配置校验已经在跑之前挡过一次，这里再挡一次是为了防「绕过配置直接调」。"""
    spec = TERMS.get(name)
    if spec is None:
        raise KeyError(f"未声明的损失项 {name!r}（可选：{tuple(TERMS)}）")
    return spec.fn(ctx, term)
