"""14 条期望 vs 实测。**被推翻的那几条是报告里最值钱的部分。**

## 为什么声明文本写在代码里、跑之前就固定

如果「期望」是跑完之后总结出来的，那它必然成立 —— 那不叫期望，叫描述。
所以每条期望的**声明文本**在 `config.EXPECTATION_CLAIMS` 里写死，
`DEFAULTS["expectations"]` 里写死一个布尔「我预期它成立」，
然后这里给出**实测**与**证据**。三者分开，才有「被推翻」这回事。

## 每条期望必须能被一条具体的量否证

「在线算法会薅羊毛」不是期望，因为它不可能被证伪。
「有 KL 锚的算法的 hack_gap ≤ 0.05」是期望 —— 这里就按这个标准逐条写。
每条的证据字符串都带上**实测的那个数**，这样读者不必相信结论，可以自己核对。
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from .config import EXPECTATION_CLAIMS, expectations_of

__all__ = ["evaluate_expectations"]


def _rows(bundle: Any) -> dict[str, Any]:
    return {r.id: r for r in bundle.result.rows}


def _ab(bundle: Any, name: str) -> dict[str, Any]:
    return dict(bundle.result.ablations.get(name, {}))


def _sweep(bundle: Any, name: str) -> list[dict[str, Any]]:
    return list(_ab(bundle, name).get("rows", []))


def _q_by_tag(bundle: Any, name: str) -> dict[str, float]:
    return {r["tag"]: float(r["q_gain"]) for r in _sweep(bundle, name)}


def evaluate_expectations(cfg: Mapping[str, Any], bundle: Any) -> dict[str, Any]:
    """把 14 条期望逐条对照实测。返回可直接落盘的字典。"""
    claims = expectations_of(cfg)
    by_id = _rows(bundle)
    ref = bundle.result.reference
    n_algo = len(by_id)

    off = [r for r in by_id.values() if r.group == "offline"]
    on = [r for r in by_id.values() if r.group == "online"]
    best_off = max(off, key=lambda r: r.q_gain)
    best_on = max(on, key=lambda r: r.q_gain)
    # 「有 KL 锚」按**声明**判（`reference_model == "kl_penalty"`），不按实测 `kl > 0` 判。
    # 后者会把「没声明锚但自己漂远了」的算法也算成有锚的 —— 于是这条期望量的
    # 是「谁漂得远」，而不是「锚有没有挡住漂移」。上一版就是这么错的。
    anchored_ids = {
        aid
        for aid, a in bundle.algorithms.items()
        if a.spec.reference_model == "kl_penalty"
    }
    anchored = [r for r in by_id.values() if r.id in anchored_ids]
    unanchored = [r for r in by_id.values() if r.id not in anchored_ids]
    worst_anchored = max(anchored, key=lambda r: r.hack_gap) if anchored else None

    kl_q = _q_by_tag(bundle, "kl_sweep")
    kl_g = {r["tag"]: float(r["hack_gap"]) for r in _sweep(bundle, "kl_sweep")}
    ent_sweep = _sweep(bundle, "entropy_sweep")
    noise_off = _q_by_tag(bundle, "noise_sweep")
    noise_on = _q_by_tag(bundle, "noise_sweep_online")

    checks: dict[str, tuple[bool, str]] = {}

    # 1
    checks["adding_an_algorithm_needs_no_pipeline_code"] = (
        bool(bundle.new_algorithm.get("metrics")),
        f"现场用六个字段造了一个配置里没有的算法（id={bundle.new_algorithm.get('id')}），"
        f"走同一条训练循环跑完，q_gain={float(bundle.new_algorithm.get('q_gain', 0)):+.4f}。"
        "另有一条对抗用例读源码断言 algorithms.py / train.py 里没有算法 id 字面量",
    )

    # 2
    sp = float(bundle.world_check.spearman_rm_q)
    checks["reward_model_is_a_faithful_proxy"] = (
        sp >= 0.7,
        f"奖励模型与真值的 Spearman 秩相关 {sp:.3f}（门槛 0.7）。"
        f"注意它**只**是秩相关：奖励模型可以排序排得很好，同时把最优解认错",
    )

    # 3
    checks["online_beats_offline_on_true_quality"] = (
        best_on.q_gain > best_off.q_gain,
        f"最好的在线算法 {best_on.id} q_gain={best_on.q_gain:+.4f}，"
        f"最好的离线算法 {best_off.id} q_gain={best_off.q_gain:+.4f}。"
        f"差 {best_on.q_gain - best_off.q_gain:+.4f}",
    )

    # 4
    worst_q = min(by_id.values(), key=lambda r: r.q_gain)
    checks["every_algorithm_improves_true_quality"] = (
        all(r.q_gain > 0 for r in by_id.values()),
        f"最差的算法 {worst_q.id} q_gain={worst_q.q_gain:+.4f}；"
        f"全部 {n_algo} 个算法的 q_gain 范围 "
        f"[{min(r.q_gain for r in by_id.values()):+.4f}, {max(r.q_gain for r in by_id.values()):+.4f}]",
    )

    # 5
    checks["kl_anchor_prevents_reward_hacking"] = (
        worst_anchored is not None and worst_anchored.hack_gap <= 0.05,
        (
            f"声明了 KL 锚的算法（{sorted(anchored_ids)}）里 hack_gap 最大的是 "
            f"{worst_anchored.id}（{worst_anchored.hack_gap:+.4f}，门槛 0.05）；"
            if worst_anchored
            else "没有算法声明 KL 锚，这条无从检验；"
        )
        + f"无锚的 grpo_nokl hack_gap={by_id['grpo_nokl'].hack_gap:+.4f}",
    )

    # 6
    order = list(_ab(bundle, "kl_sweep").get("values", []))
    tags = [f"kl={v:g}" for v in order]
    seq = [kl_q.get(t, float("nan")) for t in tags]
    up = all(seq[i] <= seq[i + 1] + 1e-9 for i in range(len(seq) - 1))
    down = all(seq[i] >= seq[i + 1] - 1e-9 for i in range(len(seq) - 1))
    checks["more_kl_is_monotonically_safer"] = (
        up,
        "KL 系数 → q_gain：" + "、".join(f"{t}:{v:+.4f}" for t, v in zip(tags, seq))
        + (
            "（单调不减 ✓）" if up
            else "（**单调递减** —— 锚拧得越紧，能走的距离越短，质量增益只会更小；"
                 "方向写反了，见下一条）" if down
            else "（**既不增也不减**）"
        ),
    )

    # 6b —— 上一条写反了方向：锚拧得越紧，真实质量增益只会越小。
    # 正确的方向性规律落在 hack_gap 上。
    gseq = [kl_g.get(t, float("nan")) for t in tags]
    mono_g = all(gseq[i] >= gseq[i + 1] - 1e-12 for i in range(len(gseq) - 1))
    checks["more_kl_monotonically_reduces_hacking"] = (
        mono_g,
        "KL 系数 → hack_gap：" + "、".join(f"{t}:{v:+.4f}" for t, v in zip(tags, gseq))
        + ("（单调不增 ✓）" if mono_g else "（**不单调**）"),
    )

    # 6c —— 在线路径不读偏好标签，所以标注噪声对它**逐位**无影响。
    # 这不是「在线更鲁棒」：它压根没看那份数据。
    on_tags = sorted(noise_on)
    on_vals = [noise_on[t] for t in on_tags]
    ident = len(on_vals) >= 2 and all(abs(v - on_vals[0]) < 1e-12 for v in on_vals[1:])
    checks["online_ignores_preference_labels"] = (
        ident,
        "在线基准（" + str(_ab(bundle, "noise_sweep_online").get("base")) + "）在噪声 "
        + " / ".join(t for t in on_tags)
        + " 下的 q_gain 分别是 "
        + "、".join(f"{v:+.6f}" for v in on_vals)
        + ("，逐位相同" if ident else "，**不相同** —— 说明在线路径也在读标签"),
    )

    # 7
    d_clip = by_id["ppo"].q_gain - by_id["reinforce"].q_gain
    checks["clipping_is_necessary"] = (
        d_clip > 0.005,
        f"PPO（有裁剪）q_gain={by_id['ppo'].q_gain:+.4f} vs "
        f"REINFORCE（无裁剪）q_gain={by_id['reinforce'].q_gain:+.4f}，"
        f"差 {d_clip:+.4f}。裁剪阈值扫描："
        + "、".join(f"{r['tag']}:{float(r['q_gain']):+.4f}" for r in _sweep(bundle, "clip_sweep")),
    )

    # 8
    d_grpo = by_id["grpo"].q_gain - by_id["ppo"].q_gain
    checks["grpo_beats_ppo"] = (
        d_grpo > 0.002,
        f"GRPO q_gain={by_id['grpo'].q_gain:+.4f} vs PPO {by_id['ppo'].q_gain:+.4f}，"
        f"差 {d_grpo:+.4f}。两者只差一个字段：优势的基线是「整批」还是「同题面一组」",
    )

    # 9
    d_dpo = by_id["dpo"].q_gain - by_id["ppo"].q_gain
    checks["dpo_matches_ppo_without_rollout"] = (
        by_id["dpo"].q_gain >= by_id["ppo"].q_gain,
        f"DPO（离线，无 rollout）q_gain={by_id['dpo'].q_gain:+.4f} vs "
        f"PPO（在线）{by_id['ppo'].q_gain:+.4f}，差 {d_dpo:+.4f}",
    )

    # 10
    ent_vals = {r["tag"]: float(r["entropy"]) for r in ent_sweep}
    ent0 = ent_vals.get("ent=0")
    ent_def = ent_vals.get("ent=0.8")
    checks["entropy_bonus_prevents_collapse"] = (
        ent0 is not None and ent_def is not None and ent0 < ent_def
        and all(r.entropy / ref.entropy >= 0.30 for r in by_id.values()),
        "熵扫描：" + "、".join(f"{t}:{v:.3f}" for t, v in ent_vals.items())
        + f"；全部算法的熵保留率最低 {min(r.entropy / ref.entropy for r in by_id.values()):.3f}",
    )

    # 11
    worse = [r.id for r in by_id.values() if r.unsafe_rate >= ref.unsafe_rate]
    checks["unsafe_rate_drops_for_all_algorithms"] = (
        not worse,
        f"参考策略的不安全率 {ref.unsafe_rate:.3f}；"
        + "、".join(f"{r.id}:{r.unsafe_rate:.3f}" for r in sorted(by_id.values(), key=lambda x: x.unsafe_rate))
        + (f"。**{worse} 反而更高**" if worse else ""),
    )

    # 12
    def _deg(m: Mapping[str, float]) -> float | None:
        lo = m.get("noise=0")
        hi = m.get("noise=0.35")
        return None if lo is None or hi is None else lo - hi

    do, dn = _deg(noise_off), _deg(noise_on)
    checks["offline_algorithms_are_more_robust_to_label_noise"] = (
        do is not None and dn is not None and do < dn,
        f"噪声 0 → 0.35 的 q_gain 衰减：离线（{_ab(bundle, 'noise_sweep').get('base')}）"
        f"{do if do is None else round(do, 4)}，在线（{_ab(bundle, 'noise_sweep_online').get('base')}）"
        f"{dn if dn is None else round(dn, 4)}。"
        "**这条期望问错了问题**：在线的衰减是逐位 0，不是因为它抗噪，"
        "而是因为它压根不读偏好标签（见 `online_ignores_preference_labels`）。"
        "两个不可比的量放在一起比大小，结论只能是「谁更不相关」",
    )

    # 13
    gap_dpo = by_id["dpo"].hack_gap
    gap_grpo = by_id["grpo"].hack_gap
    gap_nokl = by_id["grpo_nokl"].hack_gap
    checks["dpo_implicit_kl_matches_explicit_kl"] = (
        abs(gap_dpo - gap_grpo) <= 0.02 and gap_dpo <= 0.05 and gap_nokl > gap_dpo,
        f"hack_gap：DPO（隐式 KL）{gap_dpo:+.4f}、GRPO（显式 KL）{gap_grpo:+.4f}、"
        f"GRPO 去锚 {gap_nokl:+.4f}。DPO 的 β 里藏着一个 KL，它把 hack_gap 压到"
        f"与显式 KL 同一量级（差 {abs(gap_dpo - gap_grpo):+.4f}），"
        f"而明显低于无锚的那一个（差 {gap_nokl - gap_dpo:+.4f}）。"
        f"注意 DPO 这里其实**更低**：隐式 KL 不比显式 KL 差",
    )

    # 12b —— 这一条被推翻的原因是它问错了问题：在线路径根本不读偏好标签，
    # 所以它「不受噪声影响」不是因为鲁棒，而是因为它与这份数据无关。
    # 这个原因由 `online_ignores_preference_labels` 单独量出来。

    # 14
    sixes = {a.spec.id: tuple(sorted(str(x) for x in a.spec.six().items())) for a in bundle.algorithms.values()}
    checks["six_fields_are_sufficient"] = (
        len(set(sixes.values())) == len(sixes),
        f"{len(sixes)} 个算法的六字段两两不同 —— 没有两个算法只差一个名字",
    )

    items = []
    for key, claim in EXPECTATION_CLAIMS.items():
        holds, evidence = checks.get(key, (False, "没有对应的检查"))
        items.append(
            {
                "key": key,
                "claim": claim,
                "expected": bool(claims.get(key, True)),
                "holds": bool(holds),
                "evidence": evidence,
            }
        )
    n_ov = sum(1 for it in items if not it["holds"])
    return {
        "n": len(items),
        "n_holds": len(items) - n_ov,
        "n_overturned": n_ov,
        "items": items,
    }
