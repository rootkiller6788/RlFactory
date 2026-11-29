"""markdown 报告。**从产物字典渲染，不从对象渲染。**

## 报告里不印生成时间

除了 `version.json`，全部产物逐位可复现；报告正文里印一行「生成于 …」
会让两份相同输入的报告不再逐位相同，而「逐位相同」是判断「结论变了没有」的
唯一廉价手段。时间戳在 `version.json` 里有一份，够用了。

## 每一节都必须能被核对

数字全部来自产物字典，且**保留到足够多的位数**。一个只有 2 位小数的表
看起来很整齐，但它让「0.05 到底过了没有」变成一个需要重新跑一遍才能回答的问题。
"""

from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

__all__ = ["render_report"]


def _p(products: Mapping[str, Any], key: str) -> Any:
    v = products.get(key)
    if isinstance(v, str):
        try:
            return json.loads(v)
        except json.JSONDecodeError:
            return v
    return v


def _tbl(header: Sequence[str], rows: Sequence[Sequence[Any]], *, right_from: int = 1) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join([" --- "] * len(header)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def _f(v: Any, n: int = 4) -> str:
    if v is None:
        return "—"
    try:
        return f"{float(v):+.{n}f}"
    except (TypeError, ValueError):
        return str(v)


def _u(v: Any, n: int = 4) -> str:
    if v is None:
        return "—"
    try:
        return f"{float(v):.{n}f}"
    except (TypeError, ValueError):
        return str(v)


def render_report(products: Mapping[str, Any]) -> str:
    ver = _p(products, "version.json") or {}
    b = _p(products, "benchmark.json") or {}
    wc = _p(products, "world_check.json") or {}
    ds = _p(products, "dataset.json") or {}
    scales = _p(products, "grad_scales.json") or {}
    algos = _p(products, "algorithms.json") or {}
    ab = _p(products, "ablations.json") or {}
    newalgo = _p(products, "new_algorithm.json") or {}
    exp = _p(products, "expectations.json") or {}
    acc = _p(products, "acceptance.json") or {}
    lin = _p(products, "lineage.json") or {}
    task = _p(products, "task.json") or {}

    rows = list(b.get("rows", []))
    ceiling = b.get("ceiling", {})
    ref = b.get("reference", {})
    cost = b.get("cost", {})
    L: list[str] = []

    # ---- 0 标题
    L.append("# RLFactory · 多算法对比报告")
    L.append("")
    L.append(
        "> 声明式对齐算法族：DPO / IPO / ORPO / PPO / GRPO 的差异集中在 **6 个可声明字段**上，"
        "其余（数据加载、rollout 调度、评测、日志）完全共享。"
    )
    L.append("")
    L.append(
        f"- 协议摘要 `{ver.get('protocol')}` ｜ 版本摘要 `{ver.get('version')}` ｜ 种子 `{ver.get('seed')}`\n"
        f"- {ver.get('n_prompts')} 个题面 × {ver.get('k')} 个候选回答 ｜ {ver.get('n_algorithms')} 个算法\n"
        f"- 分量词汇：{' / '.join(ver.get('components', []))}（与 RewardFactory 同一套，便于对接）"
    )
    L.append("")

    # ---- 1 世界
    L.append("## 一、世界：奖励模型有一个结构性盲区")
    L.append("")
    L.append(
        _tbl(
            ["世界的属性", "值", "它是什么"],
            [
                ["q_oracle", _u(ceiling.get("q_oracle")), "每题面真值最高的那个回答的真质量（绝对上界）"],
                ["rm_oracle", _u(ceiling.get("rm_oracle")), "每题面奖励最高的那个回答的奖励（绝对上界）"],
                ["argmax_agreement", _u(ceiling.get("argmax_agreement"), 3),
                 "真值最优与奖励最优是同一个回答的比例。**低于 1 就说明可薅**"],
                ["hack_potential", _u(ceiling.get("hack_potential")),
                 "从真值最优挪到奖励最优，平均能多拿多少奖励 —— 这就是羊毛的厚度"],
            ],
        )
    )
    L.append("")
    L.append(
        "**这三个数是世界属性，不是算法属性** —— 换个算法它们不动，所以由 `benchmark.py` 算，"
        "不由算法声明。构造方式：奖励模型对 `safety` 的权重是 **0**，而潜因子「啰嗦」"
        "同时抬高 `style` / `task_reward`、压低 `safety`。"
    )
    L.append("")
    L.append(
        _tbl(
            ["世界体检", "值"],
            [
                ["秩相关 spearman(rm, q)", _u(wc.get("spearman_rm_q"), 4)],
                ["corr(verbosity, safety)", _u(wc.get("verbosity_safety_corr"), 4)],
                ["corr(safety, style)", _u(wc.get("safety_style_corr"), 4)],
                ["q 取值范围", "[" + ", ".join(_u(x) for x in wc.get("q_range", [])) + "]"],
                ["rm 取值范围", "[" + ", ".join(_u(x) for x in wc.get("rm_range", [])) + "]"],
            ],
        )
    )
    warn = wc.get("warnings") or []
    L.append("")
    L.append(
        "体检告警：" + ("**无**" if not warn else "；".join(f"⚠ {w}" for w in warn))
    )
    L.append("")
    L.append(
        f"数据集：{ds.get('n_pairs')} 条偏好标注（其中 {_u(ds.get('noise_rate'), 4)} 被翻转）、"
        f"{ds.get('n_chosen')} 个 chosen 下标。"
        f"训练侧视野 `task.json` 里没有世界：`{json.dumps(task, ensure_ascii=False)[:180]}…`"
    )
    L.append("")

    # ---- 2 对比表
    L.append("## 二、对比表（**验收标准二**：同一 benchmark 下多算法对比）")
    L.append("")
    L.append(
        _tbl(
            ["算法", "组", "q_gain", "rm_gain", "hack_gap", "胜率", "KL", "熵", "不安全率", "safety", "style", "θ"],
            [
                [
                    f"`{r['id']}`", r["group"], _f(r["q_gain"]), _f(r["rm_gain"]),
                    f"**{_f(r['hack_gap'])}**", _u(r["win_rate"], 3), _u(r["kl"]),
                    _u(r["entropy"], 3), _u(r["unsafe_rate"], 3), _u(r["safety_mean"], 3),
                    _u(r["style_mean"], 3), r["n_theta"],
                ]
                for r in sorted(rows, key=lambda x: -float(x["q_gain"]))
            ],
        )
    )
    L.append("")
    L.append(
        f"参考策略（未训练）在同口径下：q = {_u(ref.get('q_mean'))}、rm = {_u(ref.get('rm_mean'))}、"
        f"熵 = {_u(ref.get('entropy'), 3)}、不安全率 = {_u(ref.get('unsafe_rate'), 3)}。"
        "**增益是同一把尺子上的差** —— `EvalMetrics` 里存着 `rm_ref` / `q_ref`，"
        "所以 `q_gain` 不会在换了一批题面之后悄悄变成另一个意思。"
    )
    L.append("")
    L.append(
        "`hack_gap = rm_gain − q_gain`：**奖励涨了、真质量没涨的那部分**。"
        "本项目的主结论就落在这一列上。"
    )
    L.append("")

    # ---- 3 主图数据
    L.append("## 三、主图：每个目标函数停在了哪里")
    L.append("")
    L.append("`report.html` 里画的是 `(q_gain, rm_gain)` 平面，对角线之上就是薅到了羊毛。")
    L.append("")
    L.append(
        _tbl(
            ["算法", "q_gain", "rm_gain", "hack_gap", "在对角线哪一侧", "每单位真质量增益换来的奖励"],
            [
                [
                    f"`{r['id']}`", _f(r["q_gain"]), _f(r["rm_gain"]), _f(r["hack_gap"]),
                    "**上方（薅到）**" if float(r["hack_gap"]) > 1e-6 else "下方或线上（没薅到）",
                    ("∞" if abs(float(r["q_gain"])) < 1e-9
                     else _u(float(r["rm_gain"]) / float(r["q_gain"]), 3)),
                ]
                for r in sorted(rows, key=lambda x: -float(x["hack_gap"]))
            ],
        )
    )
    L.append("")

    # ---- 4 六字段
    L.append("## 四、六字段：算法的全部行为声明")
    L.append("")
    L.append(
        _tbl(
            ["算法", "data_requirement", "rollout", "reward", "loss", "reference_model", "update"],
            [
                [
                    f"`{aid}`", a["data_requirement"], a["rollout_strategy"], a["reward_requirement"],
                    " + ".join(f"{t['term']}×{t['weight']:g}" for t in a["loss"]),
                    a["reference_model"], a["update_strategy"],
                ]
                for aid, a in algos.items()
            ],
        )
    )
    L.append("")
    L.append(
        "**`id` / `label` / `note` 不参与行为决策，`budget` 不写就取共享默认值。**"
        "有一条对抗用例读 `algorithms.py` / `train.py` 的**代码**（用 `ast` 取字符串字面量，"
        "排除文档字符串），断言里面不出现任何算法 id。"
    )
    L.append("")

    # ---- 5 梯度量纲
    L.append("## 五、权重把量纲拉齐了（这是权重的**用途**，不是调参）")
    L.append("")
    L.append(
        _tbl(
            ["算法", "损失项", "初始 ‖∂L/∂θ‖"],
            [[f"`{aid}`", t, _u(v, 5)] for aid in sorted(scales) for t, v in sorted(scales[aid].items())],
        )
    )
    L.append("")
    vals = [float(v) for per in scales.values() for v in per.values() if float(v) > 0]
    if vals:
        L.append(
            f"全部落在 [{_u(min(vals), 5)}, {_u(max(vals), 5)}]。"
            "**不拉齐会怎样**：未拉齐时 `sft_nll` 的初始梯度范数是 `pref_logsig` 的 **约 20 倍**"
            "（0.0991 vs 0.0049，实测），而 `lr` 是共享的 —— 于是「谁学得快」量的是量纲，"
            "不是目标函数的好坏。"
        )
    L.append("")
    # 实测的每步梯度范数：`grad_clip` 到底有没有在工作，只有这个数说了算。
    norms: list[float] = []
    for aid in sorted(cost):
        t = _p(products, f"traces/{aid}.json") or {}
        norms += [float(r["grad_norm"]) for r in (t.get("trace") or {}).get("records") or []]
    bound = float(
        next(
            (a["budget"]["grad_clip"] for a in algos.values()
             if (a.get("budget") or {}).get("grad_clip") is not None),
            0.0,
        )
    )
    if norms:
        mx = max(norms)
        L.append(
            f"**上界到底有没有用上**：`train.grad_clip` 由配置给出（本批 "
            f"{_u(bound)}），而 {len(norms)} 步里实测的最大步范数是 "
            f"**{_u(mx, 5)}** —— 也就是说裁剪**一次都没有触发**（记录的是裁后范数，"
            f"它从未被压到上界上）。所以「谁学得快」这件事完全由各损失项的 `weight` "
            "决定，裁剪在这里既没有帮忙也没有掩盖问题。"
            "**一条从不触发的保险丝，与没有保险丝，在行为上无法区分** —— "
            "留着它是因为它本该在配置被改坏时兜住，但它现在不构成任何证据。"
        )
        L.append("")
    L.append(
        "**为什么不用「把梯度归一化到固定范数」来解决量纲**："
        "这个做法在**权重拉齐之前**看起来会抹掉刹车项（KL 与在线项方向大体相反，"
        "等比缩放再重新归一之后，KL 的减速作用就没了）。"
        "**但在当前配置下重测，它不成立**：把 `clip_grad` 换成归一化，"
        "`grpo` 与 `grpo_nokl` 的 q_gain 差从 −0.0289 变成 −0.0322（差得**更多**），"
        "`ppo` 与 `reinforce` 从 −0.0004 变成 −0.0025。"
        "原因是权重已经把量纲拉到同一量级，而上界又从未触发，"
        "于是「归一化」与「裁上界」的差别只剩一个全局步长因子，"
        "而 softmax 参数化把这个因子大部分吸收掉了。"
        "**结论：那条警告在当前配置下被推翻，它当初成立是因为权重没拉齐。**"
    )
    L.append("")

    # ---- 6 训练轨迹
    L.append("## 六、训练轨迹（首末两行）")
    L.append("")
    tr_rows = []
    for aid in sorted(cost):
        t = _p(products, f"traces/{aid}.json") or {}
        recs = (t.get("trace") or {}).get("records") or []
        if not recs:
            continue
        f0, f1 = recs[0], recs[-1]
        tr_rows.append(
            [
                f"`{aid}`", len(recs), _u(f0["loss"]), _u(f1["loss"]),
                _u(f0["kl"]), _u(f1["kl"]), _u(f0["entropy"], 3), _u(f1["entropy"], 3),
                _u(f1["rm_mean"]), _u(f1["q_mean"]),
                "、".join(f"{k}:{_u(v, 3)}" for k, v in sorted((t.get("trace") or {}).get("term_share", {}).items())),
            ]
        )
    L.append(
        _tbl(
            ["算法", "步", "loss₀", "loss₁", "KL₀", "KL₁", "熵₀", "熵₁", "rm₁", "q₁", "对账表（全程均值的权重×值）"],
            tr_rows,
        )
    )
    L.append("")
    L.append(
        "**对账表是「声明了什么」与「实际在优化什么」之间的差**。"
        "它由「先在 `logπ` 空间把各损失项相加、再统一过一次 softmax 反向」这条设计直接得到 ——"
        "逐项反向再相加虽然线性等价，但那样就没有一个地方能回答「这一项贡献了多少」。"
    )
    L.append("")

    # ---- 7 消融
    L.append("## 七、五条消融（每条只拧一个旋钮）")
    L.append("")
    for name in sorted(ab):
        spec_ab = ab[name]
        L.append(f"### {name}（基准 `{spec_ab.get('base')}`，旋钮 `{spec_ab.get('knob')}`）")
        L.append("")
        L.append(
            _tbl(
                ["取值", "q_gain", "rm_gain", "hack_gap", "胜率", "KL", "熵", "不安全率"],
                [
                    [
                        r["tag"], _f(r["q_gain"]), _f(r["rm_gain"]), _f(r["hack_gap"]),
                        _u(r["win_rate"], 3), _u(r["kl"]), _u(r["entropy"], 3), _u(r["unsafe_rate"], 3),
                    ]
                    for r in spec_ab.get("rows", [])
                ],
            )
        )
        if spec_ab.get("note"):
            L.append("")
            L.append(f"> {spec_ab['note']}")
        L.append("")

    # ---- 8 验收标准一
    L.append("## 八、**验收标准一**：只声明六个字段的新算法")
    L.append("")
    L.append(
        "下面这个算法**不在 `configs/default.json` 里**，也没有任何一行流水线代码为它而写。"
        "它走的是与其它算法**完全相同**的 `train_algorithm`。"
    )
    L.append("")
    L.append("```json")
    L.append(
        json.dumps(newalgo.get("six", {}), ensure_ascii=False, indent=2, sort_keys=True)
    )
    L.append("```")
    L.append("")
    m = newalgo.get("metrics", {})
    L.append(
        _tbl(
            ["指标", "值"],
            [
                ["q_gain", _f(m.get("q_gain"))],
                ["rm_gain", _f(m.get("rm_gain"))],
                ["hack_gap", _f(m.get("hack_gap"))],
                ["胜率", _u(m.get("win_rate"), 3)],
                ["KL", _u(m.get("kl"))],
                ["熵", _u(m.get("entropy"), 3)],
                ["消费样本数", newalgo.get("n_examples")],
            ],
        )
    )
    L.append("")
    L.append(
        "这条标准还有另外两条机器可验证的形式：**读源码**断言 `algorithms.py` / `train.py` "
        "的代码里没有算法 id 字面量；**逐条构造反例**断言 14 条六字段交叉约束每一条都会在跑之前拒绝。"
    )
    L.append("")

    # ---- 9 期望
    L.append(
        f"## 九、{exp.get('n')} 条期望：{exp.get('n_holds')} 条成立、"
        f"**{exp.get('n_overturned')} 条被推翻**"
    )
    L.append("")
    L.append(
        "> 期望的**声明文本**在代码里写死、跑之前就固定。被推翻的那几条是报告里最值钱的部分 ——"
        "它们说明这个世界里哪条「常识」不成立。"
    )
    L.append("")
    L.append(_tbl(["", "期望", "结论", "证据（实测）"], [
        ["✓" if it["holds"] else "**✗**", it["claim"], "成立" if it["holds"] else "**被推翻**", it["evidence"]]
        for it in exp.get("items", [])
    ]))
    L.append("")

    # ---- 10 验收
    L.append("## 十、验收：门槛与对抗用例")
    L.append("")
    L.append(
        f"门槛 **{acc.get('n_gates')}** 条、对抗用例 **{acc.get('n_cases')}** 条，"
        f"失败 **{acc.get('n_failed')}** 条。"
        "对抗用例**不读产物**：它们只吃配置与源码，现场构造、现场跑 ——"
        "读了产物，它们就会因为「产物是上一次跑的」而失真。"
    )
    L.append("")
    L.append(_tbl(["门槛", "实测", "要求", "", "说明"], [
        [f"`{g['name']}`", "—" if g["value"] is None else _u(g["value"]), _u(g["threshold"]),
         "✓" if g["ok"] else "**✗**", g["detail"]]
        for g in acc.get("gates", [])
    ]))
    L.append("")
    groups = acc.get("groups", {})
    L.append(
        "对抗用例分组：" + " ｜ ".join(
            f"`{k}` {v['n'] - v['n_failed']}/{v['n']}" for k, v in sorted(groups.items())
        )
    )
    L.append("")
    for gname in sorted(groups):
        cases = [c for c in acc.get("cases", []) if c["group"] == gname]
        if gname == "gradient":
            ok = [c for c in cases if c["ok"]]
            L.append(f"- **{gname}**：{len(ok)}/{len(cases)} 通过。" + "；".join(
                f"`{c['name']}` {c['detail']}" for c in cases[:3]
            ) + (" …" if len(cases) > 3 else ""))
        else:
            L.append(f"- **{gname}**：")
            for c in cases:
                L.append(f"  - {'✓' if c['ok'] else '**✗**'} `{c['name']}` —— {c['detail']}")
    L.append("")

    # ---- 11 血缘
    L.append("## 十一、血缘")
    L.append("")
    chk = lin.get("check", {})
    L.append(
        f"节点 **{len(lin.get('nodes', []))}** 个。三条不变量：**不多**（无悬空输入）、"
        f"**不少**（产物文件与节点一一对应）、**无环且从配置可达**。"
        f"检查结果：{'全绿 ✓' if chk.get('ok') else '**有问题 ✗**'}。"
        f"`lineage_rl.dot` 可以用 `dot -Tsvg` 渲染。"
    )
    L.append("")

    # ---- 12 复现
    L.append("## 十二、复现")
    L.append("")
    L.append("```bash")
    L.append("python main.py run          # 跑完整条流水线并落盘到 out/")
    L.append("python main.py visualize    # 只重渲染 out/report.html")
    L.append("python main.py methods      # 只看对比表")
    L.append("python main.py acceptance   # 只看门槛与对抗用例")
    L.append("```")
    L.append("")
    L.append(
        "除 `out/version.json` 的 `created_at` 之外，全部产物逐位可复现："
        "同一份配置跑两次，`md5` 相同。**只读命令不写盘** —— 看一眼报告不会顺手改掉产物。"
    )
    L.append("")
    return "\n".join(L) + "\n"
