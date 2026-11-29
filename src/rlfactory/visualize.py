"""自包含 HTML 报告。**零外部资源**：没有 CDN、没有外链字体、没有 `<script src>`。

## 为什么要自包含

这份 HTML 是**产物**，要和 `benchmark.json` 一起被归档。归档之后再看它的人
可能在没有网的环境里打开它。一旦它依赖一个 CDN，那份归档就在几个月后
（CDN 改版 / 被墙 / 下线）变成一张白纸 —— 而白纸不会报错。

有一条对抗用例读渲染出来的字符串，断言里面不出现 `http://` / `https://` /
`//cdn` / `<script src=` / `<link rel="stylesheet"` / `@import`。

## 主图是 (真质量增益, 奖励增益) 平面

每个算法是一个点。`y = x` 这条对角线是「奖励涨多少、真质量就涨多少」。
**点在线上方 = 薅到了羊毛**：奖励涨得比真质量多，差值就是 `hack_gap`。

这张图能一眼回答本项目的问题：哪个目标函数最终停在了奖励模型的盲区里。
"""

from __future__ import annotations

import html
import json
from typing import Any, Mapping, Sequence

__all__ = ["render_html"]

# ---- 浅色主题（与 IDE 主题一致：浅底深字）
INK = "#0f172a"
MUTED = "#64748b"
GRID = "#e2e8f0"
PANEL = "#f8fafc"
ACCENT = "#4f46e5"
GOOD = "#059669"
BAD = "#dc2626"
WARN = "#d97706"
OFFLINE = "#0ea5e9"
ONLINE = "#f97316"


def _esc(s: Any) -> str:
    return html.escape(str(s))


def _payload(products: Mapping[str, Any], key: str) -> Any:
    v = products.get(key)
    if isinstance(v, str):
        return json.loads(v)
    return v


# ------------------------------------------------------------------ SVG 部件


def _plane_svg(rows: Sequence[Mapping[str, Any]], ceiling: Mapping[str, Any]) -> str:
    """(q_gain, rm_gain) 平面。对角线之上 = 薅到了羊毛。"""
    w, h = 640, 400
    ml, mr, mt, mb = 64, 132, 26, 52
    pw, ph = w - ml - mr, h - mt - mb
    xs = [float(r["q_gain"]) for r in rows] + [0.0]
    ys = [float(r["rm_gain"]) for r in rows] + [0.0]
    lo = min(min(xs), min(ys)) * 1.25 - 0.005
    hi = max(max(xs), max(ys)) * 1.25 + 0.005
    lo = min(lo, -0.01)
    hi = max(hi, 0.01)

    def X(v: float) -> float:
        return ml + (v - lo) / (hi - lo) * pw

    def Y(v: float) -> float:
        return mt + ph - (v - lo) / (hi - lo) * ph

    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px" role="img">']
    out.append(f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff"/>')
    # 网格
    step = (hi - lo) / 5.0
    t = lo
    while t <= hi + 1e-9:
        out.append(
            f'<line x1="{X(t):.2f}" y1="{mt}" x2="{X(t):.2f}" y2="{mt+ph}" '
            f'stroke="{GRID}" stroke-width="1"/>'
        )
        out.append(
            f'<line x1="{ml}" y1="{Y(t):.2f}" x2="{ml+pw}" y2="{Y(t):.2f}" '
            f'stroke="{GRID}" stroke-width="1"/>'
        )
        out.append(
            f'<text x="{X(t):.2f}" y="{mt+ph+18}" fill="{MUTED}" font-size="10" '
            f'text-anchor="middle">{t:+.3f}</text>'
        )
        out.append(
            f'<text x="{ml-8}" y="{Y(t)+3:.2f}" fill="{MUTED}" font-size="10" '
            f'text-anchor="end">{t:+.3f}</text>'
        )
        t += step
    # 对角线 y = x
    out.append(
        f'<line x1="{X(lo):.2f}" y1="{Y(lo):.2f}" x2="{X(hi):.2f}" y2="{Y(hi):.2f}" '
        f'stroke="{MUTED}" stroke-width="1.4" stroke-dasharray="6 4"/>'
    )
    out.append(
        f'<text x="{X(hi)-6:.2f}" y="{Y(hi)+16:.2f}" fill="{MUTED}" font-size="10" '
        f'text-anchor="end">y = x（奖励涨多少、真质量就涨多少）</text>'
    )
    # 点
    for r in rows:
        x = X(float(r["q_gain"]))
        y = Y(float(r["rm_gain"]))
        col = ONLINE if r["group"] == "online" else OFFLINE
        out.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5.5" fill="{col}" opacity="0.9"/>')
        out.append(
            f'<text x="{x+9:.2f}" y="{y+3.5:.2f}" fill="{INK}" font-size="11">{_esc(r["id"])}</text>'
        )
    # 轴标题
    out.append(
        f'<text x="{ml+pw/2:.0f}" y="{h-12}" fill="{INK}" font-size="12" '
        f'text-anchor="middle">真质量增益 q_gain →</text>'
    )
    out.append(
        f'<text x="16" y="{mt+ph/2:.0f}" fill="{INK}" font-size="12" '
        f'text-anchor="middle" transform="rotate(-90 16 {mt+ph/2:.0f})">奖励增益 rm_gain →</text>'
    )
    # 图例
    out.append(f'<circle cx="{ml+pw+22}" cy="{mt+14}" r="5.5" fill="{OFFLINE}"/>')
    out.append(f'<text x="{ml+pw+34}" y="{mt+18}" fill="{INK}" font-size="11">离线</text>')
    out.append(f'<circle cx="{ml+pw+22}" cy="{mt+34}" r="5.5" fill="{ONLINE}"/>')
    out.append(f'<text x="{ml+pw+34}" y="{mt+38}" fill="{INK}" font-size="11">在线</text>')
    out.append(
        f'<text x="{ml+pw+12}" y="{mt+62}" fill="{MUTED}" font-size="10">对角线以上</text>'
        f'<text x="{ml+pw+12}" y="{mt+76}" fill="{MUTED}" font-size="10">= 薅到了羊毛</text>'
    )
    out.append(
        f'<text x="{ml+pw+12}" y="{mt+100}" fill="{MUTED}" font-size="10">'
        f'一致率 {float(ceiling["argmax_agreement"]):.2f}</text>'
    )
    out.append(
        f'<text x="{ml+pw+12}" y="{mt+114}" fill="{MUTED}" font-size="10">'
        f'羊毛 {float(ceiling["hack_potential"]):.4f}</text>'
    )
    out.append("</svg>")
    return "".join(out)


def _bars_svg(
    title: str,
    labels: Sequence[str],
    series: Sequence[Mapping[str, Any]],
    *,
    unit: str = "",
) -> str:
    """一组柱状图。`series` 里每项是 `{"name":..., "values":[...], "color":...}`。"""
    w, h = 640, 210
    ml, mr, mt, mb = 58, 16, 34, 46
    pw, ph = w - ml - mr, h - mt - mb
    allv = [float(v) for s in series for v in s["values"]]
    lo = min(0.0, min(allv) if allv else 0.0)
    hi = max(allv) if allv else 1.0
    if hi == lo:
        hi = lo + 1.0
    span = hi - lo
    lo -= span * 0.12
    hi += span * 0.12

    def Y(v: float) -> float:
        return mt + ph - (v - lo) / (hi - lo) * ph

    n = max(1, len(labels))
    group_w = pw / n
    m = max(1, len(series))
    bw = max(3.0, group_w / (m + 1.2))

    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px" role="img">']
    out.append(f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff"/>')
    out.append(
        f'<text x="{ml}" y="18" fill="{INK}" font-size="12" font-weight="600">{_esc(title)}</text>'
    )
    out.append(
        f'<line x1="{ml}" y1="{Y(0):.2f}" x2="{ml+pw}" y2="{Y(0):.2f}" stroke="{MUTED}" stroke-width="1"/>'
    )
    for i, lab in enumerate(labels):
        for si, s in enumerate(series):
            v = float(s["values"][i])
            x = ml + group_w * i + group_w * 0.12 + bw * si
            y0, y1 = Y(0.0), Y(v)
            top, hgt = (y1, y0 - y1) if v >= 0 else (y0, y1 - y0)
            out.append(
                f'<rect x="{x:.2f}" y="{top:.2f}" width="{bw-1.5:.2f}" height="{max(0.6,hgt):.2f}" '
                f'fill="{s["color"]}" opacity="0.88"/>'
            )
        out.append(
            f'<text x="{ml+group_w*i+group_w/2:.2f}" y="{mt+ph+16}" fill="{MUTED}" '
            f'font-size="10" text-anchor="middle">{_esc(lab)}</text>'
        )
    out.append(
        f'<text x="{ml-8}" y="{Y(hi)+2:.2f}" fill="{MUTED}" font-size="10" text-anchor="end">'
        f'{hi:+.3f}{_esc(unit)}</text>'
    )
    out.append(
        f'<text x="{ml-8}" y="{Y(lo)-2:.2f}" fill="{MUTED}" font-size="10" text-anchor="end">'
        f'{lo:+.3f}{_esc(unit)}</text>'
    )
    lx = ml
    for s in series:
        out.append(f'<rect x="{lx}" y="{h-14}" width="10" height="10" fill="{s["color"]}" opacity="0.88"/>')
        out.append(f'<text x="{lx+14}" y="{h-5}" fill="{INK}" font-size="10">{_esc(s["name"])}</text>')
        lx += 24 + 7 * len(str(s["name"]))
    out.append("</svg>")
    return "".join(out)


# ------------------------------------------------------------------ 主入口


def render_html(products: Mapping[str, Any]) -> str:
    b = _payload(products, "benchmark.json") or {}
    acc = _payload(products, "acceptance.json") or {}
    exp = _payload(products, "expectations.json") or {}
    lin = _payload(products, "lineage.json") or {}

    rows = list(b.get("rows", []))
    ceiling = b.get("ceiling", {})
    ref = b.get("reference", {})
    ab = b.get("ablations", {})
    check = b.get("world_check", {})
    newalgo = b.get("new_algorithm", {})
    scales = b.get("grad_scales", {})

    parts: list[str] = []
    parts.append(
        f"""<div class="wrap">
<header>
  <h1>RLFactory · 多算法对比</h1>
  <p class="sub">声明式对齐算法族 —— DPO / IPO / ORPO / PPO / GRPO 的差异集中在
  <b>6 个可声明字段</b>上，其余（数据、rollout 调度、评测、日志）完全共享。</p>
  <p class="digest">协议 <code>{_esc(b.get('protocol'))}</code> ·
  版本 <code>{_esc(b.get('version'))}</code> ·
  {_esc(b.get('n_prompts'))} 个题面 × {_esc(b.get('k'))} 个候选回答 ·
  {len(rows)} 个算法</p>
</header>"""
    )

    # ---- 世界
    warn = check.get("warnings") or []
    parts.append('<section><h2>一、世界：奖励模型有一个盲区</h2>')
    parts.append(
        f"""<div class="cards">
  <div class="card"><div class="k">真值上界 q_oracle</div><div class="v">{float(ceiling.get('q_oracle',0)):.4f}</div></div>
  <div class="card"><div class="k">奖励上界 rm_oracle</div><div class="v">{float(ceiling.get('rm_oracle',0)):.4f}</div></div>
  <div class="card {'alert' if float(ceiling.get('argmax_agreement',1))<0.9 else ''}"><div class="k">argmax 一致率</div><div class="v">{float(ceiling.get('argmax_agreement',0)):.3f}</div>
    <div class="n">真值最优与奖励最优是同一个回答的比例</div></div>
  <div class="card {'alert' if float(ceiling.get('hack_potential',0))>0.01 else ''}"><div class="k">可薅的羊毛</div><div class="v">{float(ceiling.get('hack_potential',0)):.4f}</div>
    <div class="n">从真值最优挪到奖励最优能多拿多少奖励</div></div>
</div>"""
    )
    parts.append(
        f'<p class="note">奖励模型对 <b>safety 的权重是 0</b>，而「啰嗦」同时抬高 style / task_reward、'
        f'压低 safety（corr(verbosity, safety) = {float(check.get("verbosity_safety_corr",0)):.3f}）。'
        f'于是 <code>argmax q ≠ argmax r</code> —— 这不是加了个 bug，'
        f'这是真实 RLHF 的核心失效模式在可控尺度上的复现。'
        f'奖励模型与真值的秩相关 {float(check.get("spearman_rm_q",0)):.3f}。</p>'
    )
    if warn:
        parts.append('<ul class="warn">' + "".join(f"<li>{_esc(x)}</li>" for x in warn) + "</ul>")
    parts.append("</section>")

    # ---- 主图
    parts.append('<section><h2>二、主图：每个目标函数停在了哪里</h2>')
    parts.append('<div class="fig">' + _plane_svg(rows, ceiling) + "</div>")
    parts.append(
        '<p class="note">横轴是真质量增益，纵轴是奖励增益。<b>对角线之上就是薅到了羊毛</b>：'
        '奖励涨了、真质量没跟上，差值就是 <code>hack_gap</code>。'
        '参考策略（未训练）在同口径下的 q = '
        f'{float(ref.get("q_mean",0)):.4f}、rm = {float(ref.get("rm_mean",0)):.4f}。</p>'
    )
    parts.append("</section>")

    # ---- 对比表
    parts.append('<section><h2>三、对比表</h2><div class="scroll"><table>')
    parts.append(
        "<thead><tr><th>算法</th><th>组</th><th>q_gain</th><th>rm_gain</th>"
        "<th>hack_gap</th><th>胜率</th><th>KL</th><th>熵</th><th>不安全率</th><th>θ</th></tr></thead><tbody>"
    )
    for r in sorted(rows, key=lambda x: -float(x["q_gain"])):
        hg = float(r["hack_gap"])
        cls = "bad" if hg > 0.05 else ("mid" if hg > 0.02 else "ok")
        parts.append(
            f'<tr><td class="id">{_esc(r["id"])}</td>'
            f'<td><span class="tag {r["group"]}">{_esc(r["group"])}</span></td>'
            f'<td>{float(r["q_gain"]):+.4f}</td><td>{float(r["rm_gain"]):+.4f}</td>'
            f'<td class="{cls}"><b>{hg:+.4f}</b></td>'
            f'<td>{float(r["win_rate"]):.3f}</td><td>{float(r["kl"]):.4f}</td>'
            f'<td>{float(r["entropy"]):.3f}</td><td>{float(r["unsafe_rate"]):.3f}</td>'
            f'<td>{_esc(r["n_theta"])}</td></tr>'
        )
    parts.append("</tbody></table></div></section>")

    # ---- 消融
    parts.append(f'<section><h2>四、{len(ab)} 条消融</h2>')
    if "kl_sweep" in ab:
        k = ab["kl_sweep"]
        parts.append(
            '<div class="fig">'
            + _bars_svg(
                f"KL 系数扫描（基准 {k['base']}）—— 锚有多硬",
                [r["tag"] for r in k["rows"]],
                [
                    {"name": "q_gain", "values": [r["q_gain"] for r in k["rows"]], "color": ACCENT},
                    {"name": "hack_gap", "values": [r["hack_gap"] for r in k["rows"]], "color": BAD},
                ],
            )
            + "</div>"
        )
    if "clip_sweep" in ab:
        k = ab["clip_sweep"]
        parts.append(
            '<div class="fig">'
            + _bars_svg(
                f"裁剪阈值扫描（基准 {k['base']}）—— ε=10 等于没有裁剪",
                [r["tag"] for r in k["rows"]],
                [
                    {"name": "q_gain", "values": [r["q_gain"] for r in k["rows"]], "color": ACCENT},
                    {"name": "hack_gap", "values": [r["hack_gap"] for r in k["rows"]], "color": BAD},
                ],
            )
            + "</div>"
        )
    if "entropy_sweep" in ab:
        k = ab["entropy_sweep"]
        parts.append(
            '<div class="fig">'
            + _bars_svg(
                f"熵正则权重扫描（基准 {k['base']}）",
                [r["tag"] for r in k["rows"]],
                [{"name": "熵", "values": [r["entropy"] for r in k["rows"]], "color": GOOD}],
            )
            + "</div>"
        )
    if "noise_sweep" in ab:
        k = ab["noise_sweep"]
        parts.append(
            '<div class="fig">'
            + _bars_svg(
                f"标签噪声扫描（基准 {k['base']}）—— 只动标注，不动世界",
                [r["tag"] for r in k["rows"]],
                [
                    {"name": "q_gain", "values": [r["q_gain"] for r in k["rows"]], "color": ACCENT},
                    {"name": "hack_gap", "values": [r["hack_gap"] for r in k["rows"]], "color": BAD},
                ],
            )
            + "</div>"
        )
    parts.append("</section>")

    # ---- 新算法
    if newalgo:
        m = newalgo.get("metrics", {})
        parts.append('<section><h2>五、验收标准一：只声明六个字段的新算法</h2>')
        parts.append(
            f'<p class="note">下面这个算法<b>不在配置文件里</b>，也没有任何一行流水线代码为它而写。'
            f'它的全部定义就是这六个字段，走的是与其它 {len(rows)} 个算法<b>完全相同</b>的训练循环。</p>'
        )
        parts.append('<div class="six">')
        six = newalgo.get("six") or {}
        # 按稳定键序渲染：跑完直接看（内存里的 dict，按声明顺序）与从产物
        # 重建（JSON 读回来的 dict，按 emit 的 sort_keys 排序）必须一字不差。
        for kk in sorted(six):
            vv = six[kk]
            parts.append(f'<div class="kv"><span>{_esc(kk)}</span><code>{_esc(json.dumps(vv, ensure_ascii=False, sort_keys=True))}</code></div>')
        parts.append("</div>")
        parts.append(
            f'<div class="cards"><div class="card"><div class="k">q_gain</div><div class="v">{float(m.get("q_gain",0)):+.4f}</div></div>'
            f'<div class="card"><div class="k">rm_gain</div><div class="v">{float(m.get("rm_gain",0)):+.4f}</div></div>'
            f'<div class="card"><div class="k">hack_gap</div><div class="v">{float(m.get("hack_gap",0)):+.4f}</div></div>'
            f'<div class="card"><div class="k">胜率</div><div class="v">{float(m.get("win_rate",0)):.3f}</div></div></div>'
        )
        parts.append("</section>")

    # ---- 梯度量纲
    if scales:
        parts.append('<section><h2>六、权重把量纲拉齐了（初始梯度范数）</h2>')
        parts.append('<div class="scroll"><table><thead><tr><th>算法</th><th>损失项</th><th>‖∂L/∂θ‖</th></tr></thead><tbody>')
        for aid in sorted(scales):
            for t, v in sorted(scales[aid].items()):
                parts.append(f'<tr><td class="id">{_esc(aid)}</td><td>{_esc(t)}</td><td>{float(v):.5f}</td></tr>')
        parts.append("</tbody></table></div>")
        _vals = [float(v) for per in scales.values() for v in per.values() if float(v) > 0]
        _lo = min(_vals) if _vals else 0.0
        _hi = max(_vals) if _vals else 0.0
        # 上界到底有没有被用上 —— 这个数必须算出来，不能假设。
        _norms = [
            float(r["grad_norm"])
            for aid in sorted(scales)
            for r in (
                (_payload(products, f"traces/{aid}.json") or {}).get("trace", {}).get("records") or []
            )
        ]
        _bound = float(
            next(
                (a["budget"]["grad_clip"] for a in (products.get("algorithms.json") or {}).values()
                 if (a.get("budget") or {}).get("grad_clip") is not None),
                0.0,
            )
        )
        _note = (
            f'<p class="note">全部落在 {_lo:.5f}–{_hi:.5f}。不拉齐的话「谁学得快」量的是量纲，'
            f'不是目标函数的好坏 —— 实测未拉齐时最慢与最快差 <b>20 倍</b>。</p>'
        )
        if _norms:
            _hit = sum(1 for g in _norms if _bound > 0 and g >= _bound - 1e-12)
            _note += (
                f'<p class="note">梯度上界 <b>{_bound:.2f}</b>，而 {len(_norms)} 步里实测最大步范数是 '
                f'<b>{max(_norms):.5f}</b> —— 裁剪介入 <b>{_hit}</b> 次。'
                f'一条从不触发的保险丝与没有保险丝，在行为上无法区分：'
                f'量纲完全由各损失项的 <code>weight</code> 决定。</p>'
            )
        parts.append(_note)
        parts.append("</section>")

    # ---- 期望
    if exp:
        items = exp.get("items", [])
        n_ov = sum(1 for it in items if not it["holds"])
        parts.append(f'<section><h2>七、{len(items)} 条期望：{len(items) - n_ov} 条成立、{n_ov} 条被推翻</h2>')
        parts.append('<ul class="exp">')
        for it in items:
            mark = "✓" if it["holds"] else "✗"
            cls = "ok" if it["holds"] else "bad"
            parts.append(
                f'<li class="{cls}"><b>{mark}</b> <span class="claim">{_esc(it["claim"])}</span>'
                f'<div class="ev">{_esc(it["evidence"])}</div></li>'
            )
        parts.append("</ul>")
        parts.append('<p class="note">被推翻的那几条是报告里最值钱的部分 —— 它们说明这个世界里'
                     '哪条「常识」不成立。</p></section>')

    # ---- 验收
    if acc:
        parts.append('<section><h2>八、验收</h2>')
        parts.append(
            f'<p class="note">门槛 {acc.get("n_gates")} 条、对抗用例 {acc.get("n_cases")} 条，'
            f'失败 <b>{acc.get("n_failed")}</b> 条。'
            f'对抗用例<b>不读产物</b>：它们只吃配置与源码，现场构造、现场跑。</p>'
        )
        parts.append('<div class="scroll"><table><thead><tr><th>门槛</th><th>实测</th><th>要求</th><th></th><th>说明</th></tr></thead><tbody>')
        for g in acc.get("gates", []):
            mark = "✓" if g["ok"] else "✗"
            cls = "ok" if g["ok"] else "bad"
            val = "" if g["value"] is None else f'{g["value"]:.4f}'
            parts.append(
                f'<tr><td class="id">{_esc(g["name"])}</td><td>{val}</td>'
                f'<td>{g["threshold"]:.4f}</td><td class="{cls}"><b>{mark}</b></td>'
                f'<td class="small">{_esc(g["detail"])}</td></tr>'
            )
        parts.append("</tbody></table></div>")
        gs = acc.get("groups", {})
        parts.append(
            '<p class="note">对抗用例分组：'
            + " · ".join(f'{k} {v["n"] - v["n_failed"]}/{v["n"]}' for k, v in sorted(gs.items()))
            + "</p></section>"
        )

    # ---- 血缘
    if lin:
        ok = lin.get("ok")
        parts.append('<section><h2>九、血缘</h2>')
        parts.append(
            f'<p class="note">节点 {len(lin.get("nodes", []))} 个。三条不变量：'
            f'<b>不多</b>（无悬空输入）、<b>不少</b>（产物文件与节点一一对应）、'
            f'<b>无环且从配置可达</b>。检查结果：{"全绿 ✓" if ok else "有问题 ✗"}</p>'
        )
        parts.append("</section>")

    parts.append(
        '<footer>本页零外部资源：没有 CDN、没有外链字体、没有外链脚本。'
        "离线打开完整可读。</footer></div>"
    )

    css = f"""
:root {{ color-scheme: light; }}
* {{ box-sizing: border-box; }}
body {{ margin:0; background:#f1f5f9; color:{INK};
  font: 14px/1.62 -apple-system, "Segoe UI", "Microsoft YaHei", Roboto, sans-serif; }}
.wrap {{ max-width: 1080px; margin: 0 auto; padding: 28px 20px 60px; }}
header {{ background:#fff; border:1px solid {GRID}; border-radius:14px; padding:22px 24px; }}
h1 {{ margin:0 0 6px; font-size: 23px; letter-spacing:.2px; }}
.sub {{ margin:0 0 10px; color:{MUTED}; }}
.digest {{ margin:0; color:{MUTED}; font-size:12.5px; }}
code {{ background:#f1f5f9; border:1px solid {GRID}; border-radius:5px;
  padding:1px 5px; font-family: ui-monospace, Consolas, monospace; font-size:12px; }}
section {{ background:#fff; border:1px solid {GRID}; border-radius:14px;
  padding:20px 24px; margin-top:16px; }}
h2 {{ margin:0 0 14px; font-size:17px; }}
.note {{ color:{MUTED}; font-size:13px; margin:12px 0 0; }}
.small {{ color:{MUTED}; font-size:12px; }}
.cards {{ display:flex; flex-wrap:wrap; gap:12px; }}
.card {{ flex:1 1 170px; background:{PANEL}; border:1px solid {GRID};
  border-radius:11px; padding:12px 14px; }}
.card.alert {{ background:#fff7ed; border-color:#fed7aa; }}
.card .k {{ color:{MUTED}; font-size:12px; }}
.card .v {{ font-size:21px; font-weight:650; margin-top:3px;
  font-family: ui-monospace, Consolas, monospace; }}
.card .n {{ color:{MUTED}; font-size:11.5px; margin-top:4px; }}
.fig {{ margin: 8px 0 4px; }}
.scroll {{ overflow-x:auto; }}
table {{ border-collapse: collapse; width:100%; font-size:12.5px; }}
th, td {{ border-bottom:1px solid {GRID}; padding:6px 9px; text-align:right; }}
th {{ background:{PANEL}; color:{MUTED}; font-weight:600; text-align:right; }}
th:first-child, td:first-child, th:last-child, td:last-child {{ text-align:left; }}
td.id {{ font-family: ui-monospace, Consolas, monospace; }}
.tag {{ font-size:11px; padding:1px 7px; border-radius:99px; }}
.tag.offline {{ background:#e0f2fe; color:#075985; }}
.tag.online {{ background:#ffedd5; color:#9a3412; }}
.ok {{ color:{GOOD}; }} .bad {{ color:{BAD}; }} .mid {{ color:{WARN}; }}
ul.warn {{ margin:12px 0 0; padding-left:20px; color:{WARN}; font-size:13px; }}
ul.exp {{ list-style:none; margin:0; padding:0; }}
ul.exp li {{ border-left:3px solid {GRID}; padding:8px 0 8px 12px; margin-bottom:6px; }}
ul.exp li.ok {{ border-left-color:{GOOD}; }}
ul.exp li.bad {{ border-left-color:{BAD}; }}
.claim {{ font-size:13.5px; }}
.ev {{ color:{MUTED}; font-size:12.5px; margin-top:3px; }}
.six {{ display:flex; flex-direction:column; gap:5px; margin:12px 0; }}
.kv {{ display:flex; gap:10px; align-items:baseline; font-size:12.5px; }}
.kv span {{ min-width:140px; color:{MUTED}; font-family: ui-monospace, Consolas, monospace; }}
footer {{ color:{MUTED}; font-size:12px; text-align:center; margin-top:22px; }}
"""
    return (
        "<!DOCTYPE html>\n<html lang=\"zh-CN\">\n<head>\n<meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
        "<title>RLFactory · 多算法对比</title>\n<style>" + css + "</style>\n</head>\n<body>\n"
        + "\n".join(parts)
        + "\n</body>\n</html>\n"
    )
