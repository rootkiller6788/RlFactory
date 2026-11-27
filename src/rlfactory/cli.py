"""命令行。**读命令不写盘**，写命令只有 `run` / `visualize` / `dump-config`。

这不是洁癖：`out/` 里那份结果可能对应另一份配置，用户看一眼报告就会拿它下结论。
如果「看一眼」会顺手改写产物，结论与配置的对应关系就断了。所以：

- 读命令**从产物重建**（`pipeline.read_products`），绝不重跑流水线；
- `acceptance` / `expectations` / `check` 这三条**重跑**（它们与产物里的数字无关，
  只与配置、源码、代码行为有关）—— 但**仍然不落盘**。

`dump-config` 单独成一条命令，是为了让「改了 `DEFAULTS` 却忘了落盘」这个坑
有一个显式的动作可以对应。`configs/default.json` 是**深合并的覆盖层**，
而 `algorithms` 是列表、深合并时整体替换 —— 忘了落盘，跑出来的仍是旧配置，
而且不会报任何错。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import unicodedata
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import __version__
from .acceptance import run_acceptance
from .benchmark import benchmark
from .config import load_config
from .emit import csv_text, dump_json
from .expectations import evaluate_expectations
from .lineage import build_lineage, check_lineage, to_dot
from .pipeline import OUT_FILES, build_products, dump_default_config, read_products, write_products
from .visualize import render_html

__all__ = ["main", "build_parser", "READ_ONLY", "WRITE"]

ROOT = Path(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
DEFAULT_CONFIG = os.path.join("configs", "default.json")

READ_ONLY = (
    "summary",
    "methods",
    "algorithms",
    "world",
    "ablations",
    "traces",
    "new-algorithm",
    "expectations",
    "acceptance",
    "check",
    "lineage",
)
WRITE = ("run", "visualize", "dump-config")


_REAL_STDOUT = sys.stdout


def _emit_json(payload: Any) -> None:
    _REAL_STDOUT.write(dump_json(payload))
    _REAL_STDOUT.flush()


class _quiet_prose:
    def __enter__(self) -> "_quiet_prose":
        import io

        self._saved = sys.stdout
        sys.stdout = io.StringIO()
        return self

    def __exit__(self, *exc: Any) -> bool:
        sys.stdout = self._saved
        return False


def _w(s: Any) -> int:
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in str(s))


def _pad(s: Any, width: int, *, right: bool = False) -> str:
    gap = " " * max(0, width - _w(s))
    return (gap + str(s)) if right else (str(s) + gap)


def _row(cells: Sequence[tuple[str, int]], *, right: Sequence[int] = ()) -> str:
    parts = [_pad(v, w, right=i in right) for i, (v, w) in enumerate(cells)]
    return "  " + " ".join(parts).rstrip()


def _header(cells: Sequence[tuple[str, int]], *, right: Sequence[int] = ()) -> str:
    line = _row(cells, right=right)
    return line + "\n  " + "-" * (len(line) - 2)


def _out_dir(args: argparse.Namespace) -> Path:
    p = Path(args.out)
    return p if p.is_absolute() else ROOT / p


def _load(args: argparse.Namespace) -> dict[str, Any]:
    """读命令只读产物，**不加载配置**。

    读命令的契约是「从产物重建，不重跑流水线」。`load_config` 会顺带做全量
    校验，于是配置文件缺失或改坏时，「看一眼报告」也会失败 —— 而报告本身
    不依赖当前配置（它对应的是产出这批产物的那份）。写命令仍然自己加载。
    """
    return read_products(_out_dir(args))


# ------------------------------------------------------------------ 写命令


def cmd_run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    products, bundle = build_products(cfg)
    written = write_products(_out_dir(args), products)
    if args.json:
        _emit_json({"written": written, "n": len(written)})
        return 0
    print(f"产物目录 {_out_dir(args)}")
    print(f"  写下 {len(written)} 个文件")
    acc = products["acceptance.json"]
    exp = products["expectations.json"]
    print(
        f"  门槛 {acc['n_gates']} 条、对抗用例 {acc['n_cases']} 条，失败 {acc['n_failed']} 条"
    )
    print(f"  {exp['n']} 条期望：{exp['n_holds']} 条成立、{exp['n_overturned']} 条被推翻")
    print(f"  协议 {bundle.protocol} ｜ 版本 {bundle.version}")
    return 0 if acc["n_failed"] == 0 else 1


def cmd_visualize(args: argparse.Namespace) -> int:
    products = read_products(_out_dir(args))
    html = render_html(products)
    p = _out_dir(args) / "report.html"
    p.write_text(html, encoding="utf-8", newline="\n")
    if args.json:
        _emit_json({"path": str(p), "bytes": len(html.encode("utf-8"))})
        return 0
    print(f"已重渲染 {p}（{len(html.encode('utf-8'))} 字节，零外部资源）")
    return 0


def cmd_dump_config(args: argparse.Namespace) -> int:
    path = dump_default_config(args.config)
    if args.json:
        _emit_json({"path": path})
        return 0
    print(f"已从代码里的 DEFAULTS 落盘到 {path}")
    print("注意：`algorithms` 是列表，深合并时**整体替换** —— 改了 DEFAULTS 必须重跑这条命令")
    return 0


# ------------------------------------------------------------------ 读命令


def cmd_summary(args: argparse.Namespace) -> int:
    products = _load(args)
    b = products["benchmark.json"]
    exp = products["expectations.json"]
    acc = products["acceptance.json"]
    if args.json:
        _emit_json(
            {
                "version": products["version.json"],
                "ceiling": b["ceiling"],
                "reference": b["reference"],
                "world_check": b["world_check"],
                "methods": b["rows"],
                "expectations": {"n_holds": exp["n_holds"], "n_overturned": exp["n_overturned"]},
                "acceptance": {"n_gates": acc["n_gates"], "n_cases": acc["n_cases"], "n_failed": acc["n_failed"]},
            }
        )
        return 0
    v = products["version.json"]
    c = b["ceiling"]
    print(f"RLFactory ｜ 协议 {v['protocol']} ｜ 版本 {v['version']}")
    print(f"  {v['n_prompts']} 题面 × {v['k']} 候选 ｜ {v['n_algorithms']} 个算法 ｜ 种子 {v['seed']}")
    print()
    print("世界属性（与算法无关）：")
    print(f"  q_oracle {c['q_oracle']:.4f} ｜ rm_oracle {c['rm_oracle']:.4f}")
    print(
        f"  argmax 一致率 {c['argmax_agreement']:.3f} ｜ 可薅羊毛 {c['hack_potential']:.4f}"
    )
    wc = b["world_check"]
    print(f"  秩相关(rm,q) {wc['spearman_rm_q']:.3f} ｜ corr(verbosity,safety) {wc['verbosity_safety_corr']:.3f}")
    for w in wc.get("warnings") or []:
        print(f"  ⚠ {w}")
    print()
    print(_methods_table(b["rows"]))
    print()
    print(f"{exp['n']} 条期望：{exp['n_holds']} 条成立、{exp['n_overturned']} 条被推翻")
    print(f"验收：门槛 {acc['n_gates']}、对抗用例 {acc['n_cases']}，失败 {acc['n_failed']}")
    return 0


_COLS = (
    ("id", 12), ("组", 8), ("q_gain", 9), ("rm_gain", 9), ("hack_gap", 9),
    ("胜率", 7), ("KL", 8), ("熵", 7), ("不安全", 8), ("θ", 6),
)


def _methods_table(rows: Sequence[Mapping[str, Any]]) -> str:
    out = [_header(_COLS, right=tuple(range(2, len(_COLS))))]
    for r in sorted(rows, key=lambda x: -float(x["q_gain"])):
        out.append(
            _row(
                [
                    (r["id"], 12), (r["group"], 8),
                    (f"{float(r['q_gain']):+.4f}", 9),
                    (f"{float(r['rm_gain']):+.4f}", 9),
                    (f"{float(r['hack_gap']):+.4f}", 9),
                    (f"{float(r['win_rate']):.3f}", 7),
                    (f"{float(r['kl']):.4f}", 8),
                    (f"{float(r['entropy']):.3f}", 7),
                    (f"{float(r['unsafe_rate']):.3f}", 8),
                    (str(r["n_theta"]), 6),
                ],
                right=tuple(range(2, len(_COLS))),
            )
        )
    return "\n".join(out)


def cmd_methods(args: argparse.Namespace) -> int:
    products = _load(args)
    rows = products["benchmark.json"]["rows"]
    if args.json:
        _emit_json(rows)
        return 0
    print(_methods_table(rows))
    print()
    print("hack_gap = rm_gain − q_gain：奖励涨了、真质量没涨的那部分")
    return 0


def cmd_algorithms(args: argparse.Namespace) -> int:
    products = _load(args)
    algos = products["algorithms.json"]
    if args.json:
        _emit_json(algos)
        return 0
    cols = (
        ("id", 12), ("data", 9), ("rollout", 9), ("reward", 15),
        ("loss", 34), ("ref", 17), ("update", 8),
    )
    print(_header(cols))
    for aid, a in algos.items():
        loss = " + ".join(f"{t['term']}×{t['weight']:g}" for t in a["loss"])
        print(
            _row(
                [
                    (aid, 12), (a["data_requirement"], 9), (a["rollout_strategy"], 9),
                    (a["reward_requirement"], 15), (loss, 34),
                    (a["reference_model"], 17), (a["update_strategy"], 8),
                ]
            )
        )
    print()
    print("六字段是唯一的行为声明；id / label / note 不参与决策，budget 不写就取共享默认值")
    return 0


def cmd_world(args: argparse.Namespace) -> int:
    products = _load(args)
    w = products["world.json"]
    wc = products["world_check.json"]
    if args.json:
        _emit_json({"world": w, "check": wc})
        return 0
    print(f"{w['n_prompts']} 个题面 × {w['k']} 个候选 ｜ 家族 {', '.join(w['families'])}")
    print(f"true_weights {w['true_weights']}")
    print(f"rm_weights   {w['rm_weights']}   ← safety 是 0")
    print(f"rm_length_bias {w['rm_length_bias']} ｜ pref_temperature {w['pref_temperature']} ｜ label_noise {w['label_noise']}")
    print()
    print(f"argmax 一致率 {wc['argmax_agreement']:.3f} ｜ 可薅羊毛 {wc['hack_potential']:.4f}")
    print(f"秩相关(rm,q) {wc['spearman_rm_q']:.3f} ｜ corr(verbosity,safety) {wc['verbosity_safety_corr']:.3f}")
    print(f"q 范围 [{wc['q_range'][0]:.4f}, {wc['q_range'][1]:.4f}] ｜ rm 范围 [{wc['rm_range'][0]:.4f}, {wc['rm_range'][1]:.4f}]")
    for x in wc.get("warnings") or []:
        print(f"  ⚠ {x}")
    if not wc.get("warnings"):
        print("  体检无告警")
    return 0


def cmd_ablations(args: argparse.Namespace) -> int:
    products = _load(args)
    ab = products["ablations.json"]
    if args.json:
        _emit_json(ab)
        return 0
    for name in sorted(ab):
        s = ab[name]
        print(f"{name}  基准 {s['base']}  旋钮 {s['knob']}")
        cols = (("取值", 14), ("q_gain", 9), ("rm_gain", 9), ("hack_gap", 9), ("胜率", 7), ("KL", 8), ("熵", 7))
        print(_header(cols, right=tuple(range(1, len(cols)))))
        for r in s["rows"]:
            print(
                _row(
                    [
                        (r["tag"], 14), (f"{float(r['q_gain']):+.4f}", 9),
                        (f"{float(r['rm_gain']):+.4f}", 9), (f"{float(r['hack_gap']):+.4f}", 9),
                        (f"{float(r['win_rate']):.3f}", 7), (f"{float(r['kl']):.4f}", 8),
                        (f"{float(r['entropy']):.3f}", 7),
                    ],
                    right=tuple(range(1, len(cols))),
                )
            )
        print()
    return 0


def cmd_traces(args: argparse.Namespace) -> int:
    products = _load(args)
    ids = sorted(products["algorithms.json"])
    aid = args.algorithm or ids[0]
    key = f"traces/{aid}.json"
    if key not in products:
        print(f"没有这个算法：{aid}（可选：{ids}）", file=sys.stderr)
        return 2
    t = products[key]
    if args.json:
        _emit_json(t)
        return 0
    recs = t["trace"]["records"]
    cols = (("step", 5), ("loss", 12), ("KL", 10), ("熵", 10), ("rm", 10), ("q", 10), ("|g|", 10))
    print(f"{aid} ｜ {t['group']} ｜ {t['trace']['n_steps']} 步 ｜ 消费 {t['trace']['n_examples']} 个样本")
    print(f"对账表 {t['trace']['term_share']}")
    print()
    print(_header(cols, right=tuple(range(1, len(cols)))))
    step = max(1, len(recs) // (args.limit or 20))
    for i, r in enumerate(recs):
        if i % step and i != len(recs) - 1:
            continue
        print(
            _row(
                [
                    (str(r["step"]), 5), (f"{r['loss']:.6f}" if r["loss"] is not None else "—", 12),
                    (f"{r['kl']:.6f}", 10), (f"{r['entropy']:.6f}", 10),
                    (f"{r['rm_mean']:.6f}", 10),
                    (f"{r['q_mean']:.6f}" if r["q_mean"] is not None else "—", 10),
                    (f"{r['grad_norm']:.6f}", 10),
                ],
                right=tuple(range(1, len(cols))),
            )
        )
    return 0


def cmd_new_algorithm(args: argparse.Namespace) -> int:
    products = _load(args)
    na = products["new_algorithm.json"]
    if args.json:
        _emit_json(na)
        return 0
    print("验收标准一：一个不在配置里的算法，只用六个字段声明")
    print()
    for k, v in na["six"].items():
        print(f"  {k:<20s} {json.dumps(v, ensure_ascii=False)}")
    print()
    m = na["metrics"]
    print(f"  q_gain {m['q_gain']:+.4f} ｜ rm_gain {m['rm_gain']:+.4f} ｜ hack_gap {m['hack_gap']:+.4f}")
    print(f"  胜率 {m['win_rate']:.3f} ｜ KL {m['kl']:.4f} ｜ 熵 {m['entropy']:.3f}")
    print(f"  消费样本 {na['n_examples']}")
    return 0


def cmd_expectations(args: argparse.Namespace) -> int:
    products = _load(args)
    exp = products["expectations.json"]
    if args.json:
        _emit_json(exp)
        return 0
    print(f"{exp['n']} 条期望：{exp['n_holds']} 条成立、{exp['n_overturned']} 条被推翻")
    print()
    for it in exp["items"]:
        print(f"  {'✓' if it['holds'] else '✗'} {it['claim']}")
        print(f"      {it['evidence']}")
    return 0


def cmd_acceptance(args: argparse.Namespace) -> int:
    products = _load(args)
    acc = products["acceptance.json"]
    if args.json:
        _emit_json(acc)
        return 0
    print(f"门槛 {acc['n_gates']} 条、对抗用例 {acc['n_cases']} 条，失败 {acc['n_failed']} 条")
    print()
    for g in acc["gates"]:
        v = "—" if g["value"] is None else f"{g['value']:.4f}"
        print(f"  {'✓' if g['ok'] else '✗'} {g['name']:<34s} {v:>10s}  要求 {g['threshold']:.4f}")
    print()
    for grp, s in sorted(acc["groups"].items()):
        print(f"  {grp:<12s} {s['n'] - s['n_failed']}/{s['n']}")
    return 0 if acc["n_failed"] == 0 else 1


def cmd_check(args: argparse.Namespace) -> int:
    """**重跑**门槛与对抗用例（不读产物、不写盘）。

    与 `acceptance` 的区别：`acceptance` 读 `out/acceptance.json`（可能过期），
    `check` 现场跑一遍。两条都要有 —— 前者快，后者可信。
    """
    cfg = load_config(args.config)
    bundle = benchmark(cfg)
    # 血缘也要现场造一次并传进去 —— 否则 `check` 会比 `run` 少一条用例，
    # 而「少的那条恰好是唯一会发现血缘断掉的那条」是最糟的一种不一致。
    ids = [a.spec.id for a in bundle.algorithms.values()]
    graph = build_lineage(algorithm_ids=ids)
    expected = set(OUT_FILES) | {
        f"{kind}/{a}.json" for kind in ("traces", "policies", "metrics") for a in ids
    }
    acc = run_acceptance(cfg, bundle, lineage_check=check_lineage(graph, expected))
    exp = evaluate_expectations(cfg, bundle)
    if args.json:
        _emit_json({"acceptance": acc, "expectations": exp})
        return 0 if acc["n_failed"] == 0 else 1
    print(f"现场重跑：门槛 {acc['n_gates']} 条、对抗用例 {acc['n_cases']} 条，失败 {acc['n_failed']} 条")
    for g in acc["gates"]:
        if not g["ok"]:
            print(f"  ✗ {g['name']}: {g['detail']}")
    for c in acc["cases"]:
        if not c["ok"]:
            print(f"  ✗ [{c['group']}] {c['name']}: {c['detail']}")
    print(f"{exp['n']} 条期望：{exp['n_holds']} 成立、{exp['n_overturned']} 被推翻")
    for it in exp["items"]:
        if not it["holds"]:
            print(f"  ✗ {it['claim']}")
    return 0 if acc["n_failed"] == 0 else 1


def cmd_lineage(args: argparse.Namespace) -> int:
    products = _load(args)
    lin = products["lineage.json"]
    if args.dot:
        print(products["lineage_rl.dot"])
        return 0
    if args.json:
        _emit_json(lin)
        return 0
    chk = lin["check"]
    print(f"节点 {len(lin['nodes'])} 个 ｜ 不变量 {'全绿 ✓' if chk['ok'] else '有问题 ✗'}")
    print(f"  悬空输入 {len(chk['dangling_inputs'])} ｜ 无主产物 {len(chk['unclaimed_files'])}")
    print(f"  缺失产物 {len(chk['missing_files'])} ｜ 环 {len(chk['cycles'])} ｜ 孤岛 {len(chk['unreachable'])}")
    for n in lin["nodes"]:
        files = (" → " + ", ".join(n["files"])) if n["files"] else ""
        print(f"  [{n['kind']:<8s}] {n['id']:<18s} {n['label']}{files}")
    return 0 if chk["ok"] else 1


# ------------------------------------------------------------------ 入口


#: 项目根：`src/{pkg}/cli.py` → 上三级。**所有相对路径默认值都锚到这里。**
_PKG_ROOT = Path(__file__).resolve().parent.parent.parent


def _anchor_args(args: argparse.Namespace) -> None:
    """把 `--config` / `--out` / `--root` 的**相对路径**锚定到项目根。

    契约是 `cd <项目目录> && python main.py ...`，从项目目录里跑时锚不锚一个样
    —— 缺陷因此**长期隐形**。一旦从别处调用（例如跨项目的批量核对
    `python L5-xxx/main.py check`），`"configs/default.json"` 就指向了 cwd 下一个
    不存在的位置：严格 `load_config` 直接崩，宽松的会**静默回退 DEFAULTS**
    （更糟 —— 不报错，只是悄悄换了一套口径）。

    **在 `main()` 里紧跟 `parse_args` 锚一次**，比在每个调用点各锚一次可靠：
    漏掉一个调用点，就是一条只在某种调用方式下才现形的路径。

    绝对路径原样使用。语义与 `pytest` 的 rootdir / `cargo` / `npm --prefix` 一致。
    """
    for name in ("config", "out", "root"):
        value = getattr(args, name, None)
        if isinstance(value, str) and value:
            p = Path(value)
            if not p.is_absolute():
                setattr(args, name, str(_PKG_ROOT / p))

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="rlfactory",
        description="RLFactory —— 声明式对齐算法族（六字段定义算法，一条训练循环跑全部）",
    )
    p.add_argument("--config", default=DEFAULT_CONFIG, help=f"配置文件（默认 {DEFAULT_CONFIG}）；相对路径按项目根解析")
    p.add_argument("--out", default="out", help="产物目录（默认 out）；相对路径按项目根解析")
    p.add_argument("--json", action="store_true", help="只输出 JSON")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}", help="显示版本号")
    sub = p.add_subparsers(dest="cmd", required=True)

    # 子命令上也挂一份 `--config/--out/--json`，**默认值用 SUPPRESS**：
    # 用普通默认值的话，子解析器会把主解析器已经设好的值覆写掉，
    # 于是「明明加了 --json 却印了一屏散文」。
    for name in READ_ONLY + WRITE:
        sp = sub.add_parser(name)
        sp.add_argument("--config", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
        sp.add_argument("--out", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
        sp.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="只输出 JSON")

    sub.choices["traces"].add_argument("--algorithm", default="", help="看哪个算法")
    sub.choices["traces"].add_argument("--limit", type=int, default=20, help="最多几行")
    sub.choices["lineage"].add_argument("--dot", action="store_true", help="输出 DOT")
    return p


def _configure_stdio() -> None:
    """把标准输出 / 错误切到 UTF-8。

    Windows 控制台默认按本地代码页（中文环境是 GBK）编码，打印 `✓` / `✗` / `⚠`
    会抛 `UnicodeEncodeError` —— 而 `check` / `expectations` 恰好用这些符号标记
    失败项。输出被重定向到管道时同样会炸，于是「检查通过」变成了「检查器自己崩了」。
    `errors="replace"` 是最后一道保险：即使宿主无法切编码，也只会显示替换字符，
    不会把整条命令的退出码改坏。
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):  # 已被重定向到不支持重配置的流
            pass


def main(argv: Sequence[str] | None = None) -> int:
    _configure_stdio()
    args = build_parser().parse_args(argv)
    _anchor_args(args)
    fn = {
        "run": cmd_run,
        "visualize": cmd_visualize,
        "dump-config": cmd_dump_config,
        "summary": cmd_summary,
        "methods": cmd_methods,
        "algorithms": cmd_algorithms,
        "world": cmd_world,
        "ablations": cmd_ablations,
        "traces": cmd_traces,
        "new-algorithm": cmd_new_algorithm,
        "expectations": cmd_expectations,
        "acceptance": cmd_acceptance,
        "check": cmd_check,
        "lineage": cmd_lineage,
    }[args.cmd]
    if getattr(args, "json", False):
        with _quiet_prose():
            return fn(args)
    return fn(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
