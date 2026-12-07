"""损失原语的两条结构性保证。

1. `TermContext.new_grad()` / `evaluate_term` 产生的缓冲里，非批次行共享
   同一个零行 —— 损失项只许写 `ctx.rows`。
2. `GradBuffer.scale(rows=...)` 只缩放下笔过的行，共享零行保持为零。
"""
from __future__ import annotations

from rlfactory.objectives import LossTerm, TermContext, evaluate_term
from rlfactory.policy import Policy
from rlfactory.rng import Rng


def _ctx(*, rows: tuple[int, ...] = (0, 2), n: int = 5, k: int = 4) -> TermContext:
    rng = Rng(11)
    return TermContext(
        policy=Policy([[rng.normal() for _ in range(k)] for _ in range(n)]),
        n_prompts=n,
        k=k,
        rows=rows,
        ref=Policy([[rng.normal() for _ in range(k)] for _ in range(n)]),
        chosen={r: (r % k,) for r in rows},
        pairs=[(r, (r + 1) % k, (r + 2) % k) for r in rows],
    )


def test_new_grad_shares_zero_rows_outside_batch() -> None:
    ctx = _ctx()
    g = ctx.new_grad()
    assert g.data[1] is g.data[3] is g.data[4]
    assert g.data[1] == [0.0] * ctx.k
    assert g.data[0] is not g.data[1]
    assert g.data[2] is not g.data[1]


def test_terms_only_write_batch_rows() -> None:
    cases = (
        ("sft_nll", {}),
        ("pref_logsig", {"beta": 0.5}),
        ("kl_penalty", {}),
        ("entropy_bonus", {}),
    )
    for name, params in cases:
        ctx = _ctx()
        _, g = evaluate_term(name, ctx, LossTerm(name, 1.0, params))
        # 非批次行仍共享零行、且没有被写过
        assert g.data[1] is g.data[3] is g.data[4], name
        assert g.data[1] == [0.0] * ctx.k, name
        # 批次行确实拿到了梯度
        assert any(g.data[0]) and any(g.data[2]), name


def test_scale_rows_leaves_shared_zero_rows_untouched() -> None:
    ctx = _ctx()
    g = ctx.new_grad()
    g.data[0][0] = 1.0
    g.scale(0.5, rows=ctx.rows)
    assert g.data[0][0] == 0.5
    assert g.data[1] == [0.0] * ctx.k
    assert g.data[3] is g.data[1]
