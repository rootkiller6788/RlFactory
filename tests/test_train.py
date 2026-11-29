"""`train.clip_grad` 的 `rows` 快路径与全量计算逐位一致。"""
from __future__ import annotations

from rlfactory.train import clip_grad


def test_clip_grad_with_rows_matches_full() -> None:
    grad = [[0.3, -0.4, 0.5], [0.0, 0.0, 0.0]]
    full = clip_grad(grad, 0.1)
    part = clip_grad(grad, 0.1, rows=(0,))
    assert part == full
    # 确实触发了裁剪：第一行被缩小
    assert full[0] != grad[0]


def test_clip_grad_returns_input_when_under_bound() -> None:
    grad = [[0.01, 0.0], [0.0, 0.0]]
    assert clip_grad(grad, 1.0) is grad
