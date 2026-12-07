"""`policy.py` 的 softmax 稳定性、不可变 step、以及唯一一次反向传播。"""
from __future__ import annotations

import math

from rlfactory.policy import Policy


def _policy() -> Policy:
    return Policy([[0.2, -0.4, 0.1], [1.0, 0.0, -1.0]])


def test_softmax_sums_to_one() -> None:
    p = _policy()
    for row in range(p.n_prompts):
        assert math.isclose(math.fsum(p.probs(row)), 1.0)


def test_softmax_is_stable_at_extreme_logits() -> None:
    p = Policy([[1000.0, -1000.0, 0.0]])
    probs = p.probs(0)
    assert all(math.isfinite(x) for x in probs)
    assert math.isclose(math.fsum(probs), 1.0)


def test_log_probs_match_log_of_probs() -> None:
    p = _policy()
    for row in range(p.n_prompts):
        for lp, pr in zip(p.log_probs(row), p.probs(row)):
            assert math.isclose(lp, math.log(pr))


def test_step_returns_new_policy_without_mutating_original() -> None:
    p = _policy()
    before = [list(row) for row in p.theta]
    grad = [[0.01, -0.02, 0.03], [-0.04, 0.05, -0.06]]
    q = p.step(grad, lr=0.1)
    assert q is not p
    assert p.theta == before
    assert q.theta != p.theta


def test_grad_from_logpi_uses_softmax_backward() -> None:
    p = _policy()
    g = [[0.3, -0.1, 0.2], [0.0, 0.4, -0.2]]
    out = p.grad_from_logpi(g)
    for row in range(p.n_prompts):
        total = math.fsum(g[row])
        probs = p.probs(row)
        expected = [g[row][j] - probs[j] * total for j in range(p.k)]
        assert out[row] == expected


def test_grad_from_logpi_is_zero_sum_per_row() -> None:
    # π 的 softmax 反向必落在 θ 的零和子空间：Σ_j ∂L/∂θ_pj = 0。
    p = _policy()
    out = p.grad_from_logpi([[0.3, -0.1, 0.2], [0.7, 0.1, -0.2]])
    for row in out:
        assert math.isclose(math.fsum(row), 0.0, abs_tol=1e-15)


def test_entropy_of_uniform_distribution_is_log_k() -> None:
    p = Policy([[0.0, 0.0, 0.0, 0.0]])
    assert math.isclose(p.entropy(0), math.log(4))


def test_kl_to_self_is_zero() -> None:
    p = _policy()
    for row in range(p.n_prompts):
        assert math.isclose(p.kl(row, p), 0.0, abs_tol=1e-15)


def test_log_probs_is_cached_but_returns_a_copy() -> None:
    # 缓存是内部实现；调用方拿到的必须是独立列表，改它不能污染缓存。
    p = _policy()
    a = p.log_probs(0)
    b = p.log_probs(0)
    assert a == b and a is not b
    a[0] = 999.0
    assert p.log_probs(0) == b


def test_probs_is_exp_of_log_probs_bitwise() -> None:
    # 缓存实现把 `probs` 从 `log_probs` 取 exp；必须与 `softmax(θ)` 逐位一致。
    p = _policy()
    for row in range(p.n_prompts):
        assert p.probs(row) == [math.exp(x) for x in p.log_probs(row)]


def test_grad_from_logpi_keeps_all_zero_rows_at_zero() -> None:
    # 全零行（非批次题面）跳过 probs 后，输出仍必须是精确的 0。
    p = _policy()
    row = [0.3, -0.1, 0.2]
    out = p.grad_from_logpi([row, [0.0, 0.0, 0.0]])
    assert out[1] == [0.0, 0.0, 0.0]
    total = math.fsum(row)
    pr = p.probs(0)
    assert out[0] == [row[j] - pr[j] * total for j in range(3)]


def test_step_with_rows_matches_full_step() -> None:
    # rows 只跳过「加 0」的行，结果必须与整表 step 逐位相同。
    p = _policy()
    grad = [[0.01, -0.02, 0.03], [0.0, 0.0, 0.0]]
    full = p.step(grad, 0.1, ascent=False)
    part = p.step(grad, 0.1, ascent=False, rows=(0,))
    assert part.theta == full.theta
    assert p.theta == _policy().theta  # 原对象仍未被改


def test_grad_norm_with_rows_matches_full() -> None:
    p = _policy()
    grad = [[0.3, -0.1, 0.2], [0.0, 0.0, 0.0]]
    assert p.grad_norm(grad, rows=(0,)) == p.grad_norm(grad)


def test_cached_views_are_the_internal_cache() -> None:
    # 只读视图必须就是缓存本身（重复访问返回同一对象），且值与公开方法一致。
    p = _policy()
    lp = p.log_probs_cached(0)
    assert lp is p.log_probs_cached(0)
    assert lp == p.log_probs(0)
    pr = p.probs_cached(0)
    assert pr is p.probs_cached(0)
    assert pr == p.probs(0)
    assert pr == [math.exp(x) for x in lp]


def test_public_probs_returns_independent_copy() -> None:
    p = _policy()
    a = p.probs(0)
    b = p.probs(0)
    assert a == b and a is not b
    a[0] = 123.0
    assert p.probs(0) == b
    assert p.probs_cached(0) == b
