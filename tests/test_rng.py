"""`rng.py` 是可复现性的地基：同种子逐位相同，不同种子（或不同成分）必须不同。"""
from __future__ import annotations

import math

from rlfactory.rng import Rng, canonical_json, derive_seed


def _draw(seed: int | str) -> tuple[list[float], list[int]]:
    r = Rng(seed)
    floats = [r.random() for _ in range(8)] + [r.normal() for _ in range(6)]
    ints = r.shuffled(list(range(10)))
    return floats, ints


def test_same_seed_is_bit_identical() -> None:
    assert _draw(1234) == _draw(1234)
    assert _draw("annotation") == _draw("annotation")


def test_different_seed_changes_stream() -> None:
    assert _draw(1234) != _draw(5678)


def test_derive_seed_does_not_collide_on_concatenation() -> None:
    # 没有分隔符时 ("ab", "c") 与 ("a", "bc") 会拼成同一个字符串。
    assert derive_seed("ab", "c") != derive_seed("a", "bc")


def test_canonical_json_ignores_dict_order() -> None:
    assert canonical_json({"a": 1, "b": 2}) == canonical_json({"b": 2, "a": 1})


def test_shuffled_returns_new_list_and_keeps_elements() -> None:
    src = list(range(20))
    out = Rng(7).shuffled(src)
    assert out is not src
    assert sorted(out) == src


def test_sample_beyond_length_returns_everything() -> None:
    out = Rng(9).sample(["a", "b", "c"], 99)
    assert sorted(out) == ["a", "b", "c"]


def test_bootstrap_allows_repeats() -> None:
    out = Rng(11).bootstrap([1], 5)
    assert out == [1, 1, 1, 1, 1]


def test_dirichlet1_is_on_simplex() -> None:
    xs = Rng(13).dirichlet1(5)
    assert len(xs) == 5
    assert all(x > 0 for x in xs)
    assert math.isclose(math.fsum(xs), 1.0)
