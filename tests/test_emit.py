"""`emit.py` 的三条硬约定：`None` ≠ `0`、换行一律 `\\n`、JSON 稳定且合法。"""
from __future__ import annotations

import json

import pytest

from rlfactory.emit import cell, csv_text, dump_json


def test_cell_distinguishes_none_from_zero() -> None:
    assert cell(None) == ""
    assert cell(0) == "0"
    assert cell(0.0) == "0"
    assert cell(float("nan")) == ""
    assert cell(float("inf")) == ""


def test_csv_text_uses_lf_only() -> None:
    text = csv_text(["a", "b"], [[1, 2], [3, 4]])
    assert "\r" not in text
    assert text.endswith("\n")


def test_csv_text_escapes_quotes_commas_and_newlines() -> None:
    text = csv_text(["x"], [['a,b'], ['a"b'], ["a\nb"]])
    assert '"a,b"' in text
    assert '"a""b"' in text
    assert '"a\nb"' in text


def test_dump_json_is_sorted_and_utf8() -> None:
    text = dump_json({"b": 1, "a": "中文"})
    assert text.index('"a"') < text.index('"b"')
    assert "中文" in text
    assert text.endswith("\n")
    assert json.loads(text) == {"a": "中文", "b": 1}


def test_dump_json_rejects_nan() -> None:
    with pytest.raises(ValueError):
        dump_json({"x": float("nan")})
