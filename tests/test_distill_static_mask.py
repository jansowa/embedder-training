"""Masks of a static query table: the rare-token rows are found from the table and only their generic slots go (CPU, tiny)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from distill.static_mask import find_generic, mask_table  # noqa: E402
from distill.static_query import StaticSparseQueryEncoder  # noqa: E402

BOS, EOS, DOT, NUM, COMMA = 0, 2, 5, 6, 7


def make_table() -> StaticSparseQueryEncoder:
    rows, k, dim = 24, 4, 24
    idx = torch.zeros(rows, k, dtype=torch.long)
    val = torch.zeros(rows, k)
    mask = torch.zeros(rows, k, dtype=torch.bool)

    def put(row: int, slots: list[tuple[int, float]]) -> None:
        for j, (d, w) in enumerate(slots):
            idx[row, j], val[row, j], mask[row, j] = d, w, True

    for r in range(8, 14):  # frequent tokens: own dim + a neighbour
        put(r, [(r, 1.0), (r + 1, 0.5)])
    put(9, [(9, 1.0), (DOT, 0.4)])  # a frequent token with one generic dim only: not a rare row
    for r in range(14, 20):  # rare tokens: the teacher's answer to <s> t </s>
        put(r, [(BOS, 1.8), (NUM, 1.6), (DOT, 1.5), (r, 0.3)])
    put(19, [(NUM, 1.6), (DOT, 1.5), (COMMA, 0.6), (19, 0.3)])  # its <s> slot was pruned
    put(EOS, [(DOT, 0.39), (11, 0.2)])
    put(DOT, [(DOT, 1.2), (12, 0.5)])  # the row of the input token ".": not a special row
    phrases = [(8, 9), (10, 11)]
    put(22, [(BOS, 1.0), (NUM, 1.0), (DOT, 1.0)])  # a phrase row is never a rare-token row
    put(23, [(10, 0.7)])
    return StaticSparseQueryEncoder(idx, val, dim, mask, phrases=phrases, phrase_max_words=2, base_rows=22, meta={"tokens_isolated": 6})


def junk_dims(dim: int = 24) -> torch.Tensor:
    junk = torch.zeros(dim, dtype=torch.bool)
    junk[[BOS, 1, EOS, 3, DOT, COMMA]] = True
    return junk


def test_rare_rows_and_generic_dims_are_found_from_the_table():
    rare, generic, n_anchor = find_generic(make_table(), BOS)
    assert n_anchor == 5
    assert sorted(generic.tolist()) == [BOS, DOT, NUM]
    assert torch.nonzero(rare).flatten().tolist() == [14, 15, 16, 17, 18]
    rare2, _, _ = find_generic(make_table(), BOS, min_generic=2)
    assert torch.nonzero(rare2).flatten().tolist() == [14, 15, 16, 17, 18, 19]


def test_iso_drops_only_the_generic_slots_of_the_rare_rows():
    table = make_table()
    masked, info = mask_table(table, "iso", BOS, [BOS, 1, EOS, 3], junk_dims(), min_generic=2)
    assert info["rare_token_rows"] == 6 and info["slots_dropped"] == 5 * 3 + 2 and info["rows_emptied"] == 0
    after = masked.active_slot_mask()
    for r in range(14, 20):
        assert masked.indices[r][after[r]].tolist() == ([r] if r < 19 else [COMMA, 19])
    assert torch.equal(after[:14], table.active_slot_mask()[:14]) and torch.equal(after[20:], table.active_slot_mask()[20:])
    assert torch.equal(masked.indices, table.indices) and masked.phrases == table.phrases and masked.base_rows == table.base_rows
    assert masked.meta["masked"]["mode"] == "iso" and table.meta.get("masked") is None


def test_eos_drops_the_punctuation_slots_of_the_special_rows_only():
    table = make_table()
    masked, info = mask_table(table, "eos", BOS, [BOS, 1, EOS, 3], junk_dims())
    assert info["slots_dropped"] == 1 and info["junk_slots_in_special_rows"] == 1
    after = masked.active_slot_mask()
    assert masked.indices[EOS][after[EOS]].tolist() == [11]
    assert masked.indices[DOT][after[DOT]].tolist() == [DOT, 12]
    changed = (after != table.active_slot_mask()).any(dim=1)
    assert torch.nonzero(changed).flatten().tolist() == [EOS]


def test_both_is_the_union_and_count_changes_nothing():
    table = make_table()
    both, info = mask_table(table, "both", BOS, [BOS, 1, EOS, 3], junk_dims())
    assert info["slots_dropped"] == 5 * 3 + 1
    same, info0 = mask_table(table, "count", BOS, [BOS, 1, EOS, 3], junk_dims())
    assert info0["slots_dropped"] == 0 and info0["rare_token_rows"] == 5 and info0["tokens_isolated_meta"] == 6
    assert torch.equal(same.active_slot_mask(), table.active_slot_mask())
    ids = torch.tensor([[BOS, 14, 9, EOS]])
    out = both(ids, torch.ones_like(ids))
    assert float(out[0, DOT]) == pytest.approx(0.4) and float(out[0, BOS]) == 0 and float(out[0, NUM]) == 0 and float(out[0, 14]) == pytest.approx(0.3)


def test_a_table_without_anchor_rows_is_left_alone():
    idx = torch.tensor([[1, 2], [3, 4]])
    table = StaticSparseQueryEncoder(idx, torch.ones(2, 2), 8)
    masked, info = mask_table(table, "iso", 0, [0], torch.zeros(8, dtype=torch.bool))
    assert info["anchor_rows"] == 0 and info["rare_token_rows"] == 0 and info["slots_dropped"] == 0
    assert torch.equal(masked.active_slot_mask(), table.active_slot_mask())
