import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import bank_query_corpus as bq  # noqa: E402
from distill.static_mine import sample_corpus  # noqa: E402


def write(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def kd_rows() -> list[dict]:
    rows = []
    for i in range(20):
        rows.append({"text": f"pasaż numer {i} o czymś", "source": "s", "kind": "passage", "chars": 20})
        if i % 2 == 0:
            rows.append({"text": f"pytanie kd {i}", "source": "s", "kind": "query", "chars": 12})
    return rows


def test_passages_stay_verbatim_and_the_seeded_passage_sample_is_unchanged(tmp_path):
    kd, bank, out = tmp_path / "kd.jsonl", tmp_path / "bank.jsonl", tmp_path / "out.jsonl"
    write(kd, kd_rows())
    write(bank, [{"text": f"pytanie z banku {i}", "kind": "query", "qid": str(i)} for i in range(30)] + [{"text": "Pytanie  KD 0", "kind": "query"}])
    stats = bq.build(kd, bank, out, set(), union_below=0.0)
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[:20] == [line for line in kd.read_text(encoding="utf-8").splitlines() if bq.PASSAGE_MARK in line]
    assert stats["passages"] == 20 and stats["queries_written"] == 31 and not stats["union"]
    assert stats["kd_queries"] == 10 and stats["kd_queries_in_bank"] == 1  # case and whitespace do not matter
    # the passage sample of the miner depends on the passage lines alone
    assert sample_corpus(kd, 7, 3, seed=42)[0] == sample_corpus(out, 7, 0, seed=42)[0]
    assert len(sample_corpus(out, 7, 0, seed=42)[1]) == 31


def test_union_adds_the_missing_kd_queries_and_the_control_queries_are_left_out(tmp_path):
    kd, bank, out = tmp_path / "kd.jsonl", tmp_path / "bank.jsonl", tmp_path / "out.jsonl"
    write(kd, kd_rows())
    write(bank, [{"text": "pytanie kd 0", "kind": "query"}, {"text": "nowe pytanie", "kind": "query"}, {"text": "Nowe  pytanie", "kind": "query"},
                 {"text": "kontrolne z banku", "kind": "query"}, {"text": "to jest pasaż", "kind": "passage"}])
    control = {bq.norm("pytanie kd 4"), bq.norm("Kontrolne z banku")}
    stats = bq.build(kd, bank, out, control, union_below=0.5)
    queries = [json.loads(line)["text"] for line in out.read_text(encoding="utf-8").splitlines() if bq.QUERY_MARK in line]
    assert queries[:2] == ["pytanie kd 0", "nowe pytanie"]  # duplicates of the bank written once, its passage line ignored
    assert stats["union"] and stats["share_of_kd_queries_in_bank"] == 0.1
    assert sorted(queries[2:]) == sorted(f"pytanie kd {i}" for i in (2, 6, 8, 10, 12, 14, 16, 18))
    assert stats["control_queries_removed"] == 2 and stats["kd_queries_added"] == 8 and stats["queries_written"] == 10
    assert json.loads(Path(str(out) + ".stats.json").read_text(encoding="utf-8"))["queries_written"] == 10


def test_control_queries_are_the_rows_the_trainer_holds_out(tmp_path):
    pool = tmp_path / "pool"
    pool.mkdir()
    rows = [{"query": f"Zapytanie {i}", "docs": [i], "n_pos": 1, "scores": None if i == 3 else [1.0]} for i in range(12)]
    write(pool / "rows.jsonl", rows)
    ids = [i for i in range(12) if i != 3]
    random.Random(42).shuffle(ids)
    assert bq.control_queries(pool, 4, 42) == {f"zapytanie {i}" for i in ids[:4]}
