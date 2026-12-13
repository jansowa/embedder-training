import json
from pathlib import Path
import sys

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lemma_coverage.core import LemmaToken, content_lemmas, coverage_metrics
from lemma_coverage.jsonl import annotate_jsonl, filter_msmarco_positives, select_top_unique_query_pairs


class FakeLemmatizer:
    def lemmatize_batch(self, texts):
        return [
            [LemmaToken(part.split("/")[0], part.split("/")[1] if "/" in part else "NOUN") for part in text.split()]
            for text in texts
        ]


class CountingLemmatizer(FakeLemmatizer):
    def __init__(self, fail_on_call=None):
        self.calls = 0
        self.documents = 0
        self.fail_on_call = fail_on_call

    def lemmatize_batch(self, texts):
        self.calls += 1
        if self.calls == self.fail_on_call:
            raise RuntimeError("simulated interruption")
        self.documents += len(texts)
        return super().lemmatize_batch(texts)


def _write(path: Path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def _read(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_coverage_uses_unique_content_lemmas():
    query = content_lemmas([LemmaToken("Kot", "NOUN"), LemmaToken("kot", "NOUN"), LemmaToken("i", "CCONJ")])
    passage = content_lemmas([LemmaToken("kot", "NOUN"), LemmaToken("pies", "NOUN")])
    assert coverage_metrics(query, passage).coverage == 1.0
    assert coverage_metrics(query, passage).matched_count == 1
    assert coverage_metrics(query, passage).query_lemma_count == 1


def test_annotate_adds_aligned_positive_and_negative_metrics(tmp_path):
    source = tmp_path / "input.jsonl"
    target = tmp_path / "output.jsonl"
    _write(source, [{"id": 7, "query": "szybki kot", "pos": ["kot", "szybki kot"], "neg": ["pies"]}])

    report = annotate_jsonl(
        source, target, FakeLemmatizer(), include_negatives=True, dynamic_stop_count=0, batch_size=2
    )

    row = _read(target)[0]
    assert row["id"] == 7
    assert row["pos_lemma_coverage"] == [0.5, 1.0]
    assert row["pos_lemma_matched_count"] == [1, 2]
    assert row["pos_query_lemma_count"] == [2, 2]
    assert row["neg_lemma_coverage"] == [0.0]
    assert report.input_rows == report.output_rows == 1


def test_dynamic_stop_lemmas_are_based_on_query_document_frequency(tmp_path):
    source = tmp_path / "input.jsonl"
    target = tmp_path / "output.jsonl"
    _write(
        source,
        [
            {"query": "częsty rzadki", "pos": ["częsty rzadki"]},
            {"query": "częsty inny", "pos": ["częsty inny"]},
        ],
    )

    report = annotate_jsonl(source, target, FakeLemmatizer(), dynamic_stop_count=1)

    assert report.dynamic_stop_lemmas == ["częsty"]
    assert _read(target)[0]["pos_query_lemma_count"] == [1]


def test_annotation_resumes_interrupted_stop_lemma_pass(tmp_path):
    source = tmp_path / "input.jsonl"
    target = tmp_path / "output.jsonl"
    _write(source, [{"query": f"query{i}", "pos": [f"passage{i}"]} for i in range(3)])

    with pytest.raises(RuntimeError, match="simulated interruption"):
        annotate_jsonl(source, target, CountingLemmatizer(fail_on_call=2), dynamic_stop_count=0, batch_size=1)

    resumed = CountingLemmatizer()
    report = annotate_jsonl(source, target, resumed, dynamic_stop_count=0, batch_size=1)

    assert report.query_cache_rows_reused == 1
    assert report.output_rows_reused == 0
    assert resumed.documents == 5  # two uncached queries and all three passages
    assert len(_read(target)) == 3


def test_annotation_resumes_interrupted_output_pass(tmp_path):
    source = tmp_path / "input.jsonl"
    target = tmp_path / "output.jsonl"
    _write(source, [{"query": f"query{i}", "pos": [f"passage{i}"]} for i in range(3)])

    with pytest.raises(RuntimeError, match="simulated interruption"):
        annotate_jsonl(source, target, CountingLemmatizer(fail_on_call=5), dynamic_stop_count=0, batch_size=1)

    assert len(_read(target)) == 1
    resumed = CountingLemmatizer()
    report = annotate_jsonl(source, target, resumed, dynamic_stop_count=0, batch_size=1)

    assert report.query_cache_rows_reused == 3
    assert report.output_rows_reused == 1
    assert resumed.documents == 2  # only the two unfinished passages
    assert len(_read(target)) == 3


def test_msmarco_filter_removes_low_score_and_synthetic_positives(tmp_path):
    source = tmp_path / "input.jsonl"
    target = tmp_path / "filtered.jsonl"
    _write(
        source,
        [
            {
                "query": "q",
                "pos": ["low", "synthetic", "keep"],
                "pos_scores_stronger_reranker": [23.49, 30.0, 23.5],
                "pos_is_synthetic": [False, True, False],
                "pos_id": [1, 2, 3],
                "neg": ["n"],
            },
            {
                "query": "gone",
                "pos": ["only low"],
                "pos_scores_stronger_reranker": [1.0],
                "pos_is_synthetic": [False],
            },
        ],
    )

    report = filter_msmarco_positives(source, target)

    row = _read(target)[0]
    assert row["pos"] == ["keep"]
    assert row["pos_id"] == [3]
    assert row["pos_original_index"] == [2]
    assert row["neg"] == ["n"]
    assert report.positives_removed_low_score == 2
    assert report.positives_removed_synthetic == 1
    assert report.rows_removed_without_positives == 1
    assert report.score_fields_used == {"pos_scores_stronger_reranker": 2}


def test_msmarco_filter_falls_back_to_pos_scores(tmp_path):
    source = tmp_path / "input.jsonl"
    target = tmp_path / "filtered.jsonl"
    _write(
        source,
        [{"query": "q", "pos": ["p"], "pos_scores": [24], "pos_is_synthetic": [False]}],
    )

    report = filter_msmarco_positives(source, target)

    assert _read(target)[0]["pos"] == ["p"]
    assert _read(target)[0]["pos_original_index"] == [0]
    assert report.score_fields_used == {"pos_scores": 1}


def test_selection_uses_best_positive_and_deduplicates_normalized_query(tmp_path):
    source = tmp_path / "annotated.jsonl"
    target = tmp_path / "selected.jsonl"
    _write(
        source,
        [
            {
                "query": "Ala ma kota",
                "pos": ["weak", "best"],
                "pos_id": [1, 2],
                "pos_lemma_coverage": [1.0, 0.8],
                "pos_lemma_matched_count": [1, 4],
                "pos_query_lemma_count": [1, 5],
            },
            {
                "query": "  ALA   MA KOTA ",
                "pos": ["duplicate"],
                "pos_id": [3],
                "pos_lemma_coverage": [0.5],
                "pos_lemma_matched_count": [2],
                "pos_query_lemma_count": [4],
            },
            {
                "query": "drugi",
                "pos": ["second"],
                "pos_lemma_coverage": [1.0],
                "pos_lemma_matched_count": [2],
                "pos_query_lemma_count": [2],
            },
        ],
    )

    report = select_top_unique_query_pairs(source, target, limit=20_000)

    rows = _read(target)
    assert len(rows) == 2
    assert rows[0]["pos"] == ["best"]
    assert rows[0]["pos_id"] == [2]
    assert rows[0]["lemma_selection_score"] == 3.2
    assert rows[0]["selected_pos_index"] == 1
    assert "selected_pos_index_original" not in rows[0]
    assert report.unique_queries_with_candidates == 2
