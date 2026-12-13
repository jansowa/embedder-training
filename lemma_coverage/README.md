# Lemma coverage for JSONL retrieval datasets

This directory is intentionally independent of the training code. Copy the
`lemma_coverage/` directory to reuse the tool elsewhere. It requires Python
3.10+ and Stanza only.

Input rows must contain a string `query`, a list of strings `pos`, and may also
contain a list of strings `neg`. Annotation preserves every input field and adds:

- `pos_lemma_coverage`, `pos_lemma_matched_count`, `pos_query_lemma_count`
- the equivalent `neg_*` lists when `--include-negatives` is used

Each list stays aligned with `pos` or `neg`. Coverage is recall over unique query
lemmas: `matched_count / query_lemma_count`. It is `null` when no eligible query
lemma remains.

The default stop-lemma strategy combines:

1. closed-class and non-lexical Stanza UPOS categories;
2. a small built-in Polish stop-lemma list;
3. the 200 lemmas with highest query document frequency in the input file.

The dynamic list and its frequencies are recorded in the optional report.

## Setup and generic annotation

```bash
pip install -r lemma_coverage/requirements.txt
python -m stanza.download pl
python -m lemma_coverage annotate input.jsonl annotated.jsonl \
  --include-negatives --report annotation-report.json
```

Useful controls are `--dynamic-stop-count`, `--batch-size`, and `--use-gpu`.
Use `--stanza-model-dir PATH` to keep downloaded Stanza resources in a portable
or project-local directory.
The tool makes two streaming passes over the input and never loads the complete
dataset into memory. Both passes are resumable by default. Query lemmas and an
annotation checkpoint are stored under `OUTPUT.lemma-coverage-state/`. Re-run the
exact same command after `Ctrl+C` or a machine restart; cached queries and fully
written annotation batches are reused. At most the interrupted batch is repeated.
The input fingerprint and result-affecting options are validated before resume.
Use `--state-dir PATH` to choose another persistent state location.

## One-off MSMARCO-PL workflow

The task-specific filter expects aligned score and `pos_is_synthetic` lists. Its
default `--score-field auto` first uses `pos_scores_stronger_reranker` and falls
back to `pos_scores` when the stronger score is absent. A score equal to 23.50 is
retained. An explicit field can still be selected with `--score-field`.

```bash
python -m lemma_coverage filter-msmarco dataset-full-msmarco-pl/train_pl.jsonl \
  dataset-full-msmarco-pl/train_pl.filtered.jsonl \
  --report dataset-full-msmarco-pl/filter-report.json
python -m lemma_coverage annotate dataset-full-msmarco-pl/train_pl.filtered.jsonl \
  dataset-full-msmarco-pl/train_pl.annotated.jsonl \
  --report dataset-full-msmarco-pl/annotation-report.json
python -m lemma_coverage select dataset-full-msmarco-pl/train_pl.annotated.jsonl \
  dataset-full-msmarco-pl/train_pl.top20k.jsonl --limit 20000 \
  --report dataset-full-msmarco-pl/selection-report.json
```

Selection first keeps the best positive for each query normalized with Unicode
case folding and whitespace collapsing. It then ranks those pairs by
`matched_count * coverage`. The final rows contain one positive, preserve aligned
`pos_*` fields, and add `lemma_selection_score` and `selected_pos_index`. New
task-filter outputs also retain `pos_original_index`, allowing selection to add
`selected_pos_index_original`.
