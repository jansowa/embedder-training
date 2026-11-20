# tm (quantized regime, nDCG@10): masks of the static query table

Tokens seen in fewer than 3 queries of the build get their table row from the teacher run on the token alone (`<s> t </s>`). On that degenerate input the teacher answers with the same few dims for every token, with weights above those of the useful slots; the rows are found from the table itself (token rows with the `<s>` dim give the generic dims; a row with at least 3 of them is a rare-token row, `distill/static_mask.py`). The row of `</s>`, which is in every query, can also emit a punctuation dim, a constant of every query vector. Queries are encoded by the table, documents by the frozen full model (`soup-v20-dqf-bias015`); limit 16807 postings/query.

## Rare-token rows

| table | tokens with a teacher-alone row at the build | rare-token rows found | token rows | generic slots in them | active slots | punctuation slots in the special rows | generic dims (rows) |
|---|---:|---:|---:|---:|---:|---:|---|
| `phr2-k8-kd-r2-mw020` (released) | 13928 | 13928 | 50001 | 81444 | 974267 | 2 | `<s>` (13928), `</s>` (13894), `,` (13845), `.` (13930), `le` (11943), `▁263` (13932) |
| `v1-phr2-k8` | 5232 | 5232 | 50001 | 31355 | 1988387 | 3 | `<s>` (5233), `</s>` (5236), `,` (5221), `.` (5239), `le` (5245), `▁263` (5270) |
| `wide-phr2-k8` | 4047 | 4047 | 50001 | 24246 | 1991287 | 3 | `<s>` (4048), `</s>` (4052), `,` (4036), `.` (4055), `le` (4061), `▁263` (4091) |
| `v1-q600k-phr2-k8-kd-r2-mw020` | 5232 | 5232 | 50001 | 29594 | 1580781 | 2 | `<s>` (5232), `</s>` (4883), `,` (5182), `.` (5233), `le` (3854), `▁263` (5239) |
| `wide-q600k-phr2-k8-kd-r2-mw020` | 4047 | 4047 | 50001 | 23366 | 1613678 | 2 | `<s>` (4047), `</s>` (3943), `,` (4005), `.` (4048), `le` (3299), `▁263` (4057) |

## Masks of `wide-q600k-phr2-k8-kd-r2-mw020`

Base: the table of the bank arm T-wide: the highest mean of tiny10 and heldout8 (52.300; released 49.935) within 16807 postings/query.

| mask | table | slots dropped | tiny10 | vs the base | heldout8 | vs the base | dims/query | postings/query | note |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| none (base) | `wide-q600k-phr2-k8-kd-r2-mw020` | 0 | 62.91 | reference | 41.69 | reference | 75.9 | 9903 | |
| iso | `wide-q600k-phr2-k8-kd-r2-mw020-mask-iso` | 23366 | 62.94 | 0.03 | 41.68 | -0.01 | 75.6 | 9883 |  |
| eos | `wide-q600k-phr2-k8-kd-r2-mw020-mask-eos` | 2 | 62.95 | 0.04 | 41.67 | -0.02 | 74.8 | 9406 |  |
| both | `wide-q600k-phr2-k8-kd-r2-mw020-mask-both` | 23368 | 62.96 | 0.05 | 41.65 | -0.04 | 74.4 | 9342 |  |

iso = the generic dims dropped from the rare-token rows; eos = the punctuation and special dims dropped from the rows of the special tokens; both = the two together. One run each, no training; the tables are in `models/static-soup-v20-dqf-bias015-bank`. No package and no Sentence Transformers module were made.
