## m6: the faq20 arm and the soup of three arms

`arm-b1-rc-faq20`: start `models/arm-b1-rc-s1p4` and the recipe of R-c'-d3 on `datasets/arms/n5-plus-kj-mined-dose3-faq20-mrcd.jsonl`: the rows of `datasets/arms/n5-plus-kj-mined-dose3-faq20.jsonl` with negatives mined by `arm-b1-rc-d3-bias000` (W is true); training time 37714 s. Measured form `arm-b1-rc-faq20-bias011`: 65.68 / 44.09 / trec-covid 67.7, mean of the 19 tasks 56.696 at 382.6 dims/doc, 135.7 dims/query, 16255 postings/query.

`soup-b1-3arms` = `arm-b1-rc-d3m` + `arm-b1-rc-fact20` + `arm-b1-rc-faq20` (uniform, merged from the copies with both bias keys; mean head bias -1.2750): `soup-b1-3arms-bias010` 65.66 / 44.09 / trec-covid 69.42, mean of the 19 tasks 56.775 at 394.0 dims/doc, 16411 postings/query (R-c' 56.652, frozen model 56.435). No package of the 124 M model was made.

Check of the FAQ rows mined for this arm (`results/m/control_faq.json`):

- rows 20000 (queries and positives identical to the old rows); negatives new against the old rows: 53.2 % (rows with all 10 new 0.0 %, with none new 0.0 %) (FAQ rows)
- rows with a negative above a positive: new 6.7 % (1344), old 6.7 % (1341); teacher P(pos) at T=2 median: new 0.981, old 0.981; share above 0.95: new 0.649, old 0.651; median margin new 9.41, old 9.41 (FAQ rows)
- the miner ranks a positive first in 88.5 % of the rows, the teacher in 93.3 %; positive scores old vs new: median |diff| 0.0032, max 0.3075; median negative length new 230, old 233 chars (FAQ rows)
