## m5: round 2

W = 1: d3m `arm-b1-rc-d3m-bias010` trec-covid 69.11 and 19 tasks 56.703 against R-c'-d3 `arm-b1-rc-d3-bias010` 68.42 and 56.652 (the rule: a higher mean of the 19 tasks, by any margin).

`arm-b1-rc-r2`: from `models/soup-b1-rcd-d3m-fact20-bias000` (soup R-c'-d3 + d3m + fact20; measured form `soup-b1-rcd-d3m-fact20-bias010`, 19 tasks 56.738) one epoch with lr 1e-5 on the dose3 rows with negatives mined by soup-b1-rcd-d3m-fact20-bias000 (W is true), the rest of the recipe of R-c'-d3; training time 14683 s. Measured form `arm-b1-rc-r2-bias010`: 65.69 / 44.01 / trec-covid 68.44, mean of the 19 tasks 56.703 (-0.035 over its start) at 377.2 dims/doc, 131.8 dims/query, 15539 postings/query. Verdict: closed: the round is not above its start on the 19 tasks.

Check of the rows mined for this round (`results/m/control_r2.json`):

- rows 60385 (queries and positives identical to the old rows); negatives new against the old rows: 54.9 % (rows with all 10 new 0.0 %, with none new 0.0 %) (against the dose3 rows)
- rows with a negative above a positive: new 11.4 % (6903), old 11.3 % (6826); teacher P(pos) at T=2 median: new 0.850, old 0.855; share above 0.95: new 0.293, old 0.298; median margin new 5.25, old 5.28 (against the dose3 rows)
- the miner ranks a positive first in 87.8 % of the rows, the teacher in 89.2 %; positive scores old vs new: median |diff| 0.0030, max 0.2870; median negative length new 754, old 756 chars (against the dose3 rows)
- rows 60385 (queries and positives identical to the old rows); negatives new against the old rows: 37.8 % (rows with all 10 new 0.0 %, with none new 1.0 %) (against the rows of the first own mining)
