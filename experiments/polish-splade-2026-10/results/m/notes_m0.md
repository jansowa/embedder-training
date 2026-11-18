## m0: negatives mined by R-c' for the dose3 rows

`datasets/arms/n5-plus-kj-mined-dose3-mrcd.jsonl`: the 60 385 dose3 rows with negatives mined by `models/arm-b1-rc-d3-bias000` (the raw R-c' after its dose3 round, loaded from the copy with both bias keys), tool and rules of the dose3 build (`bridge/splade_mine_and_score.py`: 5 best + 5 random of the miner's top 60, length window 0.5-2.0 of the positive, pools = the passages of the rows and of `datasets/arms/n5-plus-kj-tens400.jsonl`), teacher unchanged (soup-v9b + PolDense-400M x 84.19441654567078). Check before the training (`results/m/control.json`):

- rows 60385 (queries and positives identical to the dose3 rows); negatives new against the old rows: 55.2 % (rows with all 10 new 0.0 %, with none new 0.0 %)
- rows with a negative above a positive: new 11.4 % (6903), old 11.3 % (6826); teacher P(pos) at T=2 median: new 0.851, old 0.855; share above 0.95: new 0.294, old 0.298; median margin new 5.25, old 5.28
- the miner ranks a positive first in 87.6 % of the rows (r2v12 on the new rows of dose3: 86.7 %), the teacher in 89.2 %; positive scores old vs new: median |diff| 0.0030, max 0.2870; median negative length new 752, old 756 chars
