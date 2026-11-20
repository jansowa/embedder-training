# a4 (quantized regime, nDCG@10): the ALBERT with the bank queries in the bias form of the released ALBERT

Stage a3 read `arm-hl-dqf-bank-s3n5kj-r2d3` in its first form within the limits (bias015), a denser form than the bias020 of the released model. Here the same weights are read in bias020. asym = the model as the query encoder over the index of the frozen full model (`soup-v20-dqf-bias015`). One seed each; the seed noise of the ranking recipe is 0.13-0.2.

**Reading:** in the same form bias020 the ALBERT with the bank queries is not better on the mean of tiny10 and heldout8 (53.585 against 53.615, -0.030); as the query encoder over the full model 54.185 against 54.115 (+0.070).

| model | form | tiny10 | heldout8 | trec-covid | asym tiny10 | asym heldout8 | dims/doc | dims/query | postings/query |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| with the bank queries, bias020 (a4) | `arm-hl-dqf-bank-s3n5kj-r2d3-bias020` | 64.33 | 42.84 | 65.88 | 64.97 | 43.4 | 335.0 | 118.2 | 12107 |
| released ALBERT, bias020 (a1) | `arm-hl-dqf-full-s3n5kj-r2d3-bias020` | 64.34 | 42.89 | 64.8 | 64.9 | 43.33 | 339.8 | 120.7 | 12725 |
| with the bank queries, bias015 (a3) | `arm-hl-dqf-bank-s3n5kj-r2d3-bias015` | 64.35 | 43.05 | 67.6 | 64.97 | 43.39 | 400.9 | 138.1 | 16557 |

No package and no export were made.
