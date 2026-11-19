## m4: the 23 tasks and the GPU speed

Best 124 M candidate on the 19 tasks: `soup-b1-rcd-d3m-fact20-bias010` 65.65 / 44.03 / trec-covid 69.31, 56.738 (R-c' `arm-b1-rc-d3-bias010` 56.652, frozen model 56.435). 23 tasks of `soup-b1-rcd-d3m-fact20-bias010`: 59.105 (R-c' 59.009, frozen model 58.799).

GPU encoding speed (RTX 3060 Ti, `release.gpu_bench`, fp16 eager; one run after the other in this stage):

`soup-v20-dqf-bias015`:

| variant | warm-up s | graphs (+timed) | q p50 ms | q/s (b64) | passages/s (b16) | passages/s (b32) | speed-up | CUDA MB | cos q | cos p | Jacc p | dims q | dims p | postings q | top10 sym | top10 q-only |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp16:eager | 16 | 0 (+0) | 3.8 | 2795 | 580 | 577 | 1.00x | 3313 | ref | ref | ref | 84.4 | 334.1 | 8371 | ref | ref |

`soup-b1-rcd-d3m-fact20-bias010`:

| variant | warm-up s | graphs (+timed) | q p50 ms | q/s (b64) | passages/s (b16) | passages/s (b32) | speed-up | CUDA MB | cos q | cos p | Jacc p | dims q | dims p | postings q | top10 sym | top10 q-only |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp16:eager | 22 | 0 (+0) | 6.3 | 2096 | 430 | 430 | 1.00x | 3397 | ref | ref | ref | 92.5 | 339.1 | 9390 | ref | ref |
No package of the 124 M model was made.
