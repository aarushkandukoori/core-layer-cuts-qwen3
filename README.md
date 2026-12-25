# Layer cuts and CoRe reranking in Qwen3-0.6B and Qwen3-1.7B

A pilot on one question - when you cut the last half of the layers of a small Qwen3 model, how much does
reranking with contrastive retrieval heads (CoRe) lose, and is the loss still there on a larger test set?

Based on Linh Tran et al.'s CoRe method, "Contrastive Retrieval Heads" (arXiv 2510.02219), and their code at
https://github.com/linhhtran/CoRe-Reranking. The scoring here is a small MLX port of their reranking recipe.

## Setup

- Data - 1,000 queries from the public Tevatron wikipedia-nq dev split. Each query gets its gold passage and 19 DPR
  hard negatives in random order (20 documents, 2,608 to 4,049 prompt tokens).
- Scoring - attention from the instruction and query tokens to each document, minus a second pass with the query
  "N/A" that reuses the document cache, with the CoRe token mask. One full pass per query gives every head at once,
  so every head set below is scored from the same pass.
- Head sets - the top 8 heads from an earlier 0.6B pilot (t = 0.01), the same pilot's 8 heads re-picked from the first
  14 layers, all heads, 100 random sets of 8, and every head alone.
- Depths - no cut (28 layers), a 50% cut (first 14 layers), and stopping right after the deepest of the 8 heads.
  Layers above a head cannot change its attention, so the last one gives the full-model scores.
- Both sizes run with 8-bit weights (MLX, group size 64) on an Apple M4 laptop. The plan in `PLAN.md` was written
  before any model run.

## Results in this repo (own pilot heads)

![nDCG@10 and the 50% cut gap](results/figure_public.png)

| | no cut | 50% cut | drop (95% interval) |
|---|---|---|---|
| Qwen3-0.6B, pilot heads | 0.596 | 0.511 | 0.085 (0.075 to 0.095) |
| Qwen3-1.7B, pilot heads | 0.644 | 0.556 | 0.088 (0.077 to 0.099) |
| Qwen3-0.6B, all heads | 0.516 | 0.450 | |
| Qwen3-1.7B, all heads | 0.569 | 0.500 | |
| Qwen3-0.6B, random 8 (mean of 100) | 0.457 | 0.380 | |
| Qwen3-1.7B, random 8 (mean of 100) | 0.501 | 0.416 | |

- Drawing only 100 of the 1,000 queries moves the measured drop a lot - the middle 95% of 20,000 such draws runs
  from 0.054 to 0.116 at 0.6B and from 0.055 to 0.121 at 1.7B.
- Scored alone, head 16-8 (layer 16, head 8, counted from 0) is the best of all 448 heads in both sizes, and 7 of the
  8 best single heads sit in layer 14 or deeper, which a 50% cut removes.

All numbers are in `results/public_summary.json`. The pilot heads were found in Qwen3-0.6B and are applied to 1.7B as
is, since both models have 28 layers of 16 query heads.

## Head lists from the CoRe authors

The main runs of this study use top-8 head lists that the CoRe authors shared directly. They are not in this repo.
To use such a list, put it at `data/linh_top_heads.txt` in the format `parse_heads.py` reads; `run.py` then adds those
sets and also times the three depths.

## Which heads carry the score, and how many heads to use (own pilot heads)

A second run (`run_sets.py`, plan in `PLAN2.md`) scores many more head sets from the same pass per query, built from a
full per-head score - the top K heads for K from 1 to 64, with and without the 50% cut; the top 8, 16 and 32 heads
re-picked from the first d layers for every d from 1 to 28; and leave one out over the top 8 (drop each head in turn).
The results below use the per-head scores from the 0.6B pilot (`data/pilot_core_score_t0.01.npy`).

![Leave one out](results/figure_public2_loo.png)

| | top 8 | top 16 | top 32 |
|---|---|---|---|
| Qwen3-0.6B, no cut | 0.596 | 0.566 | 0.544 |
| Qwen3-0.6B, 50% cut | 0.511 | 0.508 | 0.493 |
| Qwen3-1.7B, no cut | 0.644 | 0.619 | 0.594 |
| Qwen3-1.7B, 50% cut | 0.556 | 0.547 | 0.540 |

- Leave one out - with all layers, dropping 16-8 or 17-12 costs the most (0.007 to 0.010), while dropping 14-14
  raises nDCG@10 by 0.018 (0.6B) and 0.019 (1.7B). Under the cut, 13-6 carries the list (0.024 and 0.034).
- More heads - top 16 and top 32 score lower than top 8 with these pilot scores, with or without the cut.
- Every cut depth - re-picking the top 8 from the first d layers gives exactly the full-model scores from 18 layers on,
  at both sizes.

![Every cut depth](results/figure_public2_depth.png)

All numbers are in `results/public_summary2.json`. Run it with `python3 run_sets.py --size 0.6b` (about 25 minutes on
an M4, peak memory about 1.4 GB), `--size 1.7b` (about 57 minutes, about 2.7 GB), then `python3 analyze2.py`.
Per-head score files from the CoRe authors, if you have them, go in `data/head_scores/qwen3-<size>/` and add the same
sets for each temperature; they are not in this repo.

## Run it

    pip install mlx mlx-lm numpy scipy matplotlib
    curl -L -r 0-44999999 -o data/raw/nq-dev-head.gz https://huggingface.co/datasets/Tevatron/wikipedia-nq/resolve/main/nq-dev.jsonl.gz
    python3 prep.py                      # builds data/nq1000.json
    python3 run.py --size 0.6b           # about 25 minutes on an M4, peak memory about 1.4 GB
    python3 run.py --size 1.7b           # about 60 minutes, peak memory about 2.7 GB
    python3 analyze.py                   # summary, figures

## Limits

A pilot. 20 documents per query (the CoRe rerank setup uses the top 40 from a retriever), DPR hard negatives, one
dataset, 8-bit weights, one seed for the random head sets. The single-head ranks come from the test queries
themselves, so they describe the heads and do not select them.

Made by Aarush Kandukoori
