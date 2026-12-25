# Plan 2 - which heads carry the score, and how many heads to use (written before any model run for it)

Two questions, asked after the 1,000-query run in `PLAN.md`.

1. Leave one out - score with 7 of the top 8 heads, dropping each head in turn. The drop in nDCG@10 measures how
   much that head adds on top of the other seven.
2. Top 16 and top 32 - use more heads than 8, with and without the 50% layer cut (first 14 of 28 layers).

Data and scoring - the same 1,000 NQ dev queries and the same scoring as `run.py` (one full pass per query gives
every head, so every head set is read from the same pass).

Head scores - a full CoRe score for every head (one file per model, temperature 0.001, 0.01, 0.1), and the 0.6B
pilot scores from this repo (`data/pilot_core_score_t0.01.npy`, applied to both sizes). Heads under a cut are
re-picked from the first d layers only. Heads in layer < d see nothing above them, so the cut scores are exact.

Head sets per source
- top K for K = 1, 2, 4, 8, 12, 16, 24, 32, 48, 64, at full depth and with the 50% cut
- every cut depth d = 1 to 28, with the top 8, 16 and 32 heads re-picked from layers below d
- leave one out over the top 8 (full depth and cut), and over the top 16 at full depth

Main setting fixed in advance - temperature 0.001 (as in the earlier runs). Others are checks.

Analysis - mean nDCG@10, paired 95% bootstrap intervals (10,000 resamples over queries) for every difference,
the share of queries each leave-one-out changes. A sanity check first - the top-8 sets must reproduce the
1,000-query run exactly.

Precision - 8-bit MLX weights (group 64), both sizes, batch 1, peak memory under 3 GB. A pilot.
