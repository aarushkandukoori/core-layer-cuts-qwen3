# Plan (written before any model run in this folder)

Question - with 100 NQ queries, cutting the last 50% of layers lowered CoRe reranking nDCG@10 in Qwen3-0.6B and 1.7B.
Does that gap shrink on a larger test set, as expected if the 100-query gap came from per-query variation?

Data - 1000 new NQ queries from the public Tevatron/wikipedia-nq dev file (disjoint from NQ train, where heads are detected).
Same format as before - 1 positive + 19 hard negatives, positive at a random place, 20 documents.

Head sets
- The shared top-8 CoRe lists for each size, full model ("prune 0.0") and re-picked from the first 14 layers ("prune 0.5"),
  at t = 0.001, 0.01, 0.1. Main setting fixed in advance - t = 0.001 (as before).
- Own pilot heads (0.6B, t = 0.01), all heads at 28 and 14 layers, 100 random sets of 8 at 28 and at 14 layers.
- Every single head alone (448), for the per-query look at which heads matter.

Conditions per model - (1) full depth, (2) 50% cut (first 14 layers, cut list), (3) stop after the deepest top-8 head
(same heads as (1)). (2) is read from the same full pass, since layers below 14 do not see later layers.
(3) must equal (1) exactly; checked again with real truncated passes on 20 queries, which are also timed.

Analysis
- nDCG@10, 95% bootstrap intervals over queries, paired intervals for cut minus full.
- How the 100-query estimate spreads - many random 100-query subsets of the 1000, and where the old 100-query gap falls.
- Share of queries where the cut is worse, tied, better.
- Per query, which single heads rank the gold passage best; how often each listed head is among a query's best 8;
  whether queries that lose under the cut are the ones where the deeper listed heads do better than the shallow ones.

Precision - 8-bit MLX weights (group 64) at both sizes, as in the 100-query run. This is a pilot.
