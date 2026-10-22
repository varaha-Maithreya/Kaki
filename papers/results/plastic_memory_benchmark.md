# Plastic memory benchmark (output of `python scripts/benchmark_plastic_memory.py` on main after merging PRs #1-#4, 2026-10-22)

No-LLM environment: embeddings used the deterministic word-hash fallback (sentence-transformers not installed). Rerun with a real embedder and real LLM resolver before citing.

```

Plastic memory benchmark: 812 events per stream (~2.8 simulated days), capacity 200, seeds (1, 2, 3). Mean (min-max) over seeds.

                                            (a) +resolver oracle     (a) no-LLM fallback     (b) flat, no harden        (c) FIFO recency
----------------------------------------------------------------------------------------------------------------------------------------
Old salient facts retained (%)                     100 (100-100)              38 (20-47)              16 (13-20)              18 (13-27)
Old neutral facts retained (%)                           5 (4-8)              13 (11-14)              14 (12-15)              16 (14-16)
Rewritten facts -> new value (%)                      57 (50-60)              48 (43-50)              43 (40-50)              53 (47-60)
  of which salient originals (%)                   100 (100-100)              76 (67-87)              42 (33-53)              53 (47-60)
  of which neutral originals (%)                       13 (0-20)              20 (13-27)              44 (40-47)              53 (40-60)
Rewritten facts -> stale old value (%)                   0 (0-0)                 0 (0-0)                 0 (0-0)                 0 (0-0)
Items stored at end (cap 200)                      200 (200-200)           200 (200-200)           200 (200-200)           200 (200-200)
  distractor chit-chat among them                  152 (147-160)           109 (108-111)           170 (170-171)           165 (165-165)
Evicted for capacity                               603 (600-606)           597 (595-602)           608 (604-612)           611 (606-614)
Forgotten by decay                                       0 (0-0)                 0 (0-0)                 0 (0-0)                 0 (0-0)
Resolver (oracle) calls                            413 (394-436)                 0 (0-0)                 0 (0-0)                 0 (0-0)
Run time (s)                                    2.43 (2.32-2.51)        2.50 (2.05-2.83)        2.46 (2.19-2.96)        0.13 (0.12-0.14)
----------------------------------------------------------------------------------------------------------------------------------------
Retained = top-1 recall by key returns the right value at the end of the stream. Rewrites had no
affect or surprise label. The oracle resolver answers from ground truth (an upper bound for the
LLM resolver path); the fallback row uses no LLM. Same stream and capacity for all.
Total benchmark time: 25.2s

Before this change (commit 498cd88: valence-only salience, word-overlap contradictions):

                                             (a) emotion+hardening    (b) flat, no hardening          (c) FIFO recency
----------------------------------------------------------------------------------------------------------------------
Old salient facts retained (%)                          80 (67-87)                24 (20-27)                18 (13-27)
Old neutral facts retained (%)                          14 (10-16)                20 (16-23)                16 (14-16)
Rewritten facts -> new value (%)                        48 (43-50)                72 (67-80)                53 (47-60)
  of which salient originals (%)                        67 (53-80)                73 (67-80)                53 (47-60)
  of which neutral originals (%)                        29 (20-47)                71 (60-80)                53 (40-60)
Rewritten facts -> stale old value (%)                   10 (3-17)                   0 (0-0)                   0 (0-0)
Items stored at end (cap 200)                        200 (200-200)             200 (200-200)             200 (200-200)
  distractor chit-chat among them                    138 (137-139)             154 (153-155)             165 (165-165)
Evicted for capacity                                 601 (598-603)             604 (602-608)             611 (606-614)
Forgotten by decay                                         0 (0-0)                   0 (0-0)                   0 (0-0)


Scenario 2: 30 flat-toned appointments (valence 0, no surprise) said ONCE in the first 2 days of a 7-day stream of 672 chit-chat lines, capacity 200.
Each falls 2-6 days after it was said. Seeds (1, 2, 3). Mean (min-max).

                                               (a) +goal relevance      (a) emotion only   (b) flat, no harden      (c) FIFO recency
------------------------------------------------------------------------------------------------------------------------------------
Recalled 3 h before the event (%)                       96 (93-97)               3 (0-7)               2 (0-3)               2 (0-3)
Still recalled at end of day 3, event ahead (%)            95 (93-97)            14 (10-18)            60 (50-69)            60 (50-69)
Items stored at end                                  200 (200-200)         200 (200-200)         200 (200-200)         200 (200-200)
Evicted for capacity                                 502 (502-502)         502 (502-502)         502 (502-502)         502 (502-502)
Forgotten by decay                                         0 (0-0)               0 (0-0)               0 (0-0)               0 (0-0)
------------------------------------------------------------------------------------------------------------------------------------
(a)+goal gets goal_relevance 0.5 and the event time from the no-LLM fallback appraisal (the cheap
date parser), i.e. the weakest appraisal there is. Same stream, capacity and embedder for all rows.

```
