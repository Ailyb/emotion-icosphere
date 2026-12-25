# PLAN_v3 verdicts (POST HOC; rules written in PLAN_v3.md before the runs)

## T17 LR-hidden minus LR-encoder: wins 4, losses 3 of 12 model-by-set cells -> **mixed**

## T18 fusion on the frozen set: fusion-hidden minus TF-IDF above 0 on 3 of 3 models -> **hidden states add information beyond lexical features**; fusion-hidden minus fusion-encoder above 0 on 0 of 3 -> **not shown**

## T19 H10: tau_F within 0.02 of original macro-F1 and reserve neutral recall >= 0.60 on 0 of 3 models -> **rule not met: the one-threshold claim stays**

## T20 H11: under skip=1 the shortest bucket's alarm share is at least twice the 20+ bucket's and non-fallback buckets are non-increasing on 3 of 3 models -> **not a pooling artifact**

