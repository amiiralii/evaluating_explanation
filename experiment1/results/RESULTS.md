# Experiment 1 / Global / C1, C4: do an explainer's top K features carry the signal?

`sh experiment1/sweep.sh 12` over 128 MOOT datasets, 20 repeats, Budget 50 labels,
Check 5, LIME averaged over 20 train rows, `PYTHONHASHSEED=0`. Final report in `experiment1_results.csv`, the same plus K, n and the full
models' scores in `experiment1_results_full.csv`, worked examples of one repeat in
`experiment1_trace_X264.txt` (informative) and `experiment1_trace_auto93.txt` (flat).

**Rerun on 2026-12-27 with EZR's symbolic splits fixed** (`_symCuts` in
`tools/ezr.py` used to count continuous y values as symbols, so nearly every cut
tied). Everything below uses the fixed EZR. The original results are in
`original_splits/` and are quoted beside the new ones where they matter.

## What is measured

1. **K** is fixed per dataset before any repeat: grow 10 ezr trees, each on a
   random half with its own 50 labels, count the distinct features each uses,
   take the median. Median K/n is 0.67.
2. Each repeat buys 50 labels with `likely()` and fits a full ezr tree and a full
   LightGBM on them.
3. Each method ranks the features globally: **ezr** by mean decrease in impurity
   over the full tree, **lime** by mean |weight| of LightGBM's explanations at 20
   train rows, **shap** by mean |shap value| of LightGBM, **rand** at random.
4. Each method's top K retrains BOTH learners on the same 50 labels. The
   dropped columns stay in the rows; the learner just may not use them.
5. **Score**: the model sorts the test half and we take the TRUE win of the best
   of its first 5 picks, minus the full model's score on the same split. Test rows
   are real, so there is no oracle and nothing is estimated. 0 means nothing was
   lost by dropping the other features; negative is a loss.

Columns: `e_*` retrain the ezr tree, `l_*` retrain LightGBM; `*_best` lists the
methods `tools/stats.top` could not separate from the best.

## Results

Wins count datasets where a method is among the statistically best. "Separated" are
the datasets with K < n where random is not among the best on LightGBM.

| group, retrained on LightGBM | tree     |   n |  ezr | lime | shap |  rand |
|------------------------------|----------|----:|-----:|-----:|-----:|------:|
| all datasets, wins           | original | 128 |   92 |  124 |  122 |    71 |
|                              | fixed    | 128 |  111 |  119 |  119 |    78 |
| all datasets, mean change    | original |     | -3.1 | -0.7 | -0.6 |  -7.3 |
|                              | fixed    |     | -1.0 | -0.4 | -0.4 |  -6.6 |
| separated, wins              | original |  57 |   25 |   54 |   52 |     0 |
|                              | fixed    |  50 |   34 |   43 |   43 |     0 |
| separated, mean change       | original |     | -6.8 | -1.3 | -1.2 | -16.0 |
|                              | fixed    |     | -2.6 | -0.8 | -0.9 | -17.0 |

Retrained on the EZR tree (fixed), wins are ezr 116\*, lime 118, shap 117, rand 72 and
mean changes 0.0\*, 0.0, 0.0, -4.2.

\* the ezr-on-ezr cell is 0 by construction; see below.

LIME's and SHAP's own numbers move too, because K comes from EZR's trees and the fix
changes K. `experiment1_tally.csv` has the counts per learner and per dataset family.
Regenerate it with
`python3 experiment1/experiment1_tally.py > experiment1/results/experiment1_tally.csv`.

**Headline.** All three explainers pick features that carry most of the signal. LIME
and SHAP still keep slightly more of it than EZR on LightGBM, 0.8 to 0.9 win units lost
against 2.6 on the separated datasets, but the gap was about 5.5 before the fix and is
now about 1.8. Random loses 17.

**A finding that did not survive.** The original run suggested that LIME's and SHAP's
features help the EZR tree: its score rose on 24 datasets with LIME's top K and 16 with
SHAP's. With the fix it rises on 1 and 0. The features were making up for poor splits.

## The split that matters

| family, LightGBM learner |  n | tree     | wins ezr / lime / shap / rand | mean ezr / lime / shap / rand |
|---------------|---:|----------|-------------------------------|-------------------------------|
| binary_config | 12 | original |  0 / 11 / 10 /  0             | -22.8 / -4.7 / -4.6 / -48.6   |
|               |    | fixed    |  2 / 11 / 10 /  0             |  -9.4 / -3.0 / -3.1 / -48.6   |
| config        | 35 | original | 27 / 35 / 35 / 16             |  -2.5 / -0.6 / -0.3 /  -3.9   |
|               |    | fixed    | 32 / 32 / 34 / 16             |  -0.2 / -0.3 / -0.2 /  -2.0   |
| hpo           | 35 | original | 28 / 35 / 35 / 29             |  -0.6 / -0.1 /  0.1 /  -0.2   |
|               |    | fixed    | 35 / 35 / 35 / 33             |   0.2 /  0.1 /  0.2 /   0.0   |

What remains of the gap sits in the wide feature models. On the 12 `binary_config` files
(88 to 1,044 columns, K of 8 to 10) EZR's features cost LightGBM 9 win units, against 3
for LIME and SHAP. A 50-label tree has only a handful of splits, so its importance
scores say nothing about most of hundreds of columns. The `hpo` family barely tells the
methods apart, and its 35 datasets inflate every win count.

## What not to trust

* **The ezr-on-ezr cell is not a result.** Its median is 0.0 on all 128 datasets.
  When a tree uses K or fewer features, MDI's top K contains all of them, and the
  retrained tree is the same tree. K comes from ezr's own trees, so that is the
  usual case. `e_ezr` is constant 0 and `top()` counts it as best whenever the
  others are at or below 0, which is where its 116 "wins" come from. Compare ezr
  only through `l_ezr`, and compare LIME and SHAP through `e_lime`, `e_shap`.
* **The score is coarse.** The best of 5 picks from half the data often lands on the
  same good row whatever the features, so 77 datasets have all four medians at
  exactly 0 on the ezr learner and 63 on LightGBM. `top()` then ties everything, and
  random is "best" on 72 to 78 datasets. Read the wins only on the 50 separated
  datasets. A finer score (the mean of the top 5, or `-C 1`) has not been run.
* **The separated subset differs between the two runs** (57 and 50 datasets), so its
  rows are not a paired comparison. The all-datasets rows are.
* **K = n on 36 datasets** (25 hpo files, 11 config files), up from 22 before the fix.
  Every method keeps every feature there and every change is 0.
* **Ceiling.** Full LightGBM already scores 100 on 19 datasets and the full tree
  on 19, so a reduced model can tie but never improve there.
* **K favours ezr.** K is how many features ezr's trees need, not how many
  LightGBM needs. ezr's features still lose; a K chosen by LightGBM might widen
  the gap or close it.
* **The labels were chosen with all features.** `likely()` picks rows by
  distance over every x column before any explanation exists, so the reduced
  models train on rows chosen with full-feature knowledge.
* **Unscorable datasets** from C2 (coc1000, pom3, PostgreSQL, Medical_Data,
  A2C_Acrobot, redis) need no oracle here because every score is a lookup, but
  their y is not a function of x, so their rows are noise: random is sole best on
  pom3c, and LightGBM on coc1000 GAINS 24.5 from ezr's features against a full
  score of only 24. Leave them out of any claim.
