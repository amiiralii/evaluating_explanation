# Experiment 4: is it the model or the explainer?

`sh experiment4/sweep.sh 11`, 128 datasets, seeds 0-19 and 20-39, 20 points per
repeat, 50 labels. 13 minutes on battery. `cells_b50_s*.csv` holds every repeat;
`python3 experiment4/experiment4_tally.py` produces `tally.txt`. The cells that
Experiment 2 also has (rule `own`: path on both trees, and LIME, SHAP and random on
LightGBM) match its original and rerun medians on all 128 datasets.

## The rule's verdict: separating model from explainer does not matter

Median over datasets of the mean |change| in win units, judge truth:

| rule | model swap | explainer swap | fresh seeds | best set changes: model / seeds |
|---|---:|---:|---:|---:|
| step | 1.01 | 1.85 | 1.93 | 44 / 36 |
| target | 1.30 | 2.28 | 2.49 | 43 / 48 |

Going from the tree to LightGBM moves the gain less than changing the seeds does.
The same verdict holds on the 79 datasets with a trusted scorer, and on looked-up
points only.

## Where LightGBM's path comes from

LightGBM has no single path. We grow an EZR tree on LightGBM's own predictions for
the same 50 labelled rows and read the path from that. The tree never sees the true
labels, so it approximates LightGBM rather than being a third model of the task. On
up to 500 unseen rows (`fidelity.py`, `fidelity.csv`) its median correlation with
LightGBM is 0.85, against 0.83 for the ordinary EZR tree; it is below 0.7 on 18 of
128 datasets. It is therefore a weak stand-in for LightGBM.

So we also dropped `path` and kept LIME and SHAP (added after the rule was written).
Step rule: model swap 1.17, explainer swap 1.69, fresh seeds 1.92; the best set
changes on 34 datasets with the model, 25 with seeds. Target rule: 1.52, 1.93, 2.53;
23 against 24. The verdict is the same: separation does not matter.

## What does matter (exploratory: these comparisons were not in the rule)

| change one choice | median change | rms, chance removed |
|---|---:|---:|
| model | 1.20 | 2.9 |
| explainer | 2.16 | 6.0 |
| action rule, step to target | 4.38 | 27.4 |
| path uses its own leaf value, not a step | 6.26 | 28.5 |
| fresh seeds | 2.23 | |

With the same step rule on the repaired tree, median gains are path 15.5, LIME
14.9, SHAP 15.1. With its own leaf value, path gains 33.0. With the target rule,
all three gain 27 to 29. The advantage is in WHAT VALUE to move to, not in which
explainer names the feature.

In Experiment 2's comparison with the fixed EZR, EZR is sole best on 79 datasets under
the original rules, on 8 when every method takes one step, and on 7 when every method
uses the best rows' value (end of `tally.txt`).

## The symbolic split problem

`tools/ezr.py` used to score symbolic cuts by counting y values as symbols, so nearly
all cuts tied when y was continuous. This was fixed there on 2026-12-27; `tree0` keeps
the original. Scoring by the sd of y instead (`symcuts_check.txt`,
83 datasets with symbolic columns) lifts the median correlation with unseen rows
from 0.31 to 0.64. It improves by more than 0.1 on 59 datasets and worsens by that
much on none. X264 goes from 0.03 to 0.95.

In Experiment 2's comparison, EZR goes from among the best on 90 datasets (sole
best on 65) to 109 (80). On the 13 datasets where most changes are looked up, its
median gain goes from 15.0 to 39.3, against 40.9 for SHAP. So Experiment 2's
"SHAP beats EZR on complete configuration tables" was mostly this problem.

## What not to trust

* The noise row compares different splits, while the swaps compare cells on the
  same splits, so noise is a strict yardstick. With chance removed the model still
  has a small, repeatable effect (rms 2.9).
* Two models only, both tree based. A linear or neural model could differ.
* `path` on LightGBM is a surrogate, not LightGBM's own logic (see above), and it
  follows LightGBM only moderately.
* The mean effects of the action rule are far larger than its medians: a few
  datasets move a great deal.
* `c7/` still holds results from the original symbolic cuts.
