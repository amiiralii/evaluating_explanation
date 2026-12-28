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

## The action rule, confirmed on new seeds

The test was written in `README.md` and committed before seeds 40-79 were run.
`confirm.txt` has every number. All three parts hold at budget 50 (p < 1e-6 each), and
also without `path` on LightGBM, on the 79 trusted datasets, and at budgets 25 and 100.

| labels | action rule change | explainer change | fresh seeds | gain, step / target | path gain, step / own value |
|---:|---:|---:|---:|---:|---:|
| 25 | 3.10 | 1.68 | 2.14 | 14.0 / 26.2 | 13.6 / 26.2 |
| 50 | 4.12 | 1.77 | 2.16 | 16.3 / 32.4 | 16.7 / 33.4 |
| 100 | 5.22 | 2.02 | 2.10 | 17.5 / 31.5 | 17.5 / 34.8 |

The verdict on separation (model against explainer) is also unchanged at all three
budgets on these seeds: it does not matter for true gain.

## Does the action rule matter on measured outcomes? Yes, for numeric settings

On the 13 datasets where at least 80% of Experiment 2's changes are looked up, the
action rule changes nothing (gain 41.1 with `step`, 40.0 with `target`), so the main
result leans on the forest. `lookup.py` tests it without the forest. It snaps the step
to a value that exists in the table and keeps only the cases where both changed rows are
in the table. Its test was committed before the run (`lookup.csv`, `lookup.txt`).

* **The test passes**: 46 datasets have 30 or more such cases, and `target` beats `step`
  (p = 0.0076). The overall medians are close, 15.2 against 14.2, and `target` is higher
  on 27 datasets and lower on 19.
* **The effect sits in numeric settings** (split made afterwards). On the 18 all-numeric
  datasets the measured gain goes from 28.4 to 60.9, higher on 16. On the 13
  all-symbolic ones it goes from 1.5 to 0.0, higher on 4. On the 15 mixed ones it goes
  from 9.0 to 0.0, higher on 7; 7 of those 15 are feature models with at least 256
  columns, almost all on/off, and `target` gains 0 on all 7. It is higher on 7 of the
  other 8.
* **Why**: a symbolic setting offers few other values, often one. On all-symbolic
  datasets both rules propose the same value in a median 95% of cases. On the 13 mostly
  looked-up datasets it is 96%.
* `lookup.py` tries only an explanation's first feature, so a `target` equal to the
  current value counts as no change and gains 0. That works against `target`.

The same split appears in `confirm.txt`: at 50 labels `target` gains 32.6 against 18.0 on
numeric datasets, 29.7 against 9.0 on mixed ones, and 42.2 against 42.5 on symbolic ones.
Most of the mixed datasets have too few measured cases, so there the effect is mainly the
forest's estimate.

## Which cheap measures predict the real gain (exploratory)

`validity.py` asks whether a measure from seeds 0-19 orders two methods the way their
real gains on seeds 40-79 do, over pairs that differ by more than 1. Half is chance.

| measure | LIME vs SHAP, own / target rule | all pairs, own / step / target rule |
|---|---:|---:|
| self-graded gain | 80% / 90% | 83% / 59% / 71% |
| stability (Experiment 3) | 50% / 76% | 74% / 44% / 67% |
| retraining on top features (Experiment 1) | 53% / 48% | 55% / 57% / 55% |
| no measure, always EZR then SHAP then LIME | 54% / 82% | 76% / 46% / 69% |
| real gain on other seeds (ceiling) | 88% / 88% | 94% / 86% / 85% |

* Self-grading ranks explainers of the SAME model well. It ranks methods on different
  models poorly, because the EZR tree overstates its gains far more than LightGBM does.
* Stability looks useful under Experiment 2's own rules only because EZR is both the
  most stable and the best there. With one step for all it is no better than chance.
* Retraining ties on two thirds of the pairs, so it seldom says anything It beats the
  fixed order only under the step rule (57% against 46%).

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

* New seeds rule out luck in the splits, not in the choice of datasets. The same 128
  files are used throughout.
* The `target` rule uses the best labelled rows, which no explanation supplies. It helps
  random advice too (median 6.6). So it shows that the value matters, not that LIME or
  SHAP can state it. Only `path` states a value itself.
* `validity.py` was written after seeing seeds 0-39, with no rule fixed in advance. On the
  13 mostly looked-up datasets it has only 27 pairs, too few to rank the measures.

* The noise row compares different splits, while the swaps compare cells on the
  same splits, so noise is a strict yardstick. With chance removed the model still
  has a small, repeatable effect (rms 2.9).
* Two models only, both tree based. A linear or neural model could differ.
* `path` on LightGBM is a surrogate, not LightGBM's own logic (see above), and it
  follows LightGBM only moderately.
* The mean effects of the action rule are far larger than its medians: a few
  datasets move a great deal.
* `c7/` still holds results from the original symbolic cuts.
