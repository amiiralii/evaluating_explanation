# Experiment 4: is it the model or the explainer?

Experiments 1 to 3 let EZR explain its own tree and LIME and SHAP explain
LightGBM. A win there can come from either. Here every explainer explains every
model, on the splits, labels and test points of Experiment 2. The module
docstring of `experiment4_separate.py` defines each cell.

## The decision rule (written before the full sweep)

Judge `truth`, action rule `step` (then `target` as a second reading), models
`tree` and `lgbm`, explainers `path`, `lime`, `shap`. For each dataset, from the
medians of 20 repeats:

* **model swap**: mean |difference| between the two models, same explainer;
* **explainer swap**: mean |difference| between two explainers, same model;
* **noise**: mean |difference| between seeds 0-19 and 20-39, same cell.

The separation **matters** if, over datasets, the model swap exceeds noise
(paired Wilcoxon, p < 0.01) and the set of best explainers changes with the model
on more datasets than it does with fresh seeds. If either fails, it does **not
matter** and the paper should say so. If it matters, the larger of the two swaps
(paired Wilcoxon, p < 0.01, else a tie) says what a comparison really measures.

## LightGBM's path is a surrogate

LightGBM has no single path, so its `path` is read from an EZR tree grown on
LightGBM's predictions for the 50 labelled rows. `fidelity.py` measures how well that
tree follows LightGBM, and the tally repeats the verdict without `path`. Both were
added after the sweep.

## Two trees

`tools/ezr.py` used to score a symbolic cut by counting y values as symbols. Continuous
y values are almost all distinct, so nearly every cut tied and the choice said little
about y. `tree0` keeps that; `tree` scores symbolic cuts by the sd of y, as numeric cuts
already were. `symcuts_check.py` measures the difference. `tools/ezr.py` was changed to
match `tree` after the sweep of seeds 0-39.

## Run

    python3 experiment4/check.py                      # TreeSHAP against brute force
    python3 experiment4/experiment4_separate.py -f data/optimize/misc/auto93.csv
    sh experiment4/sweep.sh                           # both seed sets, all datasets
    python3 experiment4/experiment4_tally.py          # applies the rule above

## Confirming the action rule (written before seeds 40-79 were run)

Seeds 0-39 suggested that WHAT VALUE an explanation moves a feature to matters more
than which explainer or model names the feature. That was exploratory. `confirm.py`
tests it on seeds 40-59 and 60-79, judge `truth`, models `tree` and `lgbm`,
explainers `path`, `lime`, `shap`, one number per dataset, budget 50. All three
must hold, each by a paired one-sided Wilcoxon over datasets at p < 0.01:

1. **size**: the mean |change| from `step` to `target` (same model, same explainer)
   exceeds both the explainer swap and the noise between the two seed sets;
2. **direction**: `target` gains more than `step`, averaged over the same cells;
3. **path**: on `tree`, `path` gains more with its `own` leaf value than with `step`.

If 1 fails, the action rule is not the larger factor and the paper must say so. If
only 2 or 3 fails, the paper reports the size without claiming that direction.
The test is repeated without `path` on `lgbm`, on datasets with a trusted scorer
(`orc_r` >= 0.9), and at budgets 25 and 100. Those are reported, not used to rescue a
failed main test. New seeds only rule out luck in the splits. The 128 datasets are
the same, so this says nothing about new datasets.

## Reproduce

From the repo root, on python 3.12.6 with the versions below. Times are for 10 jobs
on a laptop.

```sh
sh experiment4/sweep.sh 10 data/optimize 50             # seeds 0-39, about 13 minutes
for b in 50 25 100; do sh experiment4/sweep.sh 10 data/optimize $b 40 60; done
python3 experiment4/experiment4_tally.py > experiment4/results/tally.txt
for b in 50 25 100; do python3 experiment4/confirm.py $b 40 60; echo; done > experiment4/results/confirm.txt
python3 experiment4/self_grading.py > experiment4/results/self_grading.txt
python3 experiment4/validity.py > experiment4/results/validity.txt
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1
find data/optimize -name '*.csv' | xargs -P 10 -n 1 python3 experiment4/lookup.py | sort > experiment4/results/lookup.csv
python3 experiment4/lookup.py experiment4/results/lookup.csv > experiment4/results/lookup.txt
```

`confirm.py`, `validity.py` and the tally also read the results of Experiments 1 to 3.

* numpy 2.3.5
* scipy 1.16.2
* scikit-learn 1.7.2
* lightgbm 4.6.0
* shap 0.50.0
* lime 0.2.0.1
* sympy 1.14.0
