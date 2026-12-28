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

`tools/ezr.py` scores a symbolic cut by counting y values as symbols. Continuous y
values are almost all distinct, so nearly every cut ties and the choice says little
about y. `tree0` keeps that; `tree` scores symbolic cuts by the sd of y, as numeric
cuts already are. `symcuts_check.py` measures the difference. `tools/ezr.py` itself
is unchanged.

## Run

    python3 experiment4/check.py                      # TreeSHAP against brute force
    python3 experiment4/experiment4_separate.py -f data/optimize/misc/auto93.csv
    sh experiment4/sweep.sh                           # both seed sets, all datasets
    python3 experiment4/experiment4_tally.py          # applies the rule above
