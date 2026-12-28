# Experiment 3 / C7: direct-perturbation stability

**Rerun on 2026-12-27 with EZR's symbolic splits fixed** (`_symCuts` in
`tools/ezr.py` used to count continuous y values as symbols, so nearly every cut
tied). Everything below uses the fixed EZR. The original results are in
`original_splits/` and are quoted beside the new ones where they matter.

Run on all 128 CSV datasets under `data/optimize/`.
The five-column report is `experiment3_results.csv`. Every dataset produced a row;
all scores are finite and between 0 and 1. `sweep.err` is empty.

## Reproduce

From the repository root:

```sh
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
    sh experiment3/sweep.sh 10 data/optimize
```

The runner sets `PYTHONHASHSEED=0`. Each dataset uses 20 seeded 50/50 splits,
20 sampled test points per split, up to 50 bought training labels, and 1,000
samples per LIME explanation. One feature changes directly: a numeric step is
nominally 5% of its observed range, rounded for integers and clipped to bounds;
a categorical value switches to another observed category. Explanations retain
the top three nonzero weights by magnitude.

The primary score compares signed explanation weights before and after the
perturbation, only on pairs whose predictions differ by at most 5% under BOTH
EZR and LightGBM. Prediction closeness uses symmetric percentage difference.
Each dataset score is the median of its repeat means. `best` compares EZR,
LIME and SHAP using `tools/stats.top()`. Scores are rounded to three decimals.

## Summary

| Method | Median score, original / fixed | Among best, original / fixed | Sole best, original / fixed |
|---|---:|---:|---:|
| EZR | 1.000 / 1.000 | 123 / 128 | 83 / 91 |
| LIME | 0.926 / 0.928 | 6 / 0 | 2 / 0 |
| SHAP | 0.981 / 0.980 | 42 / 37 | 2 / 0 |

LIME and SHAP move a little although LightGBM is the same, because a point only counts
when the EZR prediction is also close, and the fixed tree changes which points qualify.

Best-method counts include ties, so they need not sum to 128. The median dataset
score gives each dataset equal weight; it is not a pooled point-level score.
All 128 datasets are included in this summary, without selecting a subset.

## What not to trust

- These measure explanation stability under the chosen perturbations, not model
  accuracy, explanation faithfulness, or whether advice improves a real outcome.
- EZR's path and derived weights are constant within a tree leaf. Its high score
  can therefore reflect that structure. The compact report does not retain
  per-dataset same-leaf coverage or cross-leaf scores, so this report alone
  cannot establish stability across tree boundaries.
- Filtering for close predictions selects flat regions. The compact report
  does not retain close-pair counts or repeat coverage; every score is finite,
  but datasets need not contribute equally many eligible pairs.
- Direct perturbations can produce infeasible or unobserved configurations.
  Integer steps and categorical switches may exceed a small numeric change.
- Top-three selection, step size and the 5% prediction tolerance are fixed
  settings here. Their sensitivity has not been evaluated.
- Random and same-input diagnostics are computed internally but are absent
  from the requested compact report. It cannot establish performance relative
  to Random or separate LIME sampling noise from perturbation effects.
- Empty explanations can score 1, and a rounded median of 1.000 does not imply
  every explanation pair was identical. The detailed trace shows these metrics
  and scoring conventions for a worked example, not an aggregate validation.
