#!/usr/bin/env python3
"""
validity.py: which cheap measure of an explanation predicts the real gain of following it?

Measures, one number per dataset and method (ezr on its tree, lime and shap on LightGBM):
    self       self-graded gain, same action rule       experiment4, seeds 0-19
    retrain    LightGBM retrained on the top features   experiment1, seeds 0-19
    stable     similarity after a small perturbation    experiment3, seeds 0-19
    fixed      no measure: always ezr, then shap, then lime
    truth      the real gain itself, a ceiling          experiment4, seeds 0-19
All are checked against the real gain on seeds 40-59 and 60-79 (averaged).

    pairs   over pairs of methods in one dataset whose real gains differ by more than 1,
            how often the measure orders them right. A tie counts as half; ties are shown.
            p is a sign test over datasets: is a dataset more often above half than below?
    rho     Spearman over datasets, within a method (median of the three)

Exploratory: no rule was fixed before these data were seen.
Usage: python3 experiment4/validity.py > experiment4/results/validity.txt
"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from experiment4_tally import *
from scipy.stats import spearmanr, binomtest

MS   = {"ezr":("tree","path"), "lime":("lgbm","lime"), "shap":("lgbm","shap")}
read = lambda f: {r["dataset"]: r for r in csv.DictReader(open(HERE.parent/f))}

def pairs(ds, F, T, ms) -> tuple:
  "Share of clear pairs ordered right, pairs, ties, datasets above and below half."
  hit = tie = n = up = down = 0
  for d in ds:
    s, k = 0, 0
    for x,y in combinations(ms, 2):
      if abs(T[d,x]-T[d,y]) <= 1: continue
      f = F[d,x]-F[d,y]; k += 1
      if abs(f) < 1e-9: tie += 1; s += .5
      else: s += (f > 0) == (T[d,x] > T[d,y])
    n += k; hit += s; up += s > k/2; down += s < k/2
  return hit/max(n,1), n, tie, up, down

if __name__ == "__main__":
  a, b, c = load(0), load(40), load(60)
  e1, e3  = read("experiment1/results/experiment1_results_full.csv"), read("experiment3/results/experiment3_results.csv")
  e2 = read("experiment2/results/experiment2_results_full.csv")
  al = sorted(a)
  G  = {"ALL": al, "TRUSTED SCORER": [d for d in al if float(e2[d]["orc_r"]) >= .9],
        "MOSTLY LOOKED UP": [d for d in al if float(e2[d]["exact_pct"]) >= 80]}
  for u in ("own","step","target"):
    T = {(d,x): mean(median(r[d][("truth",u)+MS[x]]) for r in (b,c)) for d in al for x in MS}
    F = {"self":    {(d,x): median(a[d][("model",u)+MS[x]]) for d in al for x in MS},
         "retrain": {(d,x): float(e1[d]["l_"+x]) for d in al for x in MS},
         "stable":  {(d,x): float(e3[d][x]) for d in al for x in MS},
         "fixed":   {(d,x): ["lime","shap","ezr"].index(x) for d in al for x in MS},
         "truth":   {(d,x): median(a[d][("truth",u)+MS[x]]) for d in al for x in MS}}
    for g,ds in G.items():
      print(f"\naction rule {u}, {g}, {len(ds)} datasets")
      for m,f in F.items():
        h,n,tie,up,down = pairs(ds, f, T, list(MS))
        h2,n2,*_ = pairs(ds, f, T, ["lime","shap"])
        rho = [0] if m == "fixed" else [spearmanr([f[d,x] for d in ds], [T[d,x] for d in ds])[0] for x in MS]
        p_  = binomtest(up, up+down).pvalue if up+down else 1
        print(f"  {m:8} pairs {100*h:3.0f}% of {n:3} (ties {tie:3})  datasets {up:3} up {down:3} down p={p_:.0e}"
              f"   lime vs shap only {100*h2:3.0f}% of {n2:2}   rho {median(rho):5.2f}")
