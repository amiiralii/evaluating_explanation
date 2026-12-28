#!/usr/bin/env python3
"""
experiment4_tally.py: apply README.md's decision rule to the two seed sets.
Usage: python3 experiment4/experiment4_tally.py [budget]        default 50
"""
import csv, sys, math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean, median
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent)]
import numpy as np
from scipy.stats import wilcoxon
from tools.stats import top

B   = sys.argv[1] if len(sys.argv) > 1 else "50"
XAI = ["path", "lime", "shap"]

def load(s) -> dict:
  "{dataset: {(judge,rule,model,explainer): 20 repeat means}}"
  out = defaultdict(dict)
  with open(HERE/f"results/cells_b{B}_s{s}.csv") as f:
    for d,j,u,m,x,*v in csv.reader(f):
      out[d][j,u,m,x] = [float(a) for a in v if a != "nan"]
  return out

def best(cells, j, u, m, xs=XAI) -> frozenset:
  "Explainers top() cannot separate from the best, for one model."
  return frozenset(top({x: cells[j,u,m,x] for x in xs}, reverse=True))

def p(a, b) -> float:
  "Paired Wilcoxon over datasets."
  d = np.array(a) - np.array(b)
  return 1.0 if not d.any() else float(wilcoxon(d).pvalue)

def judge(title, ds, a, b, j, u, models) -> None:
  "Print the swaps, the winner changes, and the verdict."
  swapM, swapX, noise, chM, chN, dis = [], [], [], 0, 0, 0
  for d in ds:
    M = lambda run,m,x: median(run[d][j,u,m,x])
    swapM += [mean(abs(M(a,m,x)-M(a,n,x)) for x in XAI for m,n in combinations(models,2))]
    swapX += [mean(abs(M(a,m,x)-M(a,m,y)) for m in models for x,y in combinations(XAI,2))]
    noise += [mean(abs(M(a,m,x)-M(b,m,x)) for m in models for x in XAI)]
    ba, bb = [[best(r[d],j,u,m) for m in models] for r in (a,b)]
    chM += ba[0] != ba[1]; dis += not (ba[0] & ba[1])
    chN += mean(x != y for x,y in zip(ba,bb))
  pm, px = p(swapM, noise), p(swapM, swapX)
  hit = median(swapM) > median(noise) and mean(swapM) > mean(noise) and pm < .01 and chM > chN
  print(f"\n{title}: {len(ds)} datasets, judge={j}, rule={u}, models={'/'.join(models)}")
  for n,v in (("model swap",swapM), ("explainer swap",swapX), ("noise",noise)):
    print(f"  {n:15} median {median(v):6.2f}   mean {mean(v):6.2f}")
  print(f"  model swap above noise p={pm:.1e}, model vs explainer swap p={px:.1e}, "
        f"model swap larger on {sum(x>y for x,y in zip(swapM,swapX))}")
  print(f"  best set changes: with model {chM} (disjoint {dis}), with fresh seeds {chN:.0f}")
  print("  VERDICT:", "separation matters" if hit else "separation does not matter")

def repeats(ds, a, b, u) -> None:
  """Not in the rule: a swap's true size with chance removed. The same signed difference is
  measured in both seed sets; noise is independent, so the mean product keeps only signal."""
  for n,pairs in (("model swap",   [((m,x),(k,x)) for x in XAI for m,k in [("tree","lgbm")]]),
                  ("explainer swap",[((m,x),(m,y)) for m in ("tree","lgbm") for x,y in combinations(XAI,2)])):
    D = lambda r: np.array([[median(r[d]["truth",u,*p])-median(r[d]["truth",u,*q]) for p,q in pairs] for d in ds])
    A, C = D(a), D(b)
    print(f"  exploratory, rule={u}: {n:15} rms with noise removed {max(0,(A*C).mean())**.5:5.2f}, "
          f"agreement between seed sets r={np.corrcoef(A.ravel(),C.ravel())[0,1]:.2f}")

def factors(title, ds, a, b, j="truth") -> None:
  """Not in the rule: change ONE choice, hold the rest, and see how far the gain moves.
  Models tree and lgbm; medians per dataset; rms has chance removed as in repeats()."""
  MS, US = ["tree","lgbm"], ["step","target"]
  P = {"model":       [((u,"tree",x),(u,"lgbm",x)) for u in US for x in XAI],
       "explainer":   [((u,m,x),(u,m,y)) for u in US for m in MS for x,y in combinations(XAI,2)],
       "action rule": [(("step",m,x),("target",m,x)) for m in MS for x in XAI],
       "path's own value, not a step": [(("step",m,"path"),("own",m,"path")) for m in MS]}
  if "path" not in XAI: P.popitem()
  M = lambda r,d,k: median(r[d][(j,)+k])
  print(f"\n{title}, {len(ds)} datasets: how far one choice moves the gain (exploratory)")
  for n,pairs in P.items():
    D    = lambda r: np.array([[M(r,d,p)-M(r,d,q) for p,q in pairs] for d in ds])
    A, C = D(a), D(b)
    print(f"  {n:29} median |change| {np.median(np.abs(A).mean(1)):5.2f}  mean {np.abs(A).mean():5.2f}  "
          f"rms, chance removed {max(0,(A*C).mean())**.5:5.2f}")
  N = [mean(abs(M(a,d,(u,m,x))-M(b,d,(u,m,x))) for u in US for m in MS for x in XAI) for d in ds]
  print(f"  {'fresh seeds':29} median |change| {median(N):5.2f}  mean {mean(N):5.2f}")
  seeds = mean(sum(best(a[d],j,u,m) != best(b[d],j,u,m) for d in ds) for u in US for m in MS)
  print(f"  best explainers change with: fresh seeds {seeds:.0f}, model "
        f"{mean(sum(best(a[d],j,u,'tree') != best(a[d],j,u,'lgbm') for d in ds) for u in US):.0f}, step to target "
        f"{mean(sum(best(a[d],j,'step',m) != best(a[d],j,'target',m) for d in ds) for m in MS):.0f}, step to own "
        f"{mean(sum(best(a[d],j,'step',m) != best(a[d],j,'own',m) for d in ds) for m in MS):.0f}")

def wins(title, ds, a, j, u) -> None:
  "How often each explainer is among the best, or alone, on each model."
  print(f"\n{title}: judge={j}, rule={u}   (among best / sole best / median gain)")
  for m in ["tree0","tree","lgbm"]:
    c, s = Counter(), Counter()
    for d in ds:
      w = best(a[d],j,u,m,XAI+["rand"]); c.update(w)
      if len(w) == 1: s.update(w)
    print(f"  {m:6}", "  ".join(f"{x} {c[x]:3}/{s[x]:3}/{median(median(a[d][j,u,m,x]) for d in ds):5.1f}"
                                for x in XAI+["rand"]))

if __name__ == "__main__":
  a, b = load(0), load(20)
  E2   = lambda s: {r["dataset"]: r for r in csv.DictReader(
          open(HERE.parent/f"experiment2/results/{s}experiment2_results_full.csv"))}
  e2, old = E2(""), E2("original_splits/")
  al   = sorted(a)
  bad  = [d for d in al if B == "50" and any(abs(median(a[d]["truth","own",m,x]) - float(e[d][k])) > .051
          for e,m,x,k in ((old,"tree0","path","ezr"),(e2,"tree","path","ezr"),
                          (e2,"lgbm","lime","lime"),(e2,"lgbm","shap","shap"),(e2,"lgbm","rand","rand")))]
  good = [d for d in al if float(e2[d]["orc_r"]) >= .9]
  look = lambda u: [d for d in al if all(len(r[d]["look",u,m,x]) >= 10
                    for r in (a,b) for m in ("tree","lgbm") for x in XAI)]
  sy   = [d for d in al if a[d]["truth","own","tree0","path"] != a[d]["truth","own","tree","path"]]
  print(f"{len(al)} datasets; {len(bad)} fail to reproduce experiment2: {bad[:9]}")
  for u in ("step","target"):
    judge("ALL", al, a, b, "truth", u, ["tree","lgbm"])
    judge("TRUSTED SCORER", good, a, b, "truth", u, ["tree","lgbm"])
    judge("LOOKED UP POINTS ONLY", look(u), a, b, "look", u, ["tree","lgbm"])
    repeats(al, a, b, u)
  XAI[:] = ["lime","shap"]                     # lgbm's path is a surrogate: drop it and see
  for u in ("step","target"): judge("WITHOUT PATH (not in the rule)", al, a, b, "truth", u, ["tree","lgbm"])
  factors("WITHOUT PATH", al, a, b)
  XAI[:] = ["path","lime","shap"]
  judge("REPAIRING THE TREE", sy, a, b, "truth", "step", ["tree0","tree"])
  factors("ALL", al, a, b)
  factors("TRUSTED SCORER", good, a, b)
  for u in ("own","step","target"): wins("ALL", al, a, "truth", u)
  full = [d for d in al if float(e2[d]["exact_pct"]) >= 80]
  for u in ("own","target"): wins(f"MOSTLY LOOKED UP, {len(full)} datasets", full, a, "truth", u)
  wins("ALL, self-graded", al, a, "model", "own")
  wins("TREE CHANGED BY THE REPAIR", sy, a, "truth", "own")
  own = {d: dict(ezr0=a[d]["truth","own","tree0","path"], ezr=a[d]["truth","own","tree","path"],
                 lime=a[d]["truth","own","lgbm","lime"], shap=a[d]["truth","own","lgbm","shap"]) for d in al}
  for k in ("ezr0","ezr"):
    c, s = Counter(), Counter()
    for d in al:
      w = top({x:own[d][x] for x in (k,"lime","shap")}, reverse=True); c.update(w)
      if len(w) == 1: s.update(w)
    print(f"\nexperiment2's comparison with {k}: best {dict(c)}  sole {dict(s)}")
  print("\nexperiment2's four methods with the fixed ezr, one action rule for all (own: experiment2's rules)")
  for u in ("own","step","target"):
    c, s = Counter(), Counter()
    for d in al:
      w = top({x: a[d]["truth",u,m,k] for x,m,k in (("ezr","tree","path"),("lime","lgbm","lime"),
              ("shap","lgbm","shap"),("rand","lgbm","rand"))}, reverse=True)
      c.update(w)
      if len(w) == 1: s.update(w)
    print(f"  {u:7}", "  ".join(f"{x} {c[x]:3}/{s[x]:3}" for x in ("ezr","lime","shap","rand")), "  (among best / sole best)")
