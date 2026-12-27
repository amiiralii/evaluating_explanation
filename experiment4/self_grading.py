#!/usr/bin/env python3
"""
self_grading.py: when a model grades its own advice, what goes wrong?
Reads the experiment4 cells; self-graded scores come from seeds 0-19 and the
truth they are compared with from seeds 20-39, except inflation (same seeds).
Usage: python3 experiment4/self_grading.py > experiment4/results/self_grading.txt
"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from experiment4_tally import *
from scipy.stats import spearmanr, binomtest
a,b=load(0),load(20); al=sorted(a)
e2={r["dataset"]:r for r in csv.DictReader(open(HERE.parent/"experiment2/results/experiment2_results_full.csv"))}
G={"all":al,"trusted":[d for d in al if float(e2[d]["orc_r"])>=.9],"lookup80":[d for d in al if float(e2[d]["exact_pct"])>=80]}
for n,ds in G.items():
  print('\n',n,len(ds))
  for u in("own","step","target"):
    for m in("tree","lgbm"):
      j=sum(best(a[d],"truth",u,m)!=best(a[d],"model",u,m) for d in ds)
      s=sum(best(a[d],"truth",u,m)!=best(b[d],"truth",u,m) for d in ds)
      # does the self-graded winner truly win? regret, and pairwise order agreement
      hit=tot=0; infl=[]
      for d in ds:
        T={x:median(b[d]["truth",u,m,x]) for x in XAI}; S={x:median(a[d]["model",u,m,x]) for x in XAI}
        infl+=[median(median(a[d]["model",u,m,x])-median(a[d]["truth",u,m,x]) for x in XAI)]
        for x,y in combinations(XAI,2):
          if abs(T[x]-T[y])>1 and abs(S[x]-S[y])>1: tot+=1; hit+=(T[x]>T[y])==(S[x]>S[y])
      print(f"  {u:7}{m:5} judge changes best set {j}, seeds {s}; self-grade orders pairs right {hit}/{tot}={hit/max(tot,1):.2f}; median inflation {median(infl):.1f}")
  R=[spearmanr([median(a[d]["model",u,m,x]) for d in ds],[median(b[d]["truth",u,m,x]) for d in ds])[0] for u in("own","step","target") for m in("tree","lgbm") for x in XAI]
  print("  across datasets, self vs true gain rho: median %.2f range %.2f..%.2f"%(median(R),min(R),max(R)))
