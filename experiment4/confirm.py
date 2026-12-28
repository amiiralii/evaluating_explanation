#!/usr/bin/env python3
"""
confirm.py: apply README.md's action-rule test to two fresh seed sets.
Usage: python3 experiment4/confirm.py [budget] [first] [second]      default 50 40 60
"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import experiment4_tally as t
from experiment4_tally import *

def less(a, b) -> float:
  "One-sided paired Wilcoxon p that a exceeds b."
  d = np.array(a) - np.array(b)
  return 1.0 if not d.any() else float(wilcoxon(d, alternative="greater").pvalue)

def test(title, ds, a, b, cells) -> None:
  "The three tests, over the (model, explainer) cells given; a,b averaged for direction."
  M  = lambda r,d,u,c: median(r[d][("truth",u)+c])
  G  = lambda d,u,c: (M(a,d,u,c) + M(b,d,u,c))/2
  US = ("step","target")
  sw = [(p,q) for p,q in combinations(cells,2) if p[0] == q[0]]
  rule  = [mean(abs(G(d,"step",c)-G(d,"target",c)) for c in cells) for d in ds]
  xai   = [mean(abs(G(d,u,p)-G(d,u,q)) for u in US for p,q in sw) for d in ds]
  noise = [mean(abs(M(a,d,u,c)-M(b,d,u,c)) for u in US for c in cells) for d in ds]
  s, g  = [[mean(G(d,u,c) for c in cells) for d in ds] for u in US]
  own, one = [[G(d,u,("tree","path")) for d in ds] for u in ("own","step")]
  ok = [less(rule,xai) < .01 and less(rule,noise) < .01, less(g,s) < .01, less(own,one) < .01]
  print(f"\n{title}: {len(ds)} datasets")
  print(f"  1 size       rule {median(rule):.2f}  explainer {median(xai):.2f}  noise {median(noise):.2f}"
        f"   p {less(rule,xai):.1e} {less(rule,noise):.1e}   {ok[0]}")
  print(f"  2 direction  target {median(g):.1f}  step {median(s):.1f}   p {less(g,s):.1e}"
        f"   target higher on {sum(x>y for x,y in zip(g,s))}   {ok[1]}")
  print(f"  3 path       own {median(own):.1f}  step {median(one):.1f}   p {less(own,one):.1e}"
        f"   own higher on {sum(x>y for x,y in zip(own,one))}   {ok[2]}")

def kinds() -> dict:
  "{dataset: numeric, symbolic or mixed}, by its x columns."
  out = {}
  for f in (HERE.parent/"data/optimize").glob("*/*.csv"):
    x = [c.strip() for c in next(csv.reader(open(f))) if c.strip()[-1] not in "+-X"]
    n = sum(c[0].isupper() for c in x)
    out[f.stem] = "numeric" if n == len(x) else "mixed" if n else "symbolic"
  return out

if __name__ == "__main__":
  B, s1, s2 = (sys.argv[1:] + ["50","40","60"][len(sys.argv)-1:])[:3]
  t.B  = B
  a, b = t.load(s1), t.load(s2)
  e2   = {r["dataset"]: r for r in csv.DictReader(
          open(HERE.parent/"experiment2/results/experiment2_results_full.csv"))}
  orc  = {d: float(r["orc_r"]) for d,r in e2.items()}
  al   = sorted(a)
  every = [(m,x) for m in ("tree","lgbm") for x in ("path","lime","shap")]
  print(f"budget {B}, seeds from {s1} and {s2}")
  test("MAIN", al, a, b, every)
  test("WITHOUT PATH ON LGBM", al, a, b, [c for c in every if c != ("lgbm","path")])
  test("TRUSTED SCORER", [d for d in al if orc[d] >= .9], a, b, every)
  # added after the main test had passed
  test("AFTERWARDS: MOSTLY LOOKED UP", [d for d in al if float(e2[d]["exact_pct"]) >= 80], a, b, every)
  k = kinds()
  for n in ("numeric","mixed","symbolic"): test("AFTERWARDS: ALL SETTINGS "+n.upper() if n != "mixed" else "AFTERWARDS: MIXED",
                                                [d for d in al if k[d] == n], a, b, every)
