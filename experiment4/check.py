#!/usr/bin/env python3
"check.py: test experiment4's TreeSHAP and vectorized tree predictions against brute force."
import sys, math, random
from itertools import combinations
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from experiment4_separate import *

def expect(node, row, S) -> float:
  "Mean prediction when only the columns in S are known; the rest follow the row shares."
  if not node.kids: return node.mu
  ns   = [len(k.rows) for k in node.kids]
  stay = max(0, len(node.rows)-ns[0]) if len(ns) == 1 else 0
  if node.kids[0].how[1] in S:
    for k in node.kids:
      if treeSelects(row, *k.how): return expect(k, row, S)
    return node.mu
  return (sum(n*expect(k,row,S) for k,n in zip(node.kids,ns)) + stay*node.mu)/(sum(ns)+stay)

def brute(tree, row, ats) -> dict:
  "Shapley values by enumerating every coalition."
  d, out = len(ats), {}
  for i in ats:
    rest = [a for a in ats if a != i]
    out[i] = sum(math.factorial(s)*math.factorial(d-1-s)/math.factorial(d)
                 * (expect(tree,row,set(S)|{i}) - expect(tree,row,set(S)))
                 for s in range(d) for S in combinations(rest, s))
  return out

for f in ["misc/auto93.csv", "config/Apache_AllMeasurements.csv", "config/SS-N.csv"]:
  data = Data(csv(str(HERE.parent/"data/optimize"/f))); code = codes(data)
  pos  = {c.at:j for j,c in enumerate(data.cols.x)}
  worst = gap = n = 0
  for seed in range(5):
    random.seed(seed); the.seed = seed
    for fix in (False, True):
      m    = Ezr(data, code, likely(clone(data, random.sample(data.rows, len(data.rows)//2))), fix)
      ats  = sorted({s[0] for _,st in m.leaves for s in st})
      rows = random.sample(data.rows, 8)
      phi  = treeShap(m.leaves, rows, pos)
      for r,p in zip(rows, phi):
        b = brute(m.tree, r, ats); n += 1
        worst = max([worst] + [abs(p[pos[a]]-b[a]) for a in ats])
      full = [r for r in data.rows if "?" not in r][:200]
      gap  = max(gap, np.abs(m.predictX(encode(data,code,full)) - [m.predict(r) for r in full]).max())
  assert worst < 1e-9 and gap < 1e-9, (f, worst, gap)
  print(f"ok {f:36} {n} rows, worst shap error {worst:.1e}, worst prediction gap {gap:.1e}")
