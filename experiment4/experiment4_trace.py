#!/usr/bin/env python3
"""
experiment4_trace.py: one test point under every model and explainer pair.
The point is not hand picked: of the test points in seed 0 where every pair suggests a
change, it is the one whose gains lie closest to that seed's average gain in each cell.
Usage: python3 experiment4/experiment4_trace.py -f data/optimize/misc/auto93.csv
"""
from experiment4_separate import *

def cell(data, code, t, win, row, cands, rule, goal) -> o:
  "One suggestion: what changed, the true gain, and whether it was looked up."
  new = act(row, cands, rule, goal)
  if new is None: return None
  at  = next(i for i in range(len(row)) if row[i] != new[i])
  y, exact = real(t, data, code, new)
  return o(at=at, old=row[at], new=new[at], gain=win(y)-win(disty(data,row)), exact=exact, row=new)

if __name__ == "__main__":
  main(the, globals())
  data = Data(csv(csvs(the.file)[0])); code = codes(data); t = Truth(data, code)
  b4   = adds(disty(data,r) for r in data.rows)
  win  = lambda v: 100 * (1 - (v - b4.lo) / (b4.mu - b4.lo + 1e-32))
  the.seed = 0; random.seed(0)
  rows   = random.sample(data.rows, len(data.rows)); half = len(rows)//2
  test, train = clone(data, rows[:half]), clone(data, rows[half:])
  labels = likely(train)
  model  = dict(tree=Ezr(data,code,labels,True), lgbm=Lgbm(data,code,labels))
  some   = random.sample(train.rows, min(train.n,512))
  aux    = {m: Aux(data,code,m,model[m],labels,some) for m in model}
  goal   = goals(data, labels)
  hows   = dict(path=xPath, lime=xLime, shap=xShap)
  every  = []
  for row in random.sample(test.rows, min(the.Points,test.n)):
    cs = {(m,x): f(data,aux[m],row) for m in model for x,f in hows.items()}
    every += [(row, {(m,x,u): cell(data,code,t,win,row,c,u,goal) for (m,x),c in cs.items() for u in RULES})]
  avg  = {k: mean(e[k].gain if e[k] else 0 for _,e in every) for k in every[0][1]}
  full = [(r,e) for r,e in every if all(e.values())]
  if not full: sys.exit("no point where every pair suggests a change")
  row, e = min(full, key=lambda re: sum((re[1][k].gain-avg[k])**2 for k in avg))
  name = data.cols.names
  print(f"{Path(the.file).stem}, seed 0: {len(full)} of {len(every)} points have a change from every pair")
  print("point:", ", ".join(f"{name[i]}={row[i]}" for i in range(len(row)) if name[i][-1] != "X"))
  print(f"its score is {win(disty(data,row)):.1f} (0 average row, 100 best row)\n")
  print(f"{'model':6}{'explainer':10}{'rule':8}{'change':34}{'gain':>7}  scored by   seed average")
  for m in model:
    for x in hows:
      for u in RULES:
        c = e[m,x,u]
        f = lambda v: f"{v:.4g}" if isinstance(v,float) else str(v)
        print(f"{m:6}{x:10}{u:8}{name[c.at]+': '+f(c.old)+' -> '+f(c.new):34}{c.gain:7.1f}  "
              f"{'lookup' if c.exact else 'forest':8}{avg[m,x,u]:12.1f}")
