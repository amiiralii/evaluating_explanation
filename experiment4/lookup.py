#!/usr/bin/env python3
"""
lookup.py: does the action rule matter when NO outcome is estimated?

In experiment 4 a one-sd step often lands between the values in the table, so a forest
scores it, while the best rows' value is more often a real one. Here the step is snapped
to the nearest value that occurs in the column, on the advised side, and a case counts
only if BOTH changed rows (step and target) are in the table. No forest is used.

Test, written before the run: take the datasets with at least 30 such cases in which
the two rules propose different values, one mean per dataset. If target gains more than
step (one-sided paired Wilcoxon, p < 0.01) the claim holds on measured outcomes. If not,
the paper must say that it rests on the forest.

Prints one csv row per dataset:
    dataset, cases (a point with a model and explainer that suggests something),
    cases where both rules propose the same value, cases with different values and both
    looked up, mean gain of step, mean gain of target over those
Usage: python3 experiment4/lookup.py FILE...       seeds 40-59, 20 points, budget 50
       python3 experiment4/lookup.py results.csv   apply the test
"""
from experiment4_separate import *
from bisect import bisect_left, bisect_right

def snap(col, vals, v, sign) -> Any:
  "One sd along sign, then the nearest value in the column that is on that side of v."
  if col.it is Sym: return nudge(col, v, sign)
  v    = mid(col) if v == "?" else v
  side = vals[bisect_right(vals, v):] if sign > 0 else vals[:bisect_left(vals, v)]
  want = v + sign*the.Step*col.sd
  return min(side, key=lambda u: abs(u-want)) if side else None

def one(file) -> str:
  "All cases for one dataset."
  data = Data(csv(file)); code = codes(data)
  seen = {}
  for x,r in zip(encode(data, code, data.rows), data.rows):
    seen.setdefault(tuple(x), []).append(disty(data,r))
  vals = {c.at: sorted({r[c.at] for r in data.rows if r[c.at] != "?"}) for c in data.cols.x if c.it is Num}
  b4   = adds(disty(data,r) for r in data.rows)
  win  = lambda v: 100 * (1 - (v - b4.lo) / (b4.mu - b4.lo + 1e-32))
  n = same = 0; got = []
  for seed in range(40, 60):
    the.seed = seed; random.seed(seed)
    rows   = random.sample(data.rows, len(data.rows)); half = len(rows)//2
    test, train = clone(data, rows[:half]), clone(data, rows[half:])
    labels = likely(train)
    model  = dict(tree=Ezr(data, code, labels, True), lgbm=Lgbm(data, code, labels))
    some   = random.sample(train.rows, min(train.n,512))
    aux    = {m: Aux(data, code, m, model[m], labels, some) for m in model}
    goal   = goals(data, labels)
    for row in random.sample(test.rows, min(the.Points, test.n)):
      was = win(disty(data, row))
      for m in model:
        for f in (xPath, xLime, xShap):
          for col, sign, _ in f(data, aux[m], row)[:1]:
            a, b = snap(col, vals.get(col.at), row[col.at], sign), goal[col.at]
            if a is None or b is None: continue
            n += 1
            if a == b: same += 1; continue
            ys = []
            for v in (a, b):
              new = row[:]; new[col.at] = v
              hit = seen.get(tuple(encode(data, code, [new])[0]))
              ys += [win(mean(hit)) - was if hit else None]
            if None not in ys: got += [ys]
  s, t = [mean(c) for c in zip(*got)] if got else (math.nan, math.nan)
  return f"{Path(file).stem},{n},{same},{len(got)},{s:.2f},{t:.2f}"

def verdict(file) -> None:
  "Apply the test in the docstring."
  from scipy.stats import wilcoxon
  rs = [l.strip().split(",") for l in open(file)]
  ok = [(float(r[4]), float(r[5])) for r in rs if int(r[3]) >= 30]
  d  = [t-s for s,t in ok]
  print(f"{len(rs)} datasets, {len(ok)} with 30 or more measured cases where the rules differ")
  print(f"median gain: step {median(s for s,_ in ok):.1f}, target {median(t for _,t in ok):.1f}; "
        f"target higher on {sum(x>0 for x in d)}, lower on {sum(x<0 for x in d)}; "
        f"p={wilcoxon(d, alternative='greater').pvalue:.1e}")
  print("median share of cases where both rules propose the same value: "
        f"{median(int(r[2])/max(1,int(r[1])) for r in rs):.2f}")

if __name__ == "__main__":
  fs = [a for a in sys.argv[1:] if a.endswith(".csv")]
  if len(fs) == 1 and "results" in fs[0]: verdict(fs[0])
  else:
    for f in fs: print(one(f), flush=True)
