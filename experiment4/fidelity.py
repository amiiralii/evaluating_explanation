#!/usr/bin/env python3
"""
fidelity.py: does the surrogate tree behind lgbm's path behave like lgbm?
On up to 500 unseen rows, 3 splits, prints the mean correlation with lgbm's predictions of
the surrogate (grown on lgbm's predictions for the 50 bought rows) and, as a reference, of
the ezr tree (grown on the true labels of the same rows).
One csv row per dataset: dataset,surrogate,ezr tree
Usage: python3 experiment4/fidelity.py FILE...
"""
from experiment4_separate import *
def r(a, b) -> float:
  "Correlation; nan if either side is constant."
  return float(np.corrcoef(a,b)[0,1]) if np.std(a) and np.std(b) else math.nan
for f in [a for a in sys.argv[1:] if a.endswith(".csv")]:
  data = Data(csv(f)); code = codes(data); out = []
  for seed in range(3):
    the.seed = seed; random.seed(seed)
    rows   = random.sample(data.rows, len(data.rows)); half = len(rows)//2
    labels = likely(clone(data, rows[half:]))
    lg     = Lgbm(data, code, labels)
    p      = {id(x):v for x,v in zip(labels, lg.predictX(encode(data,code,labels)))}
    X      = encode(data, code, rows[:half][:500]); want = lg.predictX(X)
    out   += [[r(Ezr(data,code,labels,True,Y=lambda x: p[id(x)]).predictX(X), want),
               r(Ezr(data,code,labels,True).predictX(X), want)]]
  print(",".join([Path(f).stem] + [f"{np.nanmean(c) if not np.isnan(c).all() else math.nan:.2f}"
                                   for c in np.array(out).T]), flush=True)
