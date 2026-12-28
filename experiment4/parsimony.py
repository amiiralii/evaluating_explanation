#!/usr/bin/env python3
"""
parsimony.py: README criterion C6. How many features does an explanation name?
path: distinct features on the row's path in the repaired ezr tree. shap: features with
nonzero values on LightGBM, and how many carry 90% of the total |value|. LIME weights
every feature unless the user cuts the list, so its size is a setting, not a result.
Prints one csv row per dataset: dataset,x columns,path,shap nonzero,shap 90%  (medians)
Usage: python3 experiment4/parsimony.py FILE...     5 splits, 20 rows each
"""
from experiment4_separate import *
for f in [a for a in sys.argv[1:] if a.endswith(".csv")]:
  data = Data(csv(f)); code = codes(data); n = dict(path=[], some=[], most=[])
  for seed in range(5):
    the.seed = seed; random.seed(seed)
    rows   = random.sample(data.rows, len(data.rows)); half = len(rows)//2
    labels = likely(clone(data, rows[half:]))
    tree, lg = Ezr(data, code, labels, True).tree, Lgbm(data, code, labels)
    test   = random.sample(rows[:half], min(20, half))
    phi    = np.abs(shap.TreeExplainer(lg.m).shap_values(encode(data, code, test)))
    for r,p in zip(test, phi):
      used, node = set(), tree
      while (kid := next((k for k in node.kids if treeSelects(r,*k.how)), None)):
        used.add(kid.how[1]); node = kid
      c = np.cumsum(np.sort(p)[::-1])
      n["path"] += [len(used)]; n["some"] += [int((p > 0).sum())]
      n["most"] += [int(np.searchsorted(c, .9*c[-1] - 1e-12) + 1) if c[-1] else 0]
  print(",".join([Path(f).stem, str(len(data.cols.x))] + [f"{median(v):g}" for v in n.values()]), flush=True)
