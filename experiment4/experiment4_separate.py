#!/usr/bin/env python3
"""
experiment4_separate.py: does the model or the explainer decide who wins?

Experiment 2 compares EZR explaining its own tree with LIME and SHAP explaining
LightGBM, so a win can come from the model or from the explainer. Here every
explainer explains every model, on the same splits, labels and test points:

    models      tree0  the ezr tree with the original symbolic cuts (see Cuts0)
                tree   the ezr tree as tools/ezr.py grows it, cuts scored by sd of y
                lgbm   LightGBM, as in experiment2
    explainers  path   the first test the row fails on the way to the best leaf.
                       lgbm has no path, so it gets a surrogate: a tree grown on
                       lgbm's own predictions for the same labelled rows
                lime, shap, rand (control)
    rules       step   move the chosen feature one Step (sds) the advised way
                target give it the typical value of the best labelled rows
                own    experiment2's rule: path uses its leaf's value, others step
    judges      truth  table lookup, else a forest over all rows (experiment2's)
                look   the same, but only points where every method was looked up
                       or left alone; empty when there are none
                model  the explained model grades itself

shap on a tree is exact path-dependent TreeSHAP, computed leaf by leaf; check.py
tests it against brute force.

Options:

    -B Budget=50      labels for ezr's active learner
    -c csv=0          print csv rows: dataset,judge,rule,model,explainer,20 repeats
    -L Lime=1000      lime samples per explanation
    -o offset=0       first seed, so a rerun can use fresh ones
    -P Points=20      random points per repeat
    -R Repeats=20     number of train/test splits
    -S Step=1         step size, in sds
    -f file=data/optimize/     one csv, or a folder of csvs
"""
from types import SimpleNamespace as o
from typing import Any
from statistics import mean, median
from pathlib import Path
import re, sys, math, random, warnings

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]   # own dir, then the repo root
import tools.ezr as ezr
from tools.ezr import (Data, Num, Sym, csv, clone, add, adds, mid, div, disty, likely,
                       Tree, treeLeaf, treeSelects, coerce, main, the, big)
from tools.stats import top

warnings.filterwarnings("ignore")
import numpy as np, lightgbm as lgb, shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.ensemble import RandomForestRegressor

the.__dict__.update({k: coerce(v) for k, v in re.findall(r"(\w+)=(\S+)", __doc__)})
MODELS = ["tree0", "tree", "lgbm"]
XAI    = ["path", "lime", "shap", "rand"]
RULES  = ["step", "target", "own"]
JUDGES = ["truth", "look", "model"]

# ## Encoding (as experiment2) ----------------------------------------
def codes(data) -> dict:
  "Integer codes for the values of each symbolic x column."
  return {c.at: {v:i for i,v in enumerate(sorted(c.has, key=str))}
          for c in data.cols.x if c.it is Sym}

def num(code, col, v) -> float:
  "One x value as a float (symbols become codes, '?' becomes the column's mid)."
  v = mid(col) if v == "?" else v
  return code[col.at][v] if col.it is Sym else float(v)

def encode(data, code, rows) -> Any:
  "Rows as a float matrix over the x columns."
  return np.array([[num(code,c,r[c.at]) for c in data.cols.x] for r in rows])

def syms(data) -> list[int]:
  "Positions of the symbolic x columns."
  return [j for j,c in enumerate(data.cols.x) if c.it is Sym]

# ## Ground truth (as experiment2) ------------------------------------
def Truth(data, code) -> o:
  "Score a made-up row: a table of the real ones, plus a forest for the rest."
  X    = encode(data, code, data.rows)
  ys   = np.array([disty(data,r) for r in data.rows])
  seen = {}
  for x,y in zip(X, ys): seen.setdefault(tuple(x), []).append(y)
  rf   = RandomForestRegressor(n_estimators=100, n_jobs=1, random_state=0,
                               oob_score=True).fit(X, ys)
  return o(seen=seen, rf=rf, memo={})

def real(t, data, code, row) -> tuple:
  "A made-up row's y, and whether it was looked up rather than guessed."
  q = tuple(encode(data, code, [row])[0])
  if q not in t.memo:
    hit = t.seen.get(q)
    t.memo[q] = (float(np.mean(hit)), True) if hit else \
                (float(t.rf.predict(np.array([q]))[0]), False)
  return t.memo[q]

# ## Models -----------------------------------------------------------
def Cuts0(at, xys, Y, Klass) -> tuple:
  """Symbolic cuts as tools/ezr.py scored them before the fix: y values counted as
  symbols, so nearly every cut ties when y is continuous. Needs PYTHONHASHSEED=0."""
  spread, cuts = big, []
  for val in set(x for x,_ in xys):
    left, right = Sym(), Sym()
    for x,y in xys: add(left if x == val else right, y)
    if left.n >= the.leaf and right.n >= the.leaf:
      now = (left.n*div(left) + right.n*div(right)) / (left.n + right.n)
      if now < spread: spread, cuts = now, [("==",at,val), ("!=",at,val)]
  return spread, cuts

def Ezr(data, code, labels, fix, Y=None) -> o:
  "Regression tree over the bought rows; not fix uses the original symbolic cuts."
  was = ezr._symCuts
  if not fix: ezr._symCuts = Cuts0
  try: tree = Tree(clone(data, labels), Y=Y)
  finally: ezr._symCuts = was
  pos = {c.at:j for j,c in enumerate(data.cols.x)}
  return o(tree=tree, predict=lambda row: treeLeaf(tree,row).mu,
           predictX=lambda X: treeX(tree, X, pos, code), leaves=flat(tree))

def treeX(tree, X, pos, code) -> Any:
  "Vectorized predictions for encoded rows."
  out = np.full(len(X), float(tree.mu))
  def go(node, idx):
    out[idx] = node.mu
    for kid in node.kids:
      op,at,y = kid.how
      v, y = X[idx,pos[at]], code[at][y] if at in code else y
      ok = v<=y if op=="<=" else v>y if op==">" else v==y if op=="==" else v!=y
      if ok.any(): go(kid, idx[ok])
      idx = idx[~ok]
  go(tree, np.arange(len(X)))
  return out

def Lgbm(data, code, labels) -> o:
  "LightGBM regressor on those same labels; target is disty."
  m = lgb.LGBMRegressor(n_estimators=150, learning_rate=0.05, num_leaves=8,
                        min_child_samples=the.leaf, random_state=the.seed,
                        verbose=-1, n_jobs=1)
  m.fit(encode(data, code, labels), [disty(data,r) for r in labels],
        categorical_feature=syms(data) or "auto")
  return o(m=m, predictX=m.predict,
           predict=lambda row: m.predict(encode(data,code,[row]))[0])

# ## Exact TreeSHAP for ezr trees -------------------------------------
def flat(tree, steps=()) -> list:
  """Every place a row can stop: (mu, steps), a step being (column, share of the parent's
  rows that go this way, tests to pass, tests to fail)."""
  if not tree.kids: return [(tree.mu, steps)]
  ns   = [len(k.rows) for k in tree.kids]
  stay = max(0, len(tree.rows) - ns[0]) if len(ns) == 1 else 0
  out, fail = [], []
  for k,n in zip(tree.kids, ns):
    out  += flat(k, steps + ((k.how[1], n/(sum(ns)+stay), [k.how], fail[:]),))
    fail += [k.how]
  if stay: out += [(tree.mu, steps + ((fail[0][1], stay/(sum(ns)+stay), [], fail),))]
  return out

def treeShap(leaves, rows, pos) -> Any:
  "Path-dependent Shapley values, rows by features, summed over the leaves."
  phi = np.zeros((len(rows), len(pos)))
  for mu, steps in leaves:
    z, one = {}, {}
    for at,share,yes,no in steps:
      ok = np.array([all(treeSelects(r,*h) for h in yes) and
                     not any(treeSelects(r,*h) for h in no) for r in rows], float)
      z[at], one[at] = z.get(at,1)*share, one.get(at,1)*ok
    d = len(z)
    w = [math.factorial(s)*math.factorial(d-1-s)/math.factorial(d) for s in range(d)]
    for i in z:
      poly = [np.ones(len(rows))]                # poly[s]: all coalitions of size s
      for j in z:
        if j == i: continue
        nxt = [p*z[j] for p in poly] + [np.zeros(len(rows))]
        for s,p in enumerate(poly): nxt[s+1] = nxt[s+1] + p*one[j]
        poly = nxt
      phi[:,pos[i]] += mu*(one[i]-z[i])*sum(a*p for a,p in zip(w,poly))
  return phi

# ## Explanations: (column, direction, own value) candidates, best first
def leaves(tree, path=()):
  "Yield (leaf, its path of predicates) for every leaf."
  if not tree.kids: yield tree, path
  for kid in tree.kids: yield from leaves(kid, path + (kid.how,))

def xPath(data, aux, row) -> list:
  "The first test this row fails on the way to the best leaf."
  leaf, path = aux.best
  for op, at, y in path:
    if treeSelects(row, op, at, y): continue
    col  = data.cols.all[at]
    vals = [r[at] for r in leaf.rows if r[at] != "?"]
    if not vals: return []
    new  = mid(adds(vals, (Num if col.it is Num else Sym)()))
    return [(col, 1 if col.it is Sym or new > row[at] else -1, new)]
  return []                                    # row is already in the best region

def xLime(data, aux, row) -> list:
  "Rank features by |lime weight|, then step against the weight's sign."
  x   = encode(data, aux.code, [row])[0]
  exp = aux.lime.explain_instance(x, aux.predictX, num_features=len(x),
                                  num_samples=the.Lime)
  return [(data.cols.x[j], -1 if w > 0 else 1, None)
          for j,w in sorted(exp.local_exp[1], key=lambda jw: -abs(jw[1]))
          if w and not (data.cols.x[j].it is Sym and w <= 0)]

def xShap(data, aux, row) -> list:
  "Rank features by shap value (most harmful first), then step to lower it."
  phi = aux.shap([row])[0]
  return [(data.cols.x[j], -aux.dirs[j], None)
          for j in sorted(range(len(phi)), key=lambda j: -phi[j])
          if not (data.cols.x[j].it is Sym and phi[j] <= 0)]

def xRand(data, _, row) -> list:
  "Control: any feature, any direction."
  return [(c, random.choice([-1,1]), None)
          for c in random.sample(data.cols.x, len(data.cols.x))]

def Aux(data, code, name, model, labels, rows) -> o:
  "Per-split explainer state, plus the sign that lowers each shap value."
  X, pos = encode(data, code, rows), {c.at:j for j,c in enumerate(data.cols.x)}
  if name == "lgbm":
    ex   = shap.TreeExplainer(model.m)
    phis = lambda rs: ex.shap_values(encode(data, code, rs))
    p    = {id(r):v for r,v in zip(labels, model.predictX(encode(data,code,labels)))}
    tree = Ezr(data, code, labels, True, Y=lambda r: p[id(r)]).tree
  else:
    phis, tree = (lambda rs: treeShap(model.leaves, rs, pos)), model.tree
  phi  = phis(rows)
  sign = lambda j: np.sign(np.corrcoef(X[:,j], phi[:,j])[0,1]) \
                   if X[:,j].std() and phi[:,j].std() else 0
  return o(code=code, predictX=model.predictX, shap=phis,
           dirs=[sign(j) for j in range(X.shape[1])],
           best=min(leaves(tree), key=lambda lp: lp[0].mu),
           lime=LimeTabularExplainer(X, mode="regression", random_state=the.seed,
                  discretize_continuous=False, categorical_features=syms(data) or None,
                  feature_names=[c.txt for c in data.cols.x]))

# ## From explanation to action ---------------------------------------
def nudge(col, v, sign) -> Any:
  "Move one value one Step along sign (symbols: to the most common other value)."
  if col.it is Sym:
    return max([(n,k) for k,n in col.has.items() if k != v],
               key=lambda t:t[0], default=(0,v))[1]
  v   = mid(col) if v == "?" else v
  new = min(col.hi, max(col.lo, v + sign * the.Step * col.sd))
  if isinstance(v, int): new = math.ceil(new) if sign > 0 else math.floor(new)
  return new

def goals(data, labels) -> dict:
  "Per column, the typical value of the best sqrt(n) labelled rows."
  few = sorted(labels, key=lambda r: disty(data,r))[:max(3, int(len(labels)**.5))]
  out = {}
  for c in data.cols.x:
    vs = [r[c.at] for r in few if r[c.at] != "?"]
    out[c.at] = mid(adds(vs, (Num if c.it is Num else Sym)())) if vs else None
  return out

def act(row, cands, rule, goal) -> Any:
  "Copy row with ONE feature changed: the first candidate that really changes it."
  for col, sign, own in cands:
    new = goal[col.at] if rule == "target" else \
          own if rule == "own" and own is not None else nudge(col, row[col.at], sign)
    if new is not None and new != row[col.at]:
      out = row[:]; out[col.at] = new
      return out

# ## Experiment -------------------------------------------------------
def run(file) -> dict:
  "One dataset: {(judge,rule,model,explainer): mean improvement in each repeat}."
  data = Data(csv(file))
  code = codes(data)
  t    = Truth(data, code)
  b4   = adds(disty(data,r) for r in data.rows)
  win  = lambda v: 100 * (1 - (v - b4.lo) / (b4.mu - b4.lo + 1e-32))
  hows = dict(path=xPath, lime=xLime, shap=xShap)
  out  = {(j,u,m,x):[] for j in JUDGES for u in RULES for m in MODELS for x in XAI}
  for seed in range(the.offset, the.offset + the.Repeats):
    the.seed = seed; random.seed(seed)
    rows   = random.sample(data.rows, len(data.rows))
    half   = len(rows)//2
    test   = clone(data, rows[:half])
    train  = clone(data, rows[half:])
    labels = likely(train)                     # ezr buys Budget labels
    model  = dict(tree0=Ezr(data, code, labels, False), lgbm=Lgbm(data, code, labels))
    model["tree"] = Ezr(data, code, labels, True) if code else model["tree0"]
    some   = random.sample(train.rows, min(train.n,512))
    ms     = MODELS if code else ["tree", "lgbm"]    # no symbols: tree0 is tree
    aux    = {m: Aux(data, code, m, model[m], labels, some) for m in ms}
    goal   = goals(data, labels)
    now    = {k:[] for k in out}
    for row in random.sample(test.rows, min(the.Points, test.n)):
      was  = win(disty(data, row))             # the point is real, so this is exact
      any1 = xRand(data, None, row)
      p0   = {m: model[m].predict(row) for m in ms}
      got  = {}
      for m in ms:
        cands = {x: f(data, aux[m], row) for x,f in hows.items()} | {"rand": any1}
        for u in RULES:
          for x in XAI:
            new = act(row, cands[x], u, goal)
            if new is None: got[u,m,x] = (0, 0, True); continue
            y, exact   = real(t, data, code, new)
            got[u,m,x] = (win(y) - was, win(model[m].predict(new)) - win(p0[m]), exact)
      for u in RULES:
        sure = all(got[u,m,x][2] for m in ms for x in XAI)
        for m in ms:
          for x in XAI:
            a, b, _ = got[u,m,x]
            now["truth",u,m,x] += [a]
            now["model",u,m,x] += [b]
            if sure: now["look",u,m,x] += [a]
    for k in out:
      src = k if k[2] in ms else (k[0], k[1], "tree", k[3])
      out[k] += [mean(now[src]) if now[src] else math.nan]
  return out

def report(file, out) -> None:
  "Csv: one row per cell. Else the truth judge, '+' marking the best explainers per model."
  name = Path(file).stem
  if the.csv:
    for k,v in out.items():
      print(",".join([name, *k] + [f"{x:.3f}" for x in v]), flush=True)
    return
  for u in RULES:
    print(f"{name[:26]:27}{u:7}", end="")
    for m in MODELS:
      cell = {x: out["truth",u,m,x] for x in XAI}
      best = top(cell, reverse=True)
      print(" |", *(f"{median(cell[x]):6.1f}{'+' if x in best else ' '}" for x in XAI), end="")
    print(flush=True)

def csvs(path) -> list[str]:
  "One csv, or every csv under a folder. A relative path also tries the repo root."
  p = Path(path)
  if not p.exists(): p = HERE.parent / path
  return [str(p)] if str(p).endswith(".csv") else sorted(
          str(q) for q in p.rglob("*.csv"))

def experiment4main():
  "top-level call"
  main(the, globals())
  if not the.csv:
    print(f"{'Data':27}{'rule':7}" + "".join(
      " | " + " ".join(f"{m[:1] + m[-1] + ':' + x:>7}" for x in XAI) for m in MODELS))
  for f in csvs(the.file): report(f, run(f))

if __name__ == "__main__": experiment4main()
