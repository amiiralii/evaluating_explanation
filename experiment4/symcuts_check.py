"Was the original symbolic split score informative? Compare trees using it with trees scoring symbolic cuts by sd of y."
import sys, random
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import tools.ezr as z
from tools.ezr import *
import numpy as np
from experiment4_separate import Cuts0
old, new = Cuts0, z._symCuts
the.Budget=50
for f in sys.argv[1:]:
  d=Data(csv(f)); ns=sum(c.it is Sym for c in d.cols.x)
  if not ns or len(d.rows)>60000: continue
  o1,o2=[],[]
  for s in range(10):
    random.seed(s); rows=random.sample(d.rows,len(d.rows)); h=len(rows)//2
    lab=likely(clone(d,rows[h:])); te=rows[:h][:500]; y=[disty(d,r) for r in te]
    for fn,o_ in((old,o1),(new,o2)):
      z._symCuts=fn; t=Tree(clone(d,lab)); p=[treeLeaf(t,r).mu for r in te]
      o_.append(np.corrcoef(p,y)[0,1] if np.std(p)>0 and np.std(y)>0 else 0)
  print(f"{f.split('/')[-1][:32]:34}{ns:3}/{len(d.cols.x):<5} repo {np.mean(o1):6.2f}  sd {np.mean(o2):6.2f}")
