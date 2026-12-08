"""Audit out-of-rule success and test alternative pairings in isolation."""
from itertools import combinations
from functools import reduce
from operator import or_
from segnale import evolve,make_generator
from gosper_experiment import step,variations,SOURCES
ref,obj=next(variations(SOURCES['ten'],True))
generate=make_generator(obj,25)
g=generate((1,8),(-20,-20))
parts=obj.copy()
for i in (1,8):
    background=reduce(or_,[p for j,p in enumerate(obj) if j!=i])
    # Obtain the actual individual glider via its free trajectory at time -20.
    import numpy as np
    from gosper_experiment import SIDE,array
    drift=np.argwhere(array(evolve(obj[i],4))).min(0)-np.argwhere(array(obj[i])).min(0)
    offset=-5*int(SIDE*drift[0]+drift[1])
    parts[i]=obj[i]<<offset if offset>=0 else obj[i]>>-offset
assert reduce(or_,parts)==g
blocks=[evolve(obj[0]|obj[1],4),evolve(obj[8]|obj[9],4)]
r=ref
for t in range(241):
    if g==r: print('first exact equality with reference',t);break
    g,r=step(g),step(r)
for i,j in combinations([0,1,8,9],2):
    b=parts[i]|parts[j]
    for t in range(31):
        if b in blocks:
            print('pair',i,j,'block',blocks.index(b),'time',t);break
        b=step(b)
