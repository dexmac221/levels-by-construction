"""Exploratory interventions, performed after the frozen prediction."""
import csv
from functools import reduce
from itertools import product
from operator import or_
from segnale import evolve,replay
from gosper_experiment import SOURCES,step,variations,reference_detector

ref,objects=next(variations(SOURCES['ten'],True))
detector=reference_detector(ref)
pairs=[objects[0]|objects[1],objects[8]|objects[9]]
blocks=[evolve(p,4) for p in pairs]
assert all(b.bit_count()==4 and b==step(b) for b in blocks)
background=reduce(or_,objects[2:8])
with open('sostituzioni.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['pair01','pair89','onset','same_full_state_at_4'])
    for left,right in product(range(3),repeat=2):
        grid=background|[pairs[0],blocks[0],0][left]|[pairs[1],blocks[1],0][right]
        _,onset=replay(grid,detector,57)
        w.writerow([('gliders','block','absent')[left],('gliders','block','absent')[right],
                    onset,int(evolve(grid,4)==evolve(ref,4))])
