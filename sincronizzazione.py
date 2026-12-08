"""Run from archive directory. Reconstruct previous boards to exclude duplicates."""
from ast import literal_eval
import csv
from itertools import combinations
from functools import reduce
from operator import or_
from segnale import make_generator, evolve
from intermedio import templates
from gosper_experiment import END,SOURCES,step,reference_detector,variations,array
import numpy as np


def main():
    variants=list(variations(SOURCES['ten'],True))
    ref,objects=variants[0]
    generate=make_generator(objects,25)
    old={b for b,_ in variants}
    with open('nuove_coppie.csv') as f:
        for r in csv.DictReader(f):
            old.add(generate(tuple(int(r[k]) for k in ('a','b')),tuple(int(r[k]) for k in ('shift_a','shift_b'))))
    with open('verifica_nuova.csv') as f:
        for r in csv.DictReader(f):
            old.add(generate(literal_eval(r['ids']),literal_eval(r['shifts'])))
    seen=set()
    mask,phases=reference_detector(ref)
    frames=[ref]
    for _ in range(END): frames.append(step(frames[-1]))
    def select(t,corners):
        parts=[(s,h) for s,h,corner,_ in templates(frames[t]) if tuple(corner) in corners]
        assert len(parts)==len(corners)
        return parts
    early=select(54,[(103,79),(74,78)])
    late=select(57,[(103,80)])
    from vista import Tabella
    live=Tabella('interventi: previsione congelata al tempo zero contro la simulazione',
                 ['gruppo','N','gun','TP','FP','FN','esclusi'])
    def gruppo(a,b,m,d):
        if m>0: return 'm positivo'
        key=(a,b) in ((0,1),(8,9))
        return ('coppie chiave' if key else 'altre coppie')+(', scarti uguali' if d==0 else ', scarti diversi')
    with open('interventi.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['a','b','mean','delta','status','prediction','gun','onset','rule54','rule57','coalescence'])
        for a,b in combinations(range(10),2):
            live.stato(f'coppia ({a},{b})')
            for m in [*range(-24,-6),*range(7,17)]:
                for d in (0,-1,1):
                    grid=generate((a,b),(m+d,m-d))
                    status='valid'
                    if grid.bit_count()!=50: status='overlap'
                    elif grid in old: status='previous'
                    elif grid in seen: status='duplicate'
                    if status!='valid':
                        live.somma(gruppo(a,b,m,d),'esclusi')
                        w.writerow([a,b,m,d,status]+['']*6)
                        continue
                    seen.add(grid)
                    pred=(a,b) in ((0,1),(8,9)) and m<0 and d==0
                    streak=0; prev=-2; join=-1
                    for t in range(END+1):
                        if t==54: first=49<=grid.bit_count()<=54 and all(grid&h==s for s,h in early)
                        if t==57: second=all(grid&h==s for s,h in late)
                        if join<0 and grid==frames[t]: join=t
                        phase=phases.get(grid&mask,-1)
                        if phase<0: streak=0
                        elif phase==(prev+1)%30: streak+=1
                        else: streak=1
                        prev=phase
                        if t<END: grid=step(grid)
                    gun=streak>=91
                    g=gruppo(a,b,m,d)
                    live.riga(g,gruppo=g)
                    for campo,v in (('N',1),('gun',gun),('TP',pred and gun),('FP',pred and not gun),('FN',gun and not pred)):
                        live.somma(g,campo,int(v))
                    w.writerow([a,b,m,d,status,int(pred),int(gun),END-streak+1 if gun else -1,int(first),int(second),join])
    live.stato('fine')
    live.chiudi()

    for a,b in ((0,1),(8,9)):
        grid=objects[a]|objects[b]
        for t in range(120):
            nxt=step(grid)
            if nxt==grid: break
            grid=nxt
        print('Isolated pair',a,b,'fixed by',t,'population',grid.bit_count(),
              'cells',np.argwhere(array(grid)).tolist())
if __name__=='__main__': main()
