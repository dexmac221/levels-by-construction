"""Run from this directory. NumPy, SciPy, scikit-learn, Python 3.10+."""
import csv
from collections import Counter
from functools import reduce
from itertools import combinations, product
from operator import or_
from intermedio import templates
from gosper_experiment import END, SIDE, SOURCES, array, step, reference_detector, variations
import numpy as np


def evolve(b, n):
    for _ in range(n):
        b=step(b)
    return b


BOUND = 6  # scarti -6..6 usati per verifica_nuova.csv (prima era una variabile non definita in main)


def make_generator(objects, bound=BOUND):
    shifts=[]
    for obj in objects:
        p=[obj]
        for _ in range(4): p.append(step(p[-1]))
        delta=np.argwhere(array(p[4])).min(axis=0)-np.argwhere(array(obj)).min(axis=0)
        stride=int(delta[0]*SIDE+delta[1])
        moves={}
        for dt in range(-bound,bound+1):
            offset=(dt//4)*stride
            moves[dt]=p[dt%4]<<offset if offset>=0 else p[dt%4]>>-offset
        shifts.append(moves)
    def board(indices,delays):
        b=reduce(or_,(obj for i,obj in enumerate(objects) if i not in indices))
        for i,dt in zip(indices,delays):
            b |= shifts[i][dt]
        return b
    return board


def replay(b, detector, rule_time):
    mask,phases=detector
    previous=-2
    streak=0
    snapshots={}
    for t in range(END+1):
        if t in (54,rule_time):
            snapshots[t]=b
        phase=phases.get(b&mask,-1)
        if phase==-1: streak=0
        elif phase==(previous+1)%30: streak+=1
        else: streak=1
        previous=phase
        if t<END: b=step(b)
    return snapshots, END-streak+1 if streak>=91 else -1


def main():
    variants=list(variations(SOURCES['ten'],True))
    ref,objects=variants[0]
    generate=make_generator(objects)
    detector=reference_detector(ref)
    known={b for b,_ in variants}
    discovered=[]
    labels=[]
    tags=[]
    for r in csv.DictReader(open('nuove_coppie.csv')):
        ids=tuple(int(r[key]) for key in ('a','b'))
        dt=tuple(int(r[key]) for key in ('shift_a','shift_b'))
        b=generate(ids,dt)
        known.add(b)
        if r['combined']=='True':
            discovered.append(b)
            labels.append(r['gun']=='True')
            tags.append((ids,dt))
    assert len(labels)==8 and sum(labels)==6
    positive=np.array(labels)
    phase54=evolve(ref,54)
    old_parts=[p for p in templates(phase54) if tuple(p[2]) in [(103,79),(74,78)]]
    assert len(old_parts)==2
    def old(b):
        return 49<=b.bit_count()<=54 and all(b&halo==shape for shape,halo,*_ in old_parts)
    sample=[evolve(b,54) for b in discovered]
    assert all(map(old,sample))
    # Search a fixed class, first in time, count interval then exact isolated
    # connected component from the canonical trajectory, in raster order.
    learned=None
    reference=phase54
    for t in range(54,74):
        counts=np.array([b.bit_count() for b in sample])
        lo,hi=counts[positive].min(),counts[positive].max()
        choices=[('population',int(lo),int(hi))]
        choices.extend(('component',shape,halo) for shape,halo,*_ in templates(reference))
        for rule in choices:
            if [accept(b,rule) for b in sample]==labels:
                if t==54:
                    print('Also separable at 54:', explain(rule))
                    break
                learned=rule
                break
        if learned is not None: break
        reference=step(reference)
        sample=list(map(step,sample))
    if learned is None: raise RuntimeError('No separating observable in the chosen class')
    print('Frozen t, rule',t,explain(learned),flush=True)
    for tag,lab,b in zip(tags,labels,sample):
        print('Discovery',tag,lab,'population',b.bit_count(),'feature',accept(b,learned))
    from vista import Tabella
    live=Tabella('verifica_nuova: regola 54 (old) e 54+t (refined) contro la gun',
                 ['design','N','gun','old TP','old FP','refined TP','refined FP'])
    with open('verifica_nuova.csv','w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['design','ids','shifts','onset','old','refined','feature_only'])
        for design,n,delays in [('pairs',2,range(-BOUND,BOUND+1)),('triples',3,(-2,-1,1,2))]:
            stats=Counter()
            onsets=Counter()
            for ids in combinations(range(len(objects)),n):
                live.stato(f'{design} {ids}')
                for ds in product(delays,repeat=n):
                    if 0 in ds: continue
                    b=generate(ids,ds)
                    if b.bit_count()!=50 or b in known: continue
                    known.add(b)
                    snap,onset=replay(b,detector,t)
                    base=old(snap[54]); feature=accept(snap[t],learned)
                    refined=base and feature
                    y=onset>=0
                    stats[(base,refined,y)]+=1
                    if y: onsets[onset]+=1
                    writer.writerow([design,ids,ds,onset,int(base),int(refined),int(feature)])
                    live.riga(design,design=design,N=sum(stats.values()),
                              gun=sum(v for k,v in stats.items() if k[2]),
                              **{'old TP':sum(v for k,v in stats.items() if k[0] and k[2]),
                                 'old FP':sum(v for k,v in stats.items() if k[0] and not k[2]),
                                 'refined TP':sum(v for k,v in stats.items() if k[1] and k[2]),
                                 'refined FP':sum(v for k,v in stats.items() if k[1] and not k[2])})
            if live.attiva: live.chiudi()
            print(design,'N',sum(stats.values()),'onsets',onsets,
                  'old,new,outcome:',dict(stats),flush=True)


def accept(b,rule):
    kind,a,c=rule
    if kind=='population': return a<=b.bit_count()<=c
    return b&c==a


def explain(rule):
    kind,a,c=rule
    if kind=='population': return rule
    coords=np.argwhere(array(a))
    return (kind,len(coords),coords.min(axis=0).tolist(),(coords-coords.min(axis=0)).tolist())


if __name__=='__main__':
    main()
