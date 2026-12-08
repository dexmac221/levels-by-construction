"""Run from this directory. Dependencies: numpy, scipy, scikit-learn.
Discovery on one ten-glider recipe with holdout of joint glider perturbations.
"""
import csv
from itertools import combinations, product
from functools import reduce
from operator import or_
from pathlib import Path
import numpy as np
from scipy import ndimage
from gosper_experiment import SOURCES, END, SIDE, array, pack, step, variations, reference_detector

TMAX = 73
RLE = SOURCES['ten']


def templates(board):
    """Isolate eight-connected components of >=6 live cells in the reference."""
    image = array(board)
    labels, _ = ndimage.label(image, np.ones((3,3)))
    patterns = []
    for label, region in enumerate(ndimage.find_objects(labels),1):
        coords = np.argwhere(labels[region]==label)
        if len(coords)<6:
            continue
        coords += [region[0].start,region[1].start]
        shape = pack(coords)
        halo = 0
        for dy in (-1,0,1):
            for dx in (-1,0,1):
                halo |= pack(coords+[dy,dx])
        patterns.append((shape,halo,tuple(coords.min(axis=0)),len(coords)))
    return patterns


def first_event(board, objects, tmax=TMAX):
    """Primo incontro fra glider: primo istante in cui la griglia differisce dal moto libero dei
    singoli glider, con le celle che cambiano rispetto al moto libero (ricostruzione documentata
    della colonna same_reference_event del vecchio precedenti.csv, non incluso nell'archivio)."""
    free=list(objects)
    for t in range(tmax+1):
        ballistic=reduce(or_,free)
        if board!=ballistic:
            return t, board^ballistic
        board=step(board)
        free=[step(o) for o in free]
    return None


def run():
    boards=list(variations(RLE,True))
    path=Path('precedenti.csv')
    old=[r for r in csv.DictReader(path.open()) if r['family']=='ten'] if path.exists() else None
    if old is not None:
        assert len(boards)==len(old)
    reference,original=boards[0]
    reference_event=first_event(reference,original)
    bank=[]
    free = original.copy()
    for t in range(TMAX+1):
        ballistic = reduce(or_,free)
        bank.append([entry for entry in templates(reference)
                     if ballistic & entry[1] != entry[0]])
        free = [step(obj) for obj in free]
        reference=step(reference)

    pop = np.zeros((len(boards),TMAX+1),int)
    presence=[np.zeros((len(boards),len(items)),bool) for items in bank]
    mask,phases=reference_detector(boards[0][0])
    y=[]; splits=[]; onset=[]; same_event=[]
    from vista import Tabella
    live=Tabella('intermedio: varianti della ricetta da 10',['blocco','N','gun'])
    for i,(b,objects) in enumerate(boards):
        same_event.append(first_event(b,objects)==reference_event)
        live.riga('varianti',blocco='varianti',N=i+1,gun=sum(y))
        # Split by construction, independently of outcomes. One change vs several.
        splits.append(sum(a!=c for a,c in zip(original,objects))>=2)
        streak=0
        prev=-2
        for t in range(END+1):
            if t<=TMAX:
                pop[i,t]=b.bit_count()
                presence[t][i]=[(b&halo)==shape for shape,halo,_,_ in bank[t]]
            phase=phases.get(b&mask,-1)
            if phase<0: streak=0
            elif phase==(prev+1)%30: streak+=1
            else: streak=1
            prev=phase
            if t<END: b=step(b)
        y.append(streak>=91)
        onset.append(END-streak+1 if y[-1] else -1)
        if old is not None:
            assert y[-1]==bool(int(old[i]['gun']))
    if live.attiva: live.chiudi()
    y=np.array(y); test=np.array(splits); train=~test
    if old is not None:
        rebuilt=np.array(same_event)
        stored=np.array([r['same_reference_event']=='1' for r in old])
        print('same_reference_event ricostruito coincide con precedenti.csv:',bool(np.all(rebuilt==stored)))
    hard=np.array(same_event) & ~y
    print('Discovery/test N, positives:',train.sum(),sum(y&train),test.sum(),sum(y&test))
    print('Gun onset:',np.unique(np.array(onset)[y]))
    chosen=None; rules=[]
    # Predict with count range among training positives, then require up to two
    # local shapes at the same time. Greedy choice uses training negatives only.
    for t,hits in enumerate(presence):
        pmin,pmax=pop[train&y,t].min(),pop[train&y,t].max()
        base=(pop[:,t]>=pmin)&(pop[:,t]<=pmax)
        pred=base.copy()
        shared=list(np.where(hits[train&y].all(axis=0))[0])
        selected=[]
        for _ in range(2):
            if not shared: break
            j=min(shared,key=lambda k: np.sum(train&~y&pred&hits[:,k]))
            if not np.any(train&~y&pred&~hits[:,j]): break
            selected.append(j)
            pred &= hits[:,j]
            shared.remove(j)
        def counts(v,split):
            return [int(np.sum(v&y&split)),int(np.sum(v&~y&split))]
        rules.append((t,pmin,pmax,selected,base,pred))
        if chosen is None and selected and np.sum(train&~y&pred)<=.01*np.sum(train&~y):
            chosen=t
    if chosen is None: # predetermined fallback
        chosen=min(range(1,TMAX+1),key=lambda t:sum(train&~y&rules[t][-1]))
    t,lo,hi,selected,base,pred=rules[chosen]
    print('Chosen time, bounds, features',t,lo,hi,selected)
    for j in selected:
        shape,_,corner,size=bank[t][j]
        coords=np.argwhere(array(shape))-corner
        print('Structure',j,'corner',corner,'size',size,'local coords',coords.tolist())
    for name,v in [('population',base),('shapes',np.all(presence[t][:,selected],axis=1)),('combined',pred)]:
        print(name,'train TP FP',counts(v,train),'test TP FP',counts(v,test),
              'hard FP all/test',sum(v&hard),sum(v&hard&test))
    print('hard negatives all/test',hard.sum(),sum(hard&test))
    # Descriptive earliest structure common to all positives; no model selection on it.
    for s,hits in enumerate(presence):
        shared=np.flatnonzero(hits[y].all(axis=0))
        if len(shared):
            j=shared[0]
            print('Earliest shared across all: time,size,corner,negative hits,hard hits',
                  s,bank[s][j][3],bank[s][j][2],sum(hits[:,j]&~y),sum(hits[:,j]&hard))
            break
    with open('verifica.csv','w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['index','holdout','gun','same_first_event_control','count_rule','combined_rule'])
        for i in range(len(y)):
            writer.writerow([i,*map(int,(test[i],y[i],hard[i],base[i],pred[i]))])
    # New independent perturbation design, after freezing the learned test.
    # Shift two different gliders in time, choosing their shifts independently.
    shifted=[]
    for obj in original:
        phases_obj=[obj]
        for _ in range(4): phases_obj.append(step(phases_obj[-1]))
        delta=np.argwhere(array(phases_obj[4])).min(axis=0)-np.argwhere(array(obj)).min(axis=0)
        stride=int(delta[0]*SIDE+delta[1])
        choices={}
        for dt in (-3,-2,-1,1,2,3):
            offset=(dt//4)*stride
            b=phases_obj[dt%4]
            choices[dt]=b<<offset if offset>=0 else b>>-offset
        shifted.append(choices)
    seen={b for b,_ in boards}
    rows=[]
    for a,c in combinations(range(len(original)),2):
        background=reduce(or_,[obj for j,obj in enumerate(original) if j not in (a,c)])
        for da,dc in product(shifted[a],shifted[c]):
            b=background|shifted[a][da]|shifted[c][dc]
            if b in seen or b.bit_count()!=50: continue
            seen.add(b)
            streak=0; prev=-2
            for generation in range(END+1):
                if generation==chosen:
                    count=lo<=b.bit_count()<=hi
                    shapes=all((b&bank[t][j][1])==bank[t][j][0] for j in selected)
                phase=phases.get(b&mask,-1)
                if phase<0: streak=0
                elif phase==(prev+1)%30: streak+=1
                else: streak=1
                prev=phase
                if generation<END: b=step(b)
            rows.append((a,c,da,dc,streak>=91,count,shapes,count and shapes))
    with open('nuove_coppie.csv','w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['a','b','shift_a','shift_b','gun','count','shapes','combined'])
        writer.writerows(rows)
    outcomes=np.array(rows)[:,4:].astype(bool)
    print('Fresh two-glider perturbations N and positives',len(rows),sum(outcomes[:,0]))
    for j in range(1,4):
        print('Fresh TP FP',j,sum(outcomes[:,j]&outcomes[:,0]),sum(outcomes[:,j]&~outcomes[:,0]))
    print('Earlier baseline-only training choice, first time <=1% FP:')
    options=[row for row in rules if sum(row[-2]&train&~y)<=.01*sum(train&~y)]
    if options:
        row=options[0]
        print(row[0],counts(row[-2],test))
    else: print('none')


if __name__=='__main__':
    run()
