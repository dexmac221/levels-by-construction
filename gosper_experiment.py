"""Gosper synthesis forecast. Python 3.10+, numpy, scipy, scikit-learn.
Run: python gosper_experiment.py
RLE sources: https://copy.sh/life/examples/gosperglidergun_synth.rle
https://conwaylife.com/book/glider_synthesis (Fig. 5.4)
Test uses separate synthesis families. See stdout for evaluation.
"""
import re
from time import perf_counter
import numpy as np
from scipy import ndimage
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score, confusion_matrix

SOURCES = {
    'eight': '16bo30b$16bobo16bo11b$16b2o17bobo9b$obo10bo21b2o10b$b2o11b2o31b$bo11b2o32b3$10b2o20b2o13b$11b2o19bobo9b3o$10bo21bo11bo2b$27bo17bob$27b2o18b$26bobo!',
    'ten': '11bo$11bobo$8bo2b2o$9bo$7b3o6$13bobo$13b2o$8b2o4bo$7b2o$4b2o3bo$3bobo$5bo3$20bobo$20b2o$21bo10$15b2o$14b2o$b2o13bo$obo$2bo4$9b3o$11bo$10bo2b2o$13bobo$13bo!',
}
SIDE, END = 192, 240
MASK = (1 << (SIDE * SIDE)) - 1
LOW = sum(1 << (i * SIDE) for i in range(SIDE))
INTERIOR = MASK ^ (LOW | (LOW << (SIDE - 1)))
TIMES = (0, 4, 8, 16, 32)


def parse(rle):
    x = y = 0
    cells = set()
    for digits, tag in re.findall(r'(\d*)([bo$!])', rle):
        n = int(digits or 1)
        if tag == 'o':
            cells.update((y, x+i) for i in range(n))
        if tag in 'bo':
            x += n
        if tag == '$':
            y += n
            x = 0
    return cells


def pack(cells):
    return sum(1 << (int(y)*SIDE+int(x)) for y, x in cells)


def step(b):
    # Bit-sliced sum of the eight neighboring bitmaps, then Conway B3/S23.
    a = c = d = 0
    for v in (b<<1, b>>1, b<<SIDE, b>>SIDE, b<<(SIDE+1), b>>(SIDE+1),
              b<<(SIDE-1), b>>(SIDE-1)):
        carry = a & v
        a ^= v
        d ^= c & carry
        c ^= carry
    return c & ~d & (a | b) & INTERIOR


def array(b):
    return np.unpackbits(np.frombuffer(b.to_bytes(SIDE*SIDE//8,'little'),np.uint8),
                         bitorder='little').reshape(SIDE,SIDE)


def orient(a):
    for k in range(4):
        yield np.rot90(a,k)
        yield np.rot90(a[:,::-1],k)


def reference_detector(first):
    """Learn the target signature from the unmodified published synthesis only.
    Find persistent sites late in the synthesis to delimit its stationary core.
    Verify full 30-phase recurrence and population growth of five cells per cycle.
    """
    board = first
    frames = []
    for t in range(END+1):
        if t >= END-90:
            frames.append(board)
        board = step(board)
    stable = np.logical_and.reduce([array(frame) for frame in frames])
    y,x = np.where(stable)
    pad = 5
    mask = pack((j,i) for j in range(y.min()-pad,y.max()+pad+1)
                for i in range(x.min()-pad,x.max()+pad+1))
    phases = [frame & mask for frame in frames[:30]]
    assert len(set(phases)) == 30
    assert all((frame & mask)==phases[t%30] for t,frame in enumerate(frames))
    for j in (0,30,60):
        assert frames[j+30].bit_count()-frames[j].bit_count()==5
    # The full reference history, including the near-field outlet, defines positives.
    return mask, {p:i for i,p in enumerate(phases)}


def groups(rle):
    # Recover the 5-cell spaceships even if bounding boxes touch.
    cells = parse(rle)
    g = pack({(70+y,70+x) for y,x in parse('bo$2bo$3o!')})
    shapes = set()
    for _ in range(4):
        for a in orient(array(g)):
            coords = np.argwhere(a)
            shapes.add(tuple(map(tuple, sorted(map(tuple,coords-coords.min(axis=0))))))
        g = step(g)
    candidates = []
    for shape in shapes:
        sy,sx = shape[0]
        for y,x in cells:
            obj = frozenset((y+j-sy,x+i-sx) for j,i in shape)
            if obj <= cells:
                candidates.append(obj)
    def cover(rest):
        if not rest:
            return []
        for obj in candidates:
            if min(rest) in obj and obj <= rest:
                tail = cover(rest-obj)
                if tail is not None:
                    return [obj]+tail
        return None
    return cover(cells)


def variations(rle, with_objects=False):
    parts = groups(rle)
    base = set.union(*(set(g) for g in parts))
    def center(cells):
        return pack({(int(y)+70,int(x)+70) for y,x in cells})
    original = [center(obj) for obj in parts]
    yield (center(base), original) if with_objects else center(base)
    seen = {center(base)}
    # Timing shifts of one incoming glider AND transverse trajectory shifts.
    for obj in parts:
        b = center(obj)
        phases = []
        for _ in range(5):
            phases.append(np.argwhere(array(b))-70)
            b = step(b)
        drift = phases[4].min(axis=0)-phases[0].min(axis=0)
        for t in range(-12,13):
            for lateral in (-1,0,1):
                points = phases[t%4]+(t//4)*drift+lateral*np.array([0,1])
                moved = set(map(tuple,points))
                if moved & (base-obj):
                    continue
                board = center((base-obj)|moved)
                if board not in seen:
                    seen.add(board)
                    objects = [center(moved) if g == obj else center(g) for g in parts]
                    yield (board, objects) if with_objects else board

    # Delay groups of incoming gliders by multiples of four ticks.
    # The subset schedule is selected without consulting any future outcomes.
    rng = np.random.default_rng(42)
    masks = np.arange(1,2**len(parts)-1)
    rng.shuffle(masks)
    for delay in (-8,-4,4,8):
        choices = []
        for obj in parts:
            b = center(obj)
            for _ in range(4):
                b = step(b)
            drift = (np.argwhere(array(b)).min(axis=0)-70
                     -np.array(list(obj)).min(axis=0))
            choices.append({(int(y+delay//4*drift[0]),int(x+delay//4*drift[1]))
                            for y,x in obj})
        for mask in masks[:300]:
            moved = set()
            for index,obj in enumerate(parts):
                moved.update(choices[index] if mask & (1<<index) else obj)
            if len(moved) == len(base):
                board = center(moved)
                if board not in seen:
                    seen.add(board)
                    objects = [center(g) for g in (choices[i] if mask & (1<<i) else obj
                                                  for i,obj in enumerate(parts))]
                    yield (board, objects) if with_objects else board


def fragment_ids():
    ids = []
    for value in range(512):
        a = ((value >> np.arange(9)) & 1).reshape(3,3)
        ids.append(min(int(v.ravel() @ (1<<np.arange(9))) for v in orient(a)))
    return np.unique(ids, return_inverse=True)[1]


def features(b, ids):
    a = array(b)
    y,x = np.where(a)
    if not len(y):
        return np.zeros(2+ids.max()+1)
    crop = np.pad(a[y.min():y.max()+1,x.min():x.max()+1],2)
    patches = np.lib.stride_tricks.sliding_window_view(crop,(3,3))
    codes = (patches*(1<<np.arange(9).reshape(3,3))).sum(axis=(-2,-1))
    hist = np.bincount(ids[codes[codes!=0]],minlength=ids.max()+1)
    return np.r_[len(x),ndimage.label(crop,structure=np.ones((3,3)))[1],hist]


def dataset(name, ids):
    boards = iter(variations(SOURCES[name]))
    first = next(boards)
    mask, phases = reference_detector(first)
    data, labels, onsets = [], [], []
    from itertools import chain
    for board in chain([first],boards):
        observed = []
        streak = 0
        prev = -2
        for t in range(END+1):
            if t in TIMES:
                observed.append(features(board,ids))
            phase = phases.get(board & mask,-1)
            if phase < 0:
                streak = 0
            elif phase == (prev+1)%30:
                streak += 1
            else:
                streak = 1
            prev = phase
            if t < END:
                board = step(board)
        labels.append(streak >= 91)
        onsets.append(END-streak+1 if labels[-1] else -1)
        data.append(observed)
    return np.array(data), np.array(labels), np.array(onsets)


def select_experiments(x, y, z, w):
    """Replay a fixed budget of simulator calls. Holdout labels only score the result."""
    for strategy in ('disagreement','random'):
        rng = np.random.default_rng(42)
        chosen = [0, int(np.flatnonzero(~y)[0])]
        while len(chosen)<64:
            forest = ExtraTreesClassifier(n_estimators=64, random_state=42,
                                          class_weight='balanced',n_jobs=1)
            forest.fit(x[chosen],y[chosen])
            available = np.setdiff1d(np.arange(len(y)),chosen)
            if strategy=='random':
                index = rng.choice(available)
            else:
                rng.shuffle(available)
                votes = forest.predict_proba(x[available])[:,1]
                index = available[np.argmin(np.abs(votes-.5))]
            chosen.append(index)
        forest.fit(x[chosen],y[chosen])
        scores = forest.predict_proba(z)[:,1]
        print('budget 64',strategy,'positive labels queried',int(y[chosen].sum()),
              'test AUC',round(roc_auc_score(w,scores),3),
              'TN FP FN TP',confusion_matrix(w,scores>=.5).ravel())


def main():
    ids = fragment_ids()
    training_sets = {}
    start = perf_counter()
    for name in SOURCES:
        x,y,onsets = dataset(name,ids)
        training_sets[name] = x,y
        print(name,len(y),'positives',y.sum(),'first core match range',
              (onsets[y].min(),onsets[y].max()),flush=True)
    for train,test in [('eight','ten'),('ten','eight')]:
        x,y = training_sets[train]
        z,w = training_sets[test]
        for i,k in enumerate(TIMES):
            for mode in ('counts','fragments','learned'):
                a,b = x[:,:i+1],z[:,:i+1]
                if mode=='counts':
                    a,b = a[:,:,:2],b[:,:,:2]
                if mode=='fragments':
                    # Similarity to the clean training trajectory: normalized L1 distance.
                    a,b = a[:,:,2:],b[:,:,2:]
                    b = b / np.maximum(b.sum(axis=2,keepdims=True),1)
                    ref = a[0] / np.maximum(a[0].sum(axis=1,keepdims=True),1)
                    scores = -np.abs(b-ref).sum(axis=(1,2))
                else:
                    model = ExtraTreesClassifier(n_estimators=80,min_samples_leaf=3,
                                                 class_weight='balanced',random_state=42,n_jobs=1)
                    model.fit(a.reshape(len(y),-1),y)
                    scores = model.predict_proba(b.reshape(len(w),-1))[:,1]
                print(train,test,k,mode,'AUC',round(roc_auc_score(w,scores),3),
                      'TN FP FN TP @0.5',confusion_matrix(w,scores>=.5).ravel()
                      if mode!='fragments' else '-')
        idx = TIMES.index(16)+1
        select_experiments(x[:,:idx].reshape(len(y),-1),y,z[:,:idx].reshape(len(w),-1),w)
    print('Elapsed seconds:',round(perf_counter()-start,1))


if __name__ == '__main__':
    main()
