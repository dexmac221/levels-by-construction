"""Cross-check all successes and 12 sampled failures using a separate array update."""
import csv
import numpy as np
from segnale import make_generator
from gosper_experiment import SOURCES,END,step,array,variations,reference_detector
ref,obj=next(variations(SOURCES['ten'],True))
gen=make_generator(obj,25)
mask,_=reference_detector(ref)
ys,xs=np.where(array(mask)); roi=np.s_[ys.min():ys.max()+1,xs.min():xs.max()+1]
def dense(a):
    p=np.pad(a,1)
    n=np.zeros_like(a)
    for i in range(3):
        for j in range(3):
            if (i,j)!=(1,1):
                n+=p[i:i+a.shape[0],j:j+a.shape[1]]
    out=((n==3)|((a!=0)&(n==2))).astype(np.uint8)
    out[:,[0,-1]]=0
    return out
a=array(ref); states={}
for t in range(181):
    if 150<=t<180: states[a[roi].tobytes()]=t-150
    a=dense(a)
rows=[r for r in csv.DictReader(open('interventi.csv')) if r['status']=='valid']
positive=[r for r in rows if r['gun']=='1']
negative=[r for r in rows if r['gun']=='0']
for r in positive+list(np.random.default_rng(42).choice(negative,12,replace=False)):
    m,d=int(r['mean']),int(r['delta'])
    a=array(gen((int(r['a']),int(r['b'])),(m+d,m-d)))
    prev=-2; streak=0
    for t in range(END+1):
        p=states.get(a[roi].tobytes(),-1)
        streak=(streak+1 if p==(prev+1)%30 else 1) if p>=0 else 0
        prev=p
        if t<END:a=dense(a)
    assert (END-streak+1 if streak>=91 else -1)==int(r['onset'])
print('Array oracle agrees on onset/class for all 36 positives and 12 sampled negatives.')
