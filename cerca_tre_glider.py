"""Ricerca deterministica di sintesi a 3 glider di oscillatori di periodo 3 e 15.
Uso: python cerca_tre_glider.py [corsia_max scarto_max file]   -> sintesi_tre_glider.csv

Per ogni classe distinta di collisione fra due glider A, B (a meno di simmetrie e traslazioni
spazio-temporali), un terzo glider C arriva da 4 direzioni, 15 corsie e 50 istanti diversi.
Si tiene la configurazione se, a t=300 e tolti i glider in fuga, lo stato e' periodico di periodo
esattamente 3 o 15. Serve a costruire la scala dei periodi; non e' un test.
"""
import csv
import sys
from functools import reduce
from itertools import product
from multiprocessing import Pool
from operator import or_
import numpy as np
from gosper_experiment import array, step
from livelli import sposta, evolve
from oscillatore import glider, DIREZIONI, libero_fino
from gerarchia import senza_glider, canonica
from vista import Tabella

T = 300
# argomenti opzionali: corsia massima, scarto massimo di C, file di uscita
CORSIA = int(sys.argv[1]) if len(sys.argv) > 1 else 7
SCARTO = int(sys.argv[2]) if len(sys.argv) > 2 else 45
USCITA = sys.argv[3] if len(sys.argv) > 3 else 'sintesi_tre_glider.csv'


def primo_contatto(a, b, tmax=60):
    for t in range(tmax):
        if step(a | b) != step(a) | step(b):
            return t + 1
        a, b = step(a), step(b)
    return None


def classi_due_glider():
    A = glider((1, 1), (88, 88))
    visti, out = set(), []
    for dB in DIREZIONI[1:]:
        for dy, dx in product(range(-10, 11), repeat=2):
            for s in range(4):
                B = sposta(glider(dB, (88 + dy, 88 + dx)), s)
                if A & B or not libero_fino([A, B], 1):
                    continue
                tc = primo_contatto(A, B)
                if tc is None:
                    continue
                k = canonica(np.argwhere(array(evolve(A | B, tc - 1))))
                if k in visti:
                    continue
                visti.add(k)
                out.append((A, B, tc))
    return out


def periodo_residuo(b):
    """Periodo esatto (3 o 15) del residuo senza glider a t=T, oppure None."""
    coda = []
    for t in range(T + 1):
        if t >= T - 15:
            coda.append(b)
        b = step(b)
    r = lambda k: senza_glider(coda[-1 - k])
    rT = r(0)
    if rT == 0 or rT == r(1):
        return None, rT
    if rT == r(3):
        return 3, rT
    if rT == r(15) and rT != r(5):
        return 15, rT
    return None, rT


def lavora(args):
    k, (A, B, tc) = args
    c = np.argwhere(array(evolve(A | B, tc)))
    cy, cx = c.mean(0).round().astype(int)
    trovati = []
    for dC in DIREZIONI:
        perp = (dC[0], -dC[1])
        for lane in range(-CORSIA, CORSIA + 1):
            C0 = glider(dC, (cy - dC[0] * 14 + lane * perp[0], cx - dC[1] * 14 + lane * perp[1]))
            for d in range(-4, SCARTO + 1):
                C = sposta(C0, d)
                if C & (A | B) or not libero_fino([A | B, C], 1):
                    continue
                p, r = periodo_residuo(A | B | C)
                if p:
                    pulito = evolve(A | B | C, T) == r  # nessun glider in fuga
                    trovati.append([k, p, r.bit_count(), int(pulito), dC, lane, d,
                                    np.argwhere(array(A)).tolist(), np.argwhere(array(B)).tolist(),
                                    np.argwhere(array(C)).tolist(),
                                    hash(canonica(np.argwhere(array(r))))])
    return k, trovati


def main():
    classi = classi_due_glider()
    live = Tabella(f'Sintesi a 3 glider di oscillatori p3 e p15 ({len(classi)} classi di collisione A+B)',
                   ['periodo', 'configurazioni', 'pulite', 'forme distinte'])
    righe, forme = [], {3: set(), 15: set()}
    with Pool(16) as pool:
        for fatte, (k, trovati) in enumerate(pool.imap_unordered(lavora, enumerate(classi)), 1):
            live.stato(f'classi completate {fatte}/{len(classi)}')
            for r in trovati:
                righe.append(r)
                forme[r[1]].add(r[10])
                live.riga(r[1], periodo=r[1])
                live.somma(r[1], 'configurazioni')
                live.somma(r[1], 'pulite', r[3])
                live.righe[r[1]]['forme distinte'] = len(forme[r[1]])
    live.stato('fine')
    live.chiudi()
    righe.sort(key=lambda r: (r[1], -r[3], r[0], str(r[4]), r[5], r[6]))
    with open(USCITA, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['classe_AB', 'periodo', 'celle', 'senza_glider_in_fuga', 'direzione_C', 'corsia', 'scarto_C',
                    'A', 'B', 'C', 'forma'])
        w.writerows(righe)


if __name__ == '__main__':
    main()
