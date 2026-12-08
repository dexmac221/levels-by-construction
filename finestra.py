"""Test dell'ipotesi del "livello a finestra" sulla sintesi da 10 glider. Uso: python finestra.py

Origine: in catena.py la prima queen bee (glider 2,3,4) ritardata di 30 generazioni rispetto alla
seconda (5,6,7) da' ancora la gun, contro la previsione. Ipotesi: ogni queen bee col suo blocco e' un
oggetto di periodo 30 che resta autonomo per un tempo limitato (livello a vita finita).

Verifiche:
  1. Ricorrenza a 30: per queen bee + blocco in isolamento, sull'intera griglia e in mezza finestra
     attorno a ciascun blocco, si cerca t con residuo(t) = residuo(t+30), escludendo le finestre
     banali in cui c'e' solo un oggetto fermo.
  2. Profilo: tutti gli sfasamenti fra le due queen bee da -60 a +60, e fra le due unita' da 4 glider
     della ricetta da 8.
  3. Meccanismo: per lo sfasamento +30 si confronta la traiettoria con il riferimento traslato di 30
     (la differenza e' un solo glider) e con il riferimento NON traslato (nessuna differenza da t=58).
     Il glider della prima lettura e' il primo glider del flusso, che manca al riferimento traslato
     perche' e' 30 generazioni indietro: la run ritardata coincide con il riferimento originale.
"""
from functools import reduce
from operator import or_
import numpy as np
from scipy import ndimage
from gosper_experiment import SOURCES, variations, step, array
from gerarchia import senza_glider, rettangolo, canonica, FORME_GLIDER
from livelli import sposta, evolve, esito_gun


def ricorrenze(ogg, S, finestra=None, tmax=200, p=30):
    b, r = reduce(or_, (ogg[i] for i in S)), []
    for _ in range(tmax + 1):
        x = senza_glider(b)
        r.append(x & finestra if finestra is not None else x)
        b = step(b)
    # non banale: il contenuto della finestra deve cambiare nel periodo
    return [t for t in range(tmax - p + 1) if r[t] and r[t] == r[t + p] and len(set(r[t:t + p])) > 1]


def profilo(nome, g1, g2):
    rif, ogg = next(variations(SOURCES[nome], True))
    esito, ok = esito_gun(rif, fine=400), []
    for off in range(-60, 61):
        d1, d2 = (-off, 0) if off > 0 else (0, off)
        sc = {**{i: d1 for i in g1}, **{i: d2 for i in g2}}
        b = reduce(or_, (sposta(o, sc.get(i, 0)) for i, o in enumerate(ogg)))
        if b.bit_count() == 5 * len(ogg) and esito(b):
            ok.append(off)
    return ok


def main():
    rif, ogg = next(variations(SOURCES['ten'], True))
    nucleo = np.argwhere(array(senza_glider(evolve(rif, 150))))
    y0, y1, x0, x1 = nucleo[:, 0].min(), nucleo[:, 0].max(), nucleo[:, 1].min(), nucleo[:, 1].max()
    finestre = {'intera griglia': None,
                'meta col blocco (0,1)': rettangolo(y0 - 3, (y0 + y1) // 2, x0 - 6, x1 + 7),
                'meta col blocco (8,9)': rettangolo((y0 + y1) // 2, y1 + 4, x0 - 6, x1 + 7)}
    print('1. Ricorrenze non banali a 30 in isolamento (istanti t):')
    for S in ([0, 1, 2, 3, 4], [8, 9, 2, 3, 4], [0, 1, 5, 6, 7], [8, 9, 5, 6, 7],
              [0, 1, 8, 9, 2, 3, 4], [0, 1, 8, 9, 5, 6, 7]):
        for nome, f in finestre.items():
            t = ricorrenze(ogg, S, f)
            print(f'   {S} {nome}: {"nessuna" if not t else (t[0], t[-1], len(t))}')
    print('2. Sfasamenti che danno la gun:')
    print('   ricetta da 10, queen bee (2,3,4) contro (5,6,7):', profilo('ten', [2, 3, 4], [5, 6, 7]))
    print('   ricetta da 8, unita (0,2,3,4) contro (1,5,6,7):', profilo('eight', [0, 2, 3, 4], [1, 5, 6, 7]))
    print('3. Meccanismo dello sfasamento +30:')
    R = [rif]
    for _ in range(200):
        R.append(step(R[-1]))
    P = [reduce(or_, (sposta(o, -30 if i in (2, 3, 4) else 0) for i, o in enumerate(ogg)))]
    for _ in range(200):
        P.append(step(P[-1]))
    prima = next(t for t in range(30, 201) if all(
        np.argwhere(array(P[s] ^ R[s - 30])).shape[0] in (0, 5) for s in range(t, 201)))
    for t in (prima, 100, 150, 200):
        d = P[t] ^ R[t - 30]
        c = np.argwhere(array(d))
        n = ndimage.label(array(d), np.ones((3, 3)))[1]
        print(f'   t={t}: differenza dal riferimento traslato di 30 = {len(c)} celle, {n} componente, '
              f'glider: {n == 1 and canonica(c) in FORME_GLIDER}, solo nel perturbato: {(d & R[t - 30]) == 0}, '
              f'posizione {c.min(0).tolist()}')
    diverse = [t for t in range(201) if P[t] != R[t]]
    print(f'   confronto con il riferimento NON traslato: ultima generazione con differenze t={max(diverse)}, '
          f'identici da t={max(diverse) + 1} a t=200 (il glider sopra e\' il primo glider del flusso)')


if __name__ == '__main__':
    main()
