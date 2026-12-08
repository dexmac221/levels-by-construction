"""Scala dei periodi: un glider consumatore C "legge" due oscillatori di periodi diversi.
Uso: python scala_periodi.py [periodo file_sintesi]   (tabella in tempo reale nel terminale; LIVE=0 per disattivarla)

Componenti: blinker (p2) da 2 glider (oscillatore.cerca_blinker, il primo che si forma prima) e
oscillatore p3 da 3 glider (prima sintesi pulita di sintesi_tre_glider.csv). La sintesi p3 viene
traslata accanto al blinker in una delle posizioni fisse elencate in POSIZIONI.

Scelta di C (criteri fissati prima dei test, si prende il primo nell'ordine del ciclo):
  (1) le due sintesi non si toccano e i due oscillatori formati non interagiscono;
  (2) C reagisce, e il residuo finale nella finestra (senza glider in fuga) e' periodico;
  (3) la scoperta dei livelli trova le due foglie e una radice con entrambe come figli, con
      periodo efficace pieno (2 e 3) e scadenze misurabili.

Ipotesi messe alla prova (la regola di composizione di gerarchia.Gerarchia):
  F1  solo C ritardato: riesce solo con ritardi multipli di mcm(2,3) = 6;
  F2  ritardi di blinker, p3 e C: riesce sse r_C = r_blinker (mod 2) e r_C = r_p3 (mod 3),
      cioe' una sola classe di r_C modulo 6 per ogni coppia di ritardi dei produttori (teorema
      cinese del resto), entro le scadenze;
  F3  ritardi profondi di un solo produttore: multipli del suo periodo, entro la scadenza;
  F4  ritardi diversi fra i glider della sintesi p3: falliscono salvo che la simulazione isolata
      del modulo riformi lo stesso oggetto.
Le traslazioni globali (tutti i ritardi uguali) sono escluse: sono banali per costruzione.
"""
import csv
import sys
from math import lcm
from functools import reduce
from itertools import product
from operator import or_
import ast
import numpy as np
from gosper_experiment import SIDE, array, step, pack
from gerarchia import Gerarchia, senza_glider, rettangolo, periodico_residuo
from livelli import evolve, sposta, periodico
from oscillatore import glider, DIREZIONI, libero_fino, classe_collisione
from vista import Tabella

POSIZIONI = [(0, 14), (0, -14), (14, 0), (-14, 0), (10, 10), (10, -10), (-10, 10), (-10, -10)]
VERSIONI = (('v1', None), ('v3', 'esatta'))


def trasla(b, dy, dx):
    s = dy * SIDE + dx
    return b << s if s >= 0 else b >> -s


def centro(b):
    return np.argwhere(array(b)).mean(0)


def blinker_da_due_glider(quante=10):
    """Prime `quante` classi distinte di collisione A+B che lasciano solo un blinker; si sceglie
    quella che lo forma prima."""
    A = glider((1, 1), (88, 88))
    trovate, viste = [], set()
    for dB in DIREZIONI[1:]:
        for dy, dx in product(range(-10, 11), repeat=2):
            for s in range(4):
                B = sposta(glider(dB, (88 + dy, 88 + dx)), s)
                if A & B or not libero_fino([A, B], 1):
                    continue
                r = periodico(A | B, 120, 2)
                if r and r[1] == 2 and r[2].bit_count() == 3:
                    k = classe_collisione([A, B])
                    if k not in viste:
                        viste.add(k)
                        trovate.append((A, B, r[0], r[2]))
                        if len(trovate) == quante:
                            return min(trovate, key=lambda x: x[2])
    return min(trovate, key=lambda x: x[2])


# argomenti: periodo del secondo oscillatore e file delle sintesi a 3 glider
P = int(sys.argv[1]) if len(sys.argv) > 1 else 3
FILE = sys.argv[2] if len(sys.argv) > 2 else 'sintesi_tre_glider.csv'
M = lcm(2, P)


def componenti():
    A, B, t_bl, prod_bl = blinker_da_due_glider()
    riga = next(r for r in csv.DictReader(open(FILE))
                if r['periodo'] == str(P) and r['senza_glider_in_fuga'] == '1')
    p3 = [pack(ast.literal_eval(riga[k])) for k in ('A', 'B', 'C')]
    t_p3, _, prod_p3 = periodico(reduce(or_, p3), 300, P)
    return [A, B], t_bl, prod_bl, p3, t_p3, prod_p3


def cerca_C(bl, t_bl, prod_bl, p3, t_p3, prod_p3, live):
    cb = centro(prod_bl)
    for dy, dx in POSIZIONI:
        sposto = (np.round(cb + [dy, dx] - centro(prod_p3))).astype(int)
        p3t = [trasla(g, *sposto) for g in p3]
        prod_p3t = trasla(prod_p3, *sposto)
        sinte = reduce(or_, bl + p3t)
        if reduce(or_, bl) & reduce(or_, p3t) or not libero_fino([reduce(or_, bl), reduce(or_, p3t)],
                                                                 max(t_bl, t_p3) + 20):
            continue
        r = periodico(sinte, 300, M)
        if r is None or r[1] != M:
            continue
        c_all = np.argwhere(array(prod_bl | prod_p3t))
        finestra = rettangolo(c_all[:, 0].min() - 25, c_all[:, 0].max() + 26,
                              c_all[:, 1].min() - 25, c_all[:, 1].max() + 26)
        mid = c_all.mean(0).round().astype(int)
        arrivo = max(t_bl, t_p3) + 25
        senza_C = senza_glider(evolve(sinte, 400)) & finestra
        for dC in DIREZIONI:
            perp = (dC[0], -dC[1])
            k = arrivo // 4 + 3
            for lane in range(-10, 11):
                c0 = (mid[0] - dC[0] * k + lane * perp[0], mid[1] - dC[1] * k + lane * perp[1])
                if not (6 <= c0[0] < 186 and 6 <= c0[1] < 186):
                    continue
                for s in range(2 * M):
                    live.stato(f'ricerca di C: posizione {(dy, dx)} direzione {dC} corsia {lane} s {s}')
                    C = sposta(glider(dC, c0), -s)
                    if C & sinte or not libero_fino([sinte, C], max(t_bl, t_p3) + 5):
                        continue
                    res = periodico_residuo(sinte | C, 400, M, finestra)
                    if res is None or res[2] == senza_C:
                        continue
                    fine = res[0] + 90
                    bersaglio = senza_glider(evolve(sinte | C, fine)) & finestra

                    def esito(b, t0=0, _f=fine, _w=finestra, _b=bersaglio):
                        return senza_glider(evolve(b, _f - t0)) & _w == _b
                    # filtro rapido: l'esito deve cambiare spostando di 1 la fase di ciascun oscillatore
                    resto_bl = evolve(reduce(or_, p3t + [C]), t_bl)
                    resto_p3 = evolve(reduce(or_, bl + [C]), t_p3)
                    if esito(resto_bl | evolve(prod_bl, 1), t_bl) or esito(resto_p3 | evolve(prod_p3t, 1), t_p3):
                        continue
                    oggetti = bl + p3t + [C]
                    G = Gerarchia(oggetti, esito, tmax=min(fine - 10, 380), kextra=1, pmax=max(M, 6), finestra=finestra)
                    foglie = [m for m in G.moduli if not m['figli']]
                    radici = [m for m in G.moduli if m['padre'] is None]
                    if (len(foglie) == 2 and len(radici) == 1 and len(radici[0]['figli']) == 2
                            and sorted(m['p_eff'] for m in foglie) == sorted([2, P])
                            and all(m['D'] is not None for m in foglie)):
                        return oggetti, G, esito, fine, (dy, dx)
    raise RuntimeError('nessun consumatore soddisfa i criteri')


def disegno(i_bl, i_p3, i_C):
    casi = []
    for r in range(1, 4 * M + 1):
        casi.append(('F1 solo C', {i_C: -r}))
    for rb, rp, rc in product(range(0, 4), range(0, P + 3), range(0, 2 * M)):
        if (rb, rp, rc) != (0, 0, 0) and not (rb == rp == rc):
            casi.append((f'F2 blinker x p{P} x C', {**{i: -rb for i in i_bl}, **{i: -rp for i in i_p3}, i_C: -rc}))
    for r in range(1, 61):
        casi.append(('F3 solo blinker', {i: -r for i in i_bl}))
        casi.append((f'F3 solo p{P}', {i: -r for i in i_p3}))
    for ds in product(range(0, 4), repeat=3):
        if len(set(ds)) > 1:
            casi.append((f'F4 glider del p{P} diversi', {i: -d for i, d in zip(i_p3, ds)}))
    return casi


def main():
    live = Tabella(f'Scala dei periodi: C legge un blinker (p2) e un oscillatore p{P}',
                   ['famiglia', 'versione', 'N', 'previsti ok', 'TP', 'TN', 'FP', 'FN', 'accuratezza'])
    bl, t_bl, prod_bl, p3, t_p3, prod_p3 = componenti()
    oggetti, G, esito, fine, pos = cerca_C(bl, t_bl, prod_bl, p3, t_p3, prod_p3, live)
    i_bl, i_p3, i_C = [0, 1], [2, 3, 4], 5
    casi = [(f, sc) for f, sc in disegno(i_bl, i_p3, i_C)
            if reduce(or_, (sposta(o, sc.get(i, 0)) for i, o in enumerate(oggetti))).bit_count() == 30]
    prev = [[G.predici(sc, cantiere=c) for _, c in VERSIONI] for _, sc in casi]
    protocollo = ['Protocollo congelato prima delle simulazioni delle ricette perturbate.',
                  f'blinker formato a t={t_bl}; oscillatore p{P} formato a t={t_p3}; posizione relativa {pos}',
                  *(f'glider {i}: celle {np.argwhere(array(o)).tolist()}' for i, o in enumerate(oggetti)),
                  f'esito = residuo senza glider nella finestra identico al riferimento a t={fine}',
                  G.descrivi(),
                  f'casi {len(casi)}; successi previsti v1 {sum(p[0][0] for p in prev)}, v3 {sum(p[1][0] for p in prev)}']
    with open(f'protocollo_scala_p{P}.txt', 'w') as f:
        f.write('\n'.join(protocollo) + '\n')
    with open(f'previsioni_scala_p{P}.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['famiglia', 'scarti', 'previsione_v1', 'previsione_v3', 'motivo_v1'])
        for (fam, sc), p in zip(casi, prev):
            w.writerow([fam, sorted(sc.items()), int(p[0][0]), int(p[1][0]), p[0][1]])
    print('\n'.join(protocollo), flush=True)

    righe = []
    for (fam, sc), p in zip(casi, prev):
        live.stato(f'{fam} {sorted(sc.items())}')
        oss = esito(reduce(or_, (sposta(o, sc.get(i, 0)) for i, o in enumerate(oggetti))))
        for (versione, _), (pred, _) in zip(VERSIONI, p):
            chiave = (fam, versione)
            live.riga(chiave, famiglia=fam, versione=versione)
            for campo in ('N', 'previsti ok', 'TP', 'TN', 'FP', 'FN'):
                live.righe[chiave].setdefault(campo, 0)
            live.somma(chiave, 'N')
            live.somma(chiave, 'previsti ok', int(pred))
            live.somma(chiave, ('T' if pred == oss else 'F') + ('P' if pred else 'N'))
            rr = live.righe[chiave]
            rr['accuratezza'] = (rr['TP'] + rr['TN']) / rr['N']
        righe.append([fam, sorted(sc.items()), int(p[0][0]), int(p[1][0]), int(oss), p[0][1]])
    live.stato('fine')
    live.chiudi()
    with open(f'scala_risultati_p{P}.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['famiglia', 'scarti', 'previsione_v1', 'previsione_v3', 'esito', 'motivo_v1'])
        w.writerows(righe)
    for j, (versione, _) in enumerate(VERSIONI):
        err = [r for r in righe if r[2 + j] != r[4]]
        print(f'{versione}: errori {len(err)} su {len(righe)}')
        for r in err[:12]:
            print('   ', r)
    # F2 come tabella: per ogni coppia (r_blinker, r_p3) le classi di r_C che riescono
    f2 = {}
    for r in righe:
        if r[0].startswith('F2') and r[4]:
            sc = dict(r[1])
            f2.setdefault((-sc.get(0, 0), -sc.get(2, 0)), []).append(-sc.get(5, 0))
    print(f'F2 osservato: (ritardo blinker, ritardo p{P}) -> ritardi di C riusciti')
    for k in sorted(f2):
        print('   ', k, sorted(f2[k]))


if __name__ == '__main__':
    main()
