"""Livelli in catena nella sintesi da 10 glider della Gosper gun. Uso: python catena.py
Tabella in tempo reale se l'uscita e' un terminale (LIVE=0 per disattivarla).

Parte A  la ricetta com'e': blocchi (periodo 1) -> nucleo della gun (periodo 30).
Parte B  la ricetta piu' un glider E che colpisce la gun: blocchi -> gun -> prodotto finale.
         E e' scelto da una ricerca deterministica con criteri fissati prima dei test:
         (1) il prodotto finale nella finestra della gun, tolti i glider in fuga, e' periodico
             (periodo <= 2) e diverso dalla gun; (2) la scoperta automatica trova tre livelli;
         (3) la scadenza della gun e' misurabile per inserimento. Si prende il primo nell'ordine.
In entrambe le parti: livello meso con gerarchia.Gerarchia, previsioni scritte su file prima delle
simulazioni (protocollo_catena.txt, previsioni_catena.csv), poi verifica con la simulazione completa
(catena_risultati.csv). Versioni del predittore: v1 senza controllo del cantiere, v3 cantiere esatto.

Previsioni nuove (non testate prima nel progetto e non presenti, per quanto trovato, in letteratura):
  - i sei glider delle queen bee ritardati insieme di Delta non rompono la gun;
  - la scadenza dei blocchi slitta con Delta (composizione delle scadenze lungo la catena);
  - glider delle due queen bee con ritardi diversi: fallimento, anche se la differenza e' 30;
  - parte B: E contro la gun conta solo modulo il periodo efficace del nucleo (30 o un divisore),
    e la condizione riguarda la differenza fra il ritardo di E e quello delle queen bee, non quello dei
    blocchi.
"""
import csv
from functools import reduce
from itertools import combinations, product
from operator import or_
import numpy as np
from gosper_experiment import SOURCES, variations, array, step
from gerarchia import Gerarchia, senza_glider, rettangolo, periodico_residuo
from livelli import esito_gun, evolve, sposta
from oscillatore import glider, DIREZIONI, libero_fino
from vista import Tabella

VERSIONI = (('v1', None), ('v3', 'esatta'))


def griglia(oggetti, scarti):
    return reduce(or_, (sposta(o, scarti.get(i, 0)) for i, o in enumerate(oggetti)))


def gruppi_interazione(oggetti, indici, tmax=120):
    """Partizione degli indici in gruppi chiusi: si fondono due gruppi quando le loro evoluzioni,
    prese da sole, interagiscono (l'evoluzione dell'unione differisce dalla sovrapposizione)."""
    gruppi = [[i] for i in indici]
    fuso = True
    while fuso:
        fuso = False
        for a, b in combinations(range(len(gruppi)), 2):
            ga = reduce(or_, (oggetti[i] for i in gruppi[a]))
            gb = reduce(or_, (oggetti[i] for i in gruppi[b]))
            if not libero_fino([ga, gb], tmax):
                gruppi[a] = sorted(gruppi[a] + gruppi[b])
                del gruppi[b]
                fuso = True
                break
    return sorted(gruppi)


def esito_finestra(rif, fine, finestra):
    bersaglio = senza_glider(evolve(rif, fine)) & finestra

    def esito(b, t0=0):
        return senza_glider(evolve(b, fine - t0)) & finestra == bersaglio
    return esito


def cerca_E(oggetti, finestra, fine):
    """Primo glider E (ordine fisso) che soddisfa i criteri (1)-(3) del docstring."""
    rif = reduce(or_, oggetti)
    nucleo = senza_glider(evolve(rif, 150)) & finestra
    cy, cx = np.argwhere(array(nucleo)).mean(0).round().astype(int)
    gun_fine = senza_glider(evolve(rif, fine)) & finestra
    for dC in DIREZIONI:
        perp = (dC[0], -dC[1])
        k = 130 // 4
        for lane in range(-20, 21):
            centro = (cy - dC[0] * k + lane * perp[0], cx - dC[1] * k + lane * perp[1])
            if not (8 <= centro[0] < 184 and 8 <= centro[1] < 184):
                continue
            for s in range(30):
                E = sposta(glider(dC, centro), -s)
                if E & rif or not libero_fino([rif, E], 60):
                    continue
                stato = evolve(rif | E, fine - 2)
                r = [senza_glider(evolve(stato, i)) & finestra for i in range(3)]
                if r[2] == gun_fine or not r[2] or not (r[2] == r[1] or r[2] == r[0]):
                    continue
                tutti = oggetti + [E]
                G = Gerarchia(tutti, esito_finestra(rif | E, fine, finestra), tmax=fine - 40)
                livelli = [m for m in G.moduli if len(m['S']) >= 10]
                if len(livelli) == 2 and livelli[0]['D'] is not None and livelli[0]['p'] == 30:
                    return E, G
    raise RuntimeError('nessun glider E soddisfa i criteri')


def registra(live, gruppo, prev, oss):
    for (versione, _), (pred, _) in zip(VERSIONI, prev):
        chiave = (gruppo, versione)
        live.riga(chiave, famiglia=gruppo, versione=versione)
        for campo in ('N', 'previsti ok', 'TP', 'TN', 'FP', 'FN'):
            live.righe[chiave].setdefault(campo, 0)
        live.somma(chiave, 'N')
        live.somma(chiave, 'previsti ok', int(pred))
        live.somma(chiave, ('T' if pred == oss else 'F') + ('P' if pred else 'N'))
        r = live.righe[chiave]
        r['accuratezza'] = (r['TP'] + r['TN']) / r['N']


def disegno_A(qb, meta):
    casi = []
    for d in range(-1, -81, -1):
        casi.append(('A1 queen bee insieme', {i: d for i in qb}))
    for rb, dq in product(range(0, -111, -10), range(0, -41, -10)):
        if rb or dq:
            casi.append(('A2 blocco (0,1) x queen bee', {0: rb, 1: rb, **{i: dq for i in qb}}))
            casi.append(('A3 blocco (8,9) x queen bee', {8: rb, 9: rb, **{i: dq for i in qb}}))
    h1, h2 = meta
    for d1, d2 in product((0, -10, -20, -30, -60), repeat=2):
        if d1 != d2:
            casi.append(('A4 due queen bee sfasate', {**{i: d1 for i in h1}, **{i: d2 for i in h2}}))
    return casi


def disegno_B(qb, iE):
    casi = []
    for d in range(-1, -91, -1):
        casi.append(('B1 solo E', {iE: d}))
        casi.append(('B2 tutta la gun', {i: d for i in range(10)}))
    for dq, de in product((0, -1, -2, -5, -10, -15, -29, -30, -31, -45, -60), (0, -1, -15, -30, -31, -60)):
        if dq or de:
            casi.append(('B3 queen bee x E', {**{i: dq for i in qb}, iE: de}))
    for rb, dq, de in product(range(0, -101, -20), (0, -30), (0, -30)):
        if rb:
            casi.append(('B4 blocco x queen bee x E', {0: rb, 1: rb, **{i: dq for i in qb}, iE: de}))
    return casi


def main():
    live = Tabella('Livelli in catena: previsione per composizione contro simulazione completa',
                   ['famiglia', 'versione', 'N', 'previsti ok', 'TP', 'TN', 'FP', 'FN', 'accuratezza'])
    rif, oggetti = next(variations(SOURCES['ten'], True))
    n = len(oggetti)
    protocollo = ['Protocollo congelato prima delle simulazioni delle ricette perturbate.']

    # Parte A
    live.stato('A: scoperta dei livelli')
    esitoA = esito_gun(rif, fine=400)
    GA = Gerarchia(oggetti, esitoA, tmax=300)
    gun = next(m for m in GA.moduli if len(m['S']) == n)
    qb = list(gun['extra'])
    # sottogruppi delle queen bee: ultima partizione prima che i gruppi si fondano in uno solo
    meta = None
    for orizzonte in range(5, 121, 5):
        p = gruppi_interazione(oggetti, qb, orizzonte)
        if len(p) == 1:
            break
        meta = p
    meta = [g for g in meta if len(g) > 1]
    protocollo += ['# Parte A: ricetta da 10 glider', GA.descrivi(),
                   f'glider delle queen bee: {qb}; gruppi che interagiscono fra loro: {meta}']
    assert len(meta) == 2, meta
    casiA = [(f, sc) for f, sc in disegno_A(qb, meta) if griglia(oggetti, sc).bit_count() == 5 * n]
    prevA = [[GA.predici(sc, cantiere=c) for _, c in VERSIONI] for _, sc in casiA]

    # Parte B
    live.stato('B: ricerca del glider E e scoperta dei livelli')
    nucleo = senza_glider(evolve(rif, 150))
    c = np.argwhere(array(nucleo))
    finestra = rettangolo(max(c[:, 0].min() - 30, 0), min(c[:, 0].max() + 31, 192),
                          max(c[:, 1].min() - 30, 1), min(c[:, 1].max() + 31, 191))
    fineB = 420
    E, GB = cerca_E(oggetti, finestra, fineB)
    oggettiB = oggetti + [E]
    iE = n
    esitoB = GB.esito
    protocollo += ['# Parte B: ricetta + glider E', f'E: celle {np.argwhere(array(E)).tolist()}',
                   f'finestra di confronto: righe {c[:, 0].min() - 30}..{c[:, 0].max() + 30}, '
                   f'colonne {c[:, 1].min() - 30}..{c[:, 1].max() + 30}; esito = residuo senza glider '
                   f'identico al riferimento a t={fineB}', GB.descrivi()]
    qbB = list(next(m for m in GB.moduli if len(m['S']) == n)['extra'])
    casiB = [(f, sc) for f, sc in disegno_B(qbB, iE) if griglia(oggettiB, sc).bit_count() == 5 * (n + 1)]
    prevB = [[GB.predici(sc, cantiere=c) for _, c in VERSIONI] for _, sc in casiB]

    protocollo.append(f'casi: parte A {len(casiA)}, parte B {len(casiB)}; successi previsti v1 '
                      f'{sum(p[0][0] for p in prevA)} + {sum(p[0][0] for p in prevB)}, v3 '
                      f'{sum(p[1][0] for p in prevA)} + {sum(p[1][0] for p in prevB)}')
    with open('protocollo_catena.txt', 'w') as f:
        f.write('\n'.join(protocollo) + '\n')
    with open('previsioni_catena.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['parte', 'famiglia', 'scarti', 'previsione_v1', 'previsione_v3', 'motivo_v1'])
        for parte, casi, prev in (('A', casiA, prevA), ('B', casiB, prevB)):
            for (fam, sc), p in zip(casi, prev):
                w.writerow([parte, fam, sorted(sc.items()), int(p[0][0]), int(p[1][0]), p[0][1]])
    print('\n'.join(protocollo), flush=True)

    righe = []
    for parte, ogg, esito, casi, prev in (('A', oggetti, esitoA, casiA, prevA),
                                          ('B', oggettiB, esitoB, casiB, prevB)):
        for (fam, sc), p in zip(casi, prev):
            live.stato(f'{fam} {sorted(sc.items())[:4]}...')
            oss = esito(griglia(ogg, sc))
            registra(live, fam, p, oss)
            righe.append([parte, fam, sorted(sc.items()), int(p[0][0]), int(p[1][0]), int(oss), p[0][1]])
    live.stato('fine')
    live.chiudi()
    with open('catena_risultati.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['parte', 'famiglia', 'scarti', 'previsione_v1', 'previsione_v3', 'esito', 'motivo_v1'])
        w.writerows(righe)
    for j, (versione, _) in enumerate(VERSIONI):
        err = [r for r in righe if r[3 + j] != r[5]]
        print(f'{versione}: errori {len(err)} su {len(righe)}')
        for r in err[:10]:
            print('   ', r[:2], r[2][:6], 'previsto', r[3 + j], 'osservato', r[5], r[6])


if __name__ == '__main__':
    main()
