"""Livello meso nelle due sintesi della Gosper gun (10 e 8 glider). Uso: python moduli.py
Tabella in tempo reale se l'uscita e' un terminale (LIVE=0 per disattivarla).

Test:
  A  ritardo comune dei glider di ciascun modulo, d = -1..-84 (simulazione completa)
  B  tutti i 3.066 stati validi di interventi.csv (etichetta gia' nel CSV, nessuna nuova simulazione)
  C  ricetta da 8: stesso disegno di interventi.csv (45/28 coppie, m=-24..-7 e 7..16, tre bracci)
La previsione viene solo da livelli.Livelli; la simulazione completa serve solo a verificarla.
Scrive moduli_risultati.csv.
"""
import csv
from itertools import combinations
from livelli import Livelli, esito_gun, evolve
from gosper_experiment import SOURCES, variations
from vista import Tabella

COLONNE = ['test', 'versione', 'N', 'TP', 'TN', 'FP', 'FN', 'accuratezza']
VERSIONI = (('v1', False), ('v2', 'geometrica'), ('v3', 'esatta'))


def previsioni(L, scarti):
    out = []
    for _, imp in VERSIONI:
        L.impronta = imp
        out.append(L.predici(scarti))
    return out


def registra(live, test, prev, oss):
    for (versione, _), (pred, _) in zip(VERSIONI, prev):
        chiave = (test, versione)
        live.riga(chiave, test=test, versione=versione)
        for campo in ('N', 'TP', 'TN', 'FP', 'FN'):
            live.righe[chiave].setdefault(campo, 0)
        live.somma(chiave, 'N')
        live.somma(chiave, ('T' if pred == oss else 'F') + ('P' if pred else 'N'))
        r = live.righe[chiave]
        r['accuratezza'] = (r['TP'] + r['TN']) / r['N']


def main():
    righe = []
    live = Tabella('Livello meso: previsione (solo moduli isolati) contro simulazione completa', COLONNE)
    analisi = {}
    for nome in ('ten', 'eight'):
        live.stato(f'{nome}: ricerca moduli e scadenze')
        rif, oggetti = next(variations(SOURCES[nome], True))
        esito = esito_gun(rif)
        L = Livelli(oggetti, esito)
        analisi[nome] = (L, oggetti, esito)
        print(f'[{nome}] {len(oggetti)} glider\n' + L.descrivi(), flush=True)

    # A: ritardo comune dei glider di ogni modulo
    L, oggetti, esito = analisi['ten']
    n = len(oggetti)
    for m in L.moduli:
        chiave = f"ten A modulo {m['S']}"
        for d in range(-1, -85, -1):
            live.stato(f'{chiave} d={d}')
            scarti = {i: d for i in m['S']}
            griglia = 0
            for i, o in enumerate(oggetti):
                from livelli import sposta
                griglia |= sposta(o, scarti.get(i, 0))
            if griglia.bit_count() != 5 * n:
                continue
            prev = previsioni(L, scarti)
            oss = esito(griglia)
            registra(live, chiave, prev, oss)
            righe.append(['ten', 'A', m['S'], (d,) * len(m['S']), *[int(p) for p, _ in prev], int(oss), prev[-1][1]])

    # B: tutti gli stati validi di interventi.csv
    for r in csv.DictReader(open('interventi.csv')):
        if r['status'] != 'valid':
            continue
        a, b, mm, dd = int(r['a']), int(r['b']), int(r['mean']), int(r['delta'])
        scarti = {a: mm + dd, b: mm - dd}
        prev = previsioni(L, scarti)
        oss = r['gun'] == '1'
        chiave = 'ten B interventi.csv' + (' (m>0)' if mm > 0 else ' (m<0)')
        live.stato(f'{chiave} coppia ({a},{b})')
        registra(live, chiave, prev, oss)
        righe.append(['ten', 'B', (a, b), (mm + dd, mm - dd), *[int(p) for p, _ in prev], int(oss), prev[-1][1]])

    # C: ricetta da 8, stesso disegno di interventi.csv
    L8, oggetti8, esito8 = analisi['eight']
    from livelli import sposta
    n8 = len(oggetti8)
    for a, b in combinations(range(n8), 2):
        live.stato(f'eight C coppia ({a},{b})')
        for mm in [*range(-24, -6), *range(7, 17)]:
            for dd in (0, -1, 1):
                scarti = {a: mm + dd, b: mm - dd}
                griglia = 0
                for i, o in enumerate(oggetti8):
                    griglia |= sposta(o, scarti.get(i, 0))
                if griglia.bit_count() != 5 * n8:
                    continue
                prev = previsioni(L8, scarti)
                oss = esito8(griglia)
                chiave = 'eight C coppie' + (' (m>0)' if mm > 0 else ' (m<0)')
                registra(live, chiave, prev, oss)
                righe.append(['eight', 'C', (a, b), (mm + dd, mm - dd), *[int(p) for p, _ in prev], int(oss), prev[-1][1]])
    live.stato('fine')
    live.chiudi()

    with open('moduli_risultati.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['ricetta', 'test', 'glider', 'scarti', 'previsione_v1', 'previsione_v2',
                    'previsione_v3', 'esito', 'motivo_v3'])
        w.writerows(righe)
    for j, (versione, _) in enumerate(VERSIONI):
        errori = [r for r in righe if r[4 + j] != r[7]]
        print(f'errori di previsione {versione}:', len(errori))
        for r in errori[:6]:
            print('  ', r)


if __name__ == '__main__':
    main()
