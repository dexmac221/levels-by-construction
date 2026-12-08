"""Test fuori campione: ricette con un intermedio OSCILLANTE di periodo 2 (blinker o altro).
Uso: python oscillatore.py   (tabella in tempo reale nel terminale; LIVE=0 per disattivarla)

1. Ricerca deterministica di collisioni di due glider A, B che lasciano solo un oggetto di periodo 2,
   distinte a meno di traslazioni nello spazio-tempo, rotazioni e riflessioni.
2. Ricerca di un terzo glider C che colpisce l'oggetto e lascia un oggetto fermo, senza glider in
   fuga, con esito sensibile alla fase del blinker (verificato inserendo il blinker sfasato: un
   intervento sul livello meso, non una perturbazione dei glider).
3. livelli.Livelli ricava moduli, scadenza, periodo efficace e consumatore; MARGINE resta quello
   congelato sulla Gosper gun. Le previsioni vengono scritte in previsioni_oscillatore.csv e
   protocollo_oscillatore.txt PRIMA di qualunque simulazione della ricetta perturbata.
4. Verifica con la simulazione completa -> oscillatore_risultati.csv.

Previsioni dell'ipotesi (ritardi r = -d >= 0):
  - ritardo comune di A e B: riesce solo se r e' pari (periodo 2) ed entro la scadenza;
  - ritardo del solo C: riesce solo se r e' pari;
  - ritardi combinati: conta solo la differenza (r_C - r_AB) mod 2, piu' la scadenza spostata di r_C;
  - ritardi diversi fra A e B: falliscono salvo che A, B isolati riformino lo stesso blinker.
"""
import csv
from functools import reduce
from itertools import product
from operator import or_
import numpy as np
from gosper_experiment import parse, pack, array, step
from livelli import Livelli, MARGINE, esito_stato_finale, evolve, periodico, sposta
from vista import Tabella

BASE = parse('bo$2bo$3o!')  # glider che si muove verso (+1,+1)
DIREZIONI = [(1, 1), (1, -1), (-1, 1), (-1, -1)]


def glider(direzione, centro):
    sy, sx = direzione
    return pack({(centro[0] + sy * (y - 1), centro[1] + sx * (x - 1)) for y, x in BASE})


def libero_fino(oggetti, t):
    """Vero se i glider non interagiscono fino al tempo t."""
    tutti, sing = reduce(or_, oggetti), list(oggetti)
    for _ in range(t + 1):
        if tutti != reduce(or_, sing):
            return False
        tutti, sing = step(tutti), [step(o) for o in sing]
    return True


def forma_canonica(b):
    """Celle vive a meno di traslazione, rotazione e riflessione."""
    c = np.argwhere(array(b))
    migliore = None
    for flip in (False, True):
        x = c * ([1, -1] if flip else [1, 1])
        for _ in range(4):
            x = np.stack([x[:, 1], -x[:, 0]], 1)
            k = tuple(map(tuple, sorted((x - x.min(0)).tolist())))
            if migliore is None or k < migliore:
                migliore = k
    return migliore


def classe_collisione(oggetti, tmax=300):
    """Configurazione un istante prima del primo contatto, in forma canonica: due ricette con la
    stessa classe sono la stessa collisione traslata nello spazio-tempo o vista allo specchio."""
    tutti, sing = reduce(or_, oggetti), list(oggetti)
    prima = tutti
    for _ in range(tmax):
        if tutti != reduce(or_, sing):
            return forma_canonica(prima)
        prima = tutti
        tutti, sing = step(tutti), [step(o) for o in sing]
    return None


def cerca_consumatori(A, B, t0, prodotto, quanti=2):
    """Glider C che colpiscono l'oggetto p2 e lasciano solo un oggetto fermo, con esito sensibile
    alla fase dell'oggetto. Al massimo `quanti` reazioni di classe diversa, le piu' grandi."""
    cy, cx = np.argwhere(array(prodotto)).mean(0).round().astype(int)
    candidati, visti = [], set()
    for dC in DIREZIONI:
        perp = (dC[0], -dC[1])
        k = (t0 + 30) // 4 + 2
        for lane in range(-4, 5):
            centro = (cy - dC[0] * k + lane * perp[0], cx - dC[1] * k + lane * perp[1])
            for s in range(8):
                C = sposta(glider(dC, centro), -s)
                if C & (A | B) or not libero_fino([A | B, C], t0):
                    continue
                fin = periodico(A | B | C, 300, 1)
                if fin is None or fin[2].bit_count() < 4:
                    continue
                fine = fin[0] + 120
                esito = esito_stato_finale(A | B | C, fine)
                if esito(evolve(C, t0) | evolve(prodotto, 1), t0):
                    continue  # esito insensibile alla fase: periodo efficace 1, test poco informativo
                classe = classe_collisione([evolve(A | B, t0), evolve(C, t0)])
                if classe in visti:
                    continue
                visti.add(classe)
                candidati.append((-fin[2].bit_count(), len(candidati), C, fin[0], fine))
    return [c[2:] for c in sorted(candidati, key=lambda c: c[:2])[:quanti]]


# Coppie A,B delle tre classi di collisione gia' viste prima di introdurre la versione 2
# (ricette 0, 3 e 6 della prima esecuzione): da qui in poi non contano come test nuovi.
VISTE = [
    ([[87, 88], [88, 89], [89, 87], [89, 88], [89, 89]], [[85, 92], [86, 92], [86, 94], [87, 92], [87, 93]]),
    ([[87, 88], [88, 89], [89, 87], [89, 88], [89, 89]], [[87, 92], [88, 92], [88, 94], [89, 92], [89, 93]]),
    ([[87, 88], [88, 89], [89, 87], [89, 88], [89, 89]], [[88, 93], [89, 93], [89, 95], [90, 93], [90, 94]]),
]


def ricette():
    """Ricette distinte A+B -> oggetto p2 (senza glider in fuga) + consumatore C, in ordine fisso.
    'gia_vista' marca le collisioni A+B delle classi in VISTE."""
    A = glider((1, 1), (88, 88))
    viste = {classe_collisione([pack(a), pack(b)]) for a, b in VISTE}
    classi = set()
    for dB in DIREZIONI[1:]:
        for dy, dx in product(range(-10, 11), repeat=2):
            for s in range(4):
                B = sposta(glider(dB, (88 + dy, 88 + dx)), s)
                if A & B or not libero_fino([A, B], 1):
                    continue
                r = periodico(A | B, 120, 2)
                if not (r and r[1] == 2):
                    continue
                classe = classe_collisione([A, B])
                if classe in classi:
                    continue
                classi.add(classe)
                gia_vista = classe in viste
                for C, assestamento, fine in cerca_consumatori(A, B, r[0], r[2]):
                    yield [A, B, C], r[0], r[2], assestamento, fine, gia_vista, len(classi) - 1


def griglia(oggetti, scarti):
    return reduce(or_, (sposta(o, scarti.get(i, 0)) for i, o in enumerate(oggetti)))


def disegno():
    """Casi di test: (famiglia, scarti {indice: d})."""
    casi = []
    for d in range(-1, -61, -1):
        casi.append(('T1 ritardo comune A,B', {0: d, 1: d}))
    for d in [*range(-1, -41, -1), *range(1, 13)]:
        casi.append(('T2 solo C', {2: d}))
    for dab, dc in product(range(0, -25, -1), repeat=2):
        if dab and dc:
            casi.append(('T3 A,B e C combinati', {0: dab, 1: dab, 2: dc}))
    for da, db in product(range(0, -13, -1), repeat=2):
        if da != db:
            casi.append(('T4 A e B diversi', {0: da, 1: db}))
    for d in range(-1, -41, -1):
        casi.append(('T5 tutti e tre', {0: d, 1: d, 2: d}))
    return casi


RICETTE = 16  # ricette distinte (classe A+B, classe C) da provare
VERSIONI = (('v1', False), ('v2', 'geometrica'), ('v3', 'esatta'))


def main():
    live = Tabella('Intermedio oscillante (p2): previsioni congelate contro simulazione completa',
                   ['gruppo', 'versione', 'N', 'previsti ok', 'TP', 'TN', 'FP', 'FN', 'accuratezza'])
    # Fase 1: ricette, livello meso e previsioni, scritte su file prima di simulare le perturbazioni
    lavori, protocollo = [], ['Protocollo congelato prima della simulazione delle ricette perturbate.',
                              f'MARGINE={MARGINE} (congelato dalla ricetta da 10).',
                              'v1: prodotto, fase, scadenza per inserimento.',
                              'v2: + cantiere geometrico; introdotta dopo gli errori sulle classi in VISTE.',
                              'v3: + cantiere esatto; introdotta dopo aver visto TUTTE queste ricette: '
                              'solo diagnostica, nessuna pretesa fuori campione.']
    prev_righe = []
    for k, (oggetti, t0, prodotto, assestamento, fine, gia_vista, classe_ab) in enumerate(ricette()):
        if k == RICETTE:
            break
        live.stato(f'ricetta {k}: livello meso e previsioni')
        rif = reduce(or_, oggetti)
        esito = esito_stato_finale(rif, fine)
        L = Livelli(oggetti, esito, tmax=150)
        casi = [(fam, sc) for fam, sc in disegno() if griglia(oggetti, sc).bit_count() == 15]
        prev = []
        for _, imp in VERSIONI:
            L.impronta = imp
            prev.append([L.predici(sc) for _, sc in casi])
        gruppo = 'classi viste prima della v2' if gia_vista else 'classi nuove per v1 e v2'
        protocollo.append(f'\n# ricetta {k} (AB{classe_ab}, {gruppo})')
        for nome, o in zip('ABC', oggetti):
            protocollo.append(f'glider {nome}: celle {np.argwhere(array(o)).tolist()}')
        protocollo.append(f'oggetto p2 di {prodotto.bit_count()} celle formato a t={t0}; prodotto finale fermo di '
                          f'{evolve(rif, assestamento).bit_count()} celle dal t={assestamento}; '
                          f'esito = griglia identica al riferimento a t={fine}')
        protocollo.append(L.descrivi())
        protocollo.append(f'casi validi {len(casi)}; successi previsti ' +
                          ', '.join(f'{v} {sum(p for p, _ in pv)}' for (v, _), pv in zip(VERSIONI, prev)))
        for i, (fam, sc) in enumerate(casi):
            prev_righe.append([k, fam, [sc.get(j, 0) for j in range(3)], *[int(pv[i][0]) for pv in prev]])
        lavori.append((k, gruppo, oggetti, esito, casi, prev))
    with open('protocollo_oscillatore.txt', 'w') as f:
        f.write('\n'.join(protocollo) + '\n')
    with open('previsioni_oscillatore.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['ricetta', 'famiglia', 'scarti_ABC'] + [f'previsione_{v}' for v, _ in VERSIONI])
        w.writerows(prev_righe)
    print('\n'.join(protocollo), flush=True)

    # Fase 2: simulazione completa delle ricette perturbate
    righe, mappe = [], []
    for k, gruppo, oggetti, esito, casi, prev in lavori:
        for i, (fam, sc) in enumerate(casi):
            live.stato(f'ricetta {k} {fam} {[sc.get(j, 0) for j in range(3)]}')
            oss = esito(griglia(oggetti, sc))
            for (versione, _), pv in zip(VERSIONI, prev):
                pred = pv[i][0]
                chiave = (gruppo, versione)
                live.riga(chiave, gruppo=gruppo, versione=versione)
                for campo in ('N', 'previsti ok', 'TP', 'TN', 'FP', 'FN'):
                    live.righe[chiave].setdefault(campo, 0)
                live.somma(chiave, 'N')
                live.somma(chiave, 'previsti ok', int(pred))
                live.somma(chiave, ('T' if pred == oss else 'F') + ('P' if pred else 'N'))
                r = live.righe[chiave]
                r['accuratezza'] = (r['TP'] + r['TN']) / r['N']
            righe.append([k, gruppo, fam, [sc.get(j, 0) for j in range(3)],
                          *[int(pv[i][0]) for pv in prev], int(oss), prev[-1][i][1]])
        mappa = {tuple(r[3][1:]): r[7] for r in righe if r[0] == k and r[2].startswith('T3')}
        mappe.append(f'ricetta {k} ({gruppo}): T3 osservato, righe = ritardo A,B 1..24, colonne = ritardo C 1..24')
        for rab in range(1, 25):
            mappe.append(f'{rab:3d} ' + ''.join('#' if mappa.get((-rab, -rc)) else '.' if (-rab, -rc) in mappa
                                                else ' ' for rc in range(1, 25)))
    live.stato('fine')
    live.chiudi()
    with open('oscillatore_risultati.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['ricetta', 'gruppo', 'famiglia', 'scarti_ABC'] + [f'previsione_{v}' for v, _ in VERSIONI]
                   + ['esito', 'motivo_v3'])
        w.writerows(righe)
    with open('mappe_oscillatore.txt', 'w') as f:
        f.write('\n'.join(mappe) + '\n')
    # La regola di fase da sola: nei test T1-T3 la previsione di fase e' "differenza dei ritardi pari"
    fase = [r for r in righe if r[2][:2] in ('T1', 'T2', 'T3')]
    dispari = [r for r in fase if (r[3][2] - r[3][0]) % 2]
    print(f'regola di fase: {len(dispari)} casi con differenza di ritardo dispari, '
          f'riusciti {sum(r[7] for r in dispari)} (previsti 0)')
    for j, (versione, _) in enumerate(VERSIONI):
        err = [r for r in righe if r[4 + j] != r[7]]
        famiglie = sorted({r[2][:2] for r in err})
        print(f'{versione}: errori {len(err)} su {len(righe)} (famiglie: {", ".join(famiglie) or "-"})')
    print('\n'.join(mappe[:25]))


if __name__ == '__main__':
    main()
