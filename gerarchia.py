"""Livelli in catena: moduli annidati scoperti automaticamente e previsione per composizione.

Estende livelli.Livelli, che riconosce un solo livello intermedio.

Livello 1: insieme minimo di glider che da soli diventano periodici, senza glider in fuga, con un
           prodotto presente nel riferimento nello stesso istante (come in livelli.py).
Livello k: uno o due moduli "figli" non ancora usati piu' un insieme minimo di glider liberi
           ("extra") la cui evoluzione isolata, dopo la formazione dei figli, diventa periodica a
           meno dei glider in fuga, con un prodotto presente nel riferimento e diverso dai prodotti
           dei figli.

Previsione dal basso verso l'alto, senza simulare la ricetta perturbata completa:
  foglia   simulazione isolata dei soli glider della foglia: istante di formazione e sfasamento.
  interno  gli extra, glider in moto, devono avere tutti lo stesso ritardo Delta. Ogni figlio deve
           avere uno sfasamento congruo a Delta modulo il suo periodo efficace ed essere pronto entro
           D_figlio + Delta + MARGINE. Il prodotto nasce a tau + Delta, sfasato di Delta.
  radici   i glider fuori da ogni modulo non possono essere ritardati. Una radice con consumatori deve
           avere sfasamento 0 modulo il periodo efficace ed essere pronta entro D + MARGINE; una radice
           senza consumatori (il prodotto finale) deve avere sfasamento 0 modulo il suo periodo
           efficace rispetto all'esito.
Opzione cantiere='esatta': il cantiere di ogni modulo e il resto, evoluti separatamente, non devono
interagire prima che il prodotto sia formato.

Le scadenze D e i periodi efficaci si misurano solo con interventi sul livello del modulo: si inserisce
il prodotto, nella fase giusta o sfasato, nella traiettoria degli altri glider.
"""
from functools import reduce
from itertools import combinations
from operator import or_
import numpy as np
from scipy import ndimage
from gosper_experiment import parse, pack, array, step
from livelli import MARGINE, evolve, periodico, sposta


def canonica(c):
    """Forma di un insieme di coordinate a meno di traslazione, rotazione e riflessione."""
    migliore = None
    for flip in (False, True):
        x = c * ([1, -1] if flip else [1, 1])
        for _ in range(4):
            x = np.stack([x[:, 1], -x[:, 0]], 1)
            k = tuple(map(tuple, sorted((x - x.min(0)).tolist())))
            if migliore is None or k < migliore:
                migliore = k
    return migliore


def _forme_glider():
    g, forme = pack({(50 + y, 50 + x) for y, x in parse('bo$2bo$3o!')}), set()
    for _ in range(4):
        forme.add(canonica(np.argwhere(array(g))))
        g = step(g)
    return forme


FORME_GLIDER = _forme_glider()


def senza_glider(b):
    """Toglie le componenti connesse (8-vicini) che sono glider isolati."""
    if b == 0:
        return 0
    a = array(b)
    lab, n = ndimage.label(a, np.ones((3, 3)))
    if n == 0:
        return 0
    dim = np.bincount(lab.ravel())
    for i in np.flatnonzero(dim == 5):
        if i == 0:
            continue
        c = np.argwhere(lab == i)
        if canonica(c) in FORME_GLIDER:
            b &= ~pack(c)
    return b


def rettangolo(y0, y1, x0, x1):
    return pack((y, x) for y in range(y0, y1) for x in range(x0, x1))


def periodico_residuo(b, tmax=300, pmax=30, finestra=None):
    """(t0, p, residuo a t0) se, tolti i glider in fuga, lo stato e' periodico di periodo p da t0
    fino a tmax (con almeno due periodi di prova); altrimenti None."""
    stati = []
    for _ in range(tmax + 1):
        stati.append(b)
        b = step(b)
    cache = {}

    def res(t):
        if t not in cache:
            r = senza_glider(stati[t])
            cache[t] = r & finestra if finestra is not None else r
        return cache[t]
    if res(tmax) == 0:
        return None
    for p in range(1, pmax + 1):
        if res(tmax) != res(tmax - p):
            continue
        t = tmax - p
        while t - 1 >= 0 and res(t - 1) == res(t - 1 + p):
            t -= 1
        if t <= tmax - 2 * p:
            return t, p, res(t)
    return None


class Gerarchia:
    def __init__(self, oggetti, esito, tmax=300, kfoglia=4, kextra=7, pmax=30, finestra=None,
                 cantiere=None):
        self.oggetti = list(oggetti)
        self.esito = esito
        self.tmax = tmax
        self.finestra = finestra
        self.cantiere = cantiere
        rif = reduce(or_, self.oggetti)
        self.frames = [rif]
        for _ in range(tmax + 1):
            self.frames.append(step(self.frames[-1]))
        self.moduli = []
        self._foglie(kfoglia, pmax)
        self._superiori(kextra, pmax)
        for m in self.moduli:
            m['consumatori'] = self._consumatori(m)
            m['D'] = self._scadenza(m) if m['consumatori'] else None
            m['p_eff'] = self._periodo_efficace(m)

    # ---- scoperta -------------------------------------------------------------------------
    def _usati(self):
        return {g for m in self.moduli for g in m['S']}

    def _foglie(self, k, pmax):
        for n in range(2, k + 1):
            for S in combinations(range(len(self.oggetti)), n):
                if self._usati() & set(S):
                    continue
                r = periodico(reduce(or_, (self.oggetti[i] for i in S)), 150, pmax)
                if r is None:
                    continue
                tau, p, prod = r
                if self.frames[tau] & prod != prod:
                    continue
                self.moduli.append({'S': S, 'figli': [], 'extra': (), 'tau': tau, 'p': p,
                                    'prod': prod, 'padre': None, 'residuo': False})

    def _superiori(self, kextra, pmax):
        trovato = True
        while trovato:
            trovato = False
            radici = [m for m in self.moduli if m['padre'] is None]
            liberi = [i for i in range(len(self.oggetti)) if i not in self._usati()]
            candidati = [list(c) for n in (1, 2) for c in combinations(radici, n)]
            for figli in candidati:
                for n in range(1, min(kextra, len(liberi)) + 1):
                    for E in combinations(liberi, n):
                        S = tuple(sorted({g for f in figli for g in f['S']} | set(E)))
                        r = self._periodico_veloce(S, pmax)
                        if r is None:
                            continue
                        tau, p, prod = r
                        if tau <= max(f['tau'] for f in figli):
                            continue
                        if prod == reduce(or_, (evolve(f['prod'], tau - f['tau']) for f in figli)):
                            continue  # gli extra non trasformano nulla
                        if self.frames[tau] & prod != prod:
                            continue
                        m = {'S': S, 'figli': figli, 'extra': E, 'tau': tau, 'p': p, 'prod': prod,
                             'padre': None, 'residuo': True}
                        for f in figli:
                            f['padre'] = m
                        self.moduli.append(m)
                        trovato = True
                        break
                    if trovato:
                        break
                if trovato:
                    break

    def _periodico_veloce(self, S, pmax):
        """Filtro economico (residuo periodico alla fine), poi verifica completa."""
        b = reduce(or_, (self.oggetti[i] for i in S))
        coda = []
        for t in range(self.tmax + 1):
            if t >= self.tmax - pmax:
                coda.append(b)
            b = step(b)
        fine = senza_glider(coda[-1])
        if fine == 0 or not any(senza_glider(coda[-1 - p]) == fine for p in range(1, pmax + 1)):
            return None
        return periodico_residuo(reduce(or_, (self.oggetti[i] for i in S)), self.tmax, pmax)

    def _consumatori(self, m):
        return [i for i in range(len(self.oggetti)) if i not in m['S']]

    def _resto(self, S):
        altri = [o for i, o in enumerate(self.oggetti) if i not in S]
        return reduce(or_, altri) if altri else 0

    def _scadenza(self, m):
        g, D = self._resto(m['S']), None
        for T in range(self.tmax + 1):
            if T >= m['tau']:
                if not self.esito(g | evolve(m['prod'], T - m['tau']), T):
                    break
                D = T
            g = step(g)
        return D

    def _periodo_efficace(self, m):
        p = m['p']
        if p == 1:
            return 1
        resto = evolve(self._resto(m['S']), m['tau'])
        for q in range(1, p):
            if p % q == 0 and self.esito(resto | evolve(m['prod'], q), m['tau']):
                return q
        return p

    # ---- previsione -----------------------------------------------------------------------
    def predici(self, scarti, cantiere=None):
        cantiere = self.cantiere if cantiere is None else cantiere
        scarti = {i: d for i, d in scarti.items() if d}
        usati = self._usati()
        if any(i not in usati for i in scarti):
            return False, 'glider fuori dai moduli ritardato'
        stato = {}
        for m in self.moduli:  # ordine di scoperta: i figli precedono i padri
            if not m['figli']:
                if not any(i in scarti for i in m['S']):
                    stato[id(m)] = (m['tau'], 0)
                else:
                    sub = reduce(or_, (sposta(self.oggetti[i], scarti.get(i, 0)) for i in m['S']))
                    r = periodico(sub, 150, m['p'])
                    if r is None or r[1] != m['p']:
                        return False, f"modulo {m['S']}: nessun oggetto dello stesso periodo"
                    t0, p, st = r
                    fase = next((q for q in range(p) if st == evolve(m['prod'], q)), None)
                    if fase is None:
                        return False, f"modulo {m['S']}: altro oggetto o altra posizione"
                    stato[id(m)] = (t0, (t0 - m['tau'] - fase) % p)
            else:
                ritardi = {-scarti.get(i, 0) for i in m['extra']}
                if len(ritardi) > 1:
                    return False, f"modulo {m['S']}: glider in moto con ritardi diversi"
                delta = ritardi.pop()
                for f in m['figli']:
                    tf, sf = stato[id(f)]
                    if (sf - delta) % f['p_eff']:
                        return False, f"figlio {f['S']}: fase relativa non multipla di {f['p_eff']}"
                    if f['D'] is None or tf > f['D'] + delta + MARGINE:
                        return False, f"figlio {f['S']}: pronto dopo la scadenza"
                stato[id(m)] = (m['tau'] + delta, delta % m['p'])
            if cantiere == 'esatta' and any(i in scarti for i in m['S']):
                if self._cantiere_toccato(m, scarti, stato[id(m)][0]):
                    return False, f"modulo {m['S']}: cantiere raggiunto prima della formazione"
        for m in self.moduli:
            if m['padre'] is not None:
                continue
            t, s = stato[id(m)]
            if s % m['p_eff']:
                return False, f"radice {m['S']}: sfasata rispetto al resto"
            if m['D'] is not None and t > m['D'] + MARGINE:
                return False, f"radice {m['S']}: pronta dopo la scadenza"
        return True, 'assorbito dai livelli'

    def _cantiere_toccato(self, m, scarti, t_formazione):
        c = reduce(or_, (sposta(self.oggetti[i], scarti.get(i, 0)) for i in m['S']))
        r = reduce(or_, (sposta(o, scarti.get(i, 0)) for i, o in enumerate(self.oggetti)
                         if i not in m['S']), 0)
        for _ in range(t_formazione):
            if (c & r) or step(c | r) != step(c) | step(r):
                return True
            c, r = step(c), step(r)
        return False

    def descrivi(self):
        righe = []
        for m in self.moduli:
            c = np.argwhere(array(m['prod']))
            livello, f = 1, m
            while f['figli']:
                livello += 1
                f = f['figli'][0]
            righe.append(
                f"livello {livello} modulo {m['S']}" +
                (f" = figli {[f['S'] for f in m['figli']]} + extra {m['extra']}" if m['figli'] else '') +
                f": prodotto di {len(c)} celle, periodo {m['p']} (efficace {m['p_eff']}), formato a "
                f"t={m['tau']}, scadenza D={m['D']}" + ('' if m['padre'] else ' [radice]'))
        return '\n'.join(righe) or 'nessun modulo'
