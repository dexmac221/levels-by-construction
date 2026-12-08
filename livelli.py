"""Livelli di organizzazione in una sintesi a glider.

Micro: i glider (posizione, fase, tempo di partenza).
Meso:  i moduli, cioe' sottoinsiemi minimi di glider che da soli diventano un oggetto periodico
       (periodo p) presente nella traiettoria di riferimento nello stesso istante e nella stessa fase.
Macro: l'esito della costruzione, dato da una funzione esito(griglia, t0) -> bool.

Ipotesi: un ritardo viene assorbito quando passa per un oggetto la cui dinamica cancella
l'informazione sul momento di nascita. Un oggetto fermo (p=1) accetta qualsiasi ritardo, un
oscillatore di periodo p solo spostamenti di fase multipli del periodo efficace, un glider nessuno.
Il tutto vale entro la scadenza entro cui il prodotto deve esistere.

Il predittore usa SOLO:
  1. la traiettoria di riferimento;
  2. interventi diretti sul livello meso (inserire il prodotto gia' formato al tempo T, o con la
     fase spostata) per misurare scadenza D e periodo efficace;
  3. simulazioni dei soli glider di un modulo, in isolamento.
Non simula mai la ricetta perturbata completa: quella serve solo per verificare la previsione.
"""
from functools import lru_cache, reduce
from itertools import combinations
from operator import or_
import numpy as np
from gosper_experiment import END, MASK, SIDE, step, array, reference_detector

# Margine fra formazione completa del prodotto e scadenza misurata per inserimento.
# Calibrato A POSTERIORI sulla ricetta da 10 (limiti osservati -60 e -65), poi congelato:
# su ogni altra ricetta e' una previsione, non un parametro libero.
MARGINE = 2


def evolve(b, n):
    for _ in range(n):
        b = step(b)
    return b


@lru_cache(maxsize=None)
def _fasi(obj):
    fasi = [obj]
    for _ in range(4):
        fasi.append(step(fasi[-1]))
    delta = np.argwhere(array(fasi[4])).min(0) - np.argwhere(array(obj)).min(0)
    return tuple(fasi[:4]), int(delta[0] * SIDE + delta[1])


def sposta(obj, d):
    """Glider collocato a t=0 dove sarebbe al tempo d del suo moto libero (d<0: arriva piu' tardi).
    Stessa convenzione di segnale.make_generator."""
    if d == 0:
        return obj
    fasi, passo = _fasi(obj)
    off = (d // 4) * passo
    b = fasi[d % 4]
    return b << off if off >= 0 else b >> -off


def dilata(b):
    """Celle a distanza di Chebyshev <= 1. Due configurazioni le cui dilatazioni non si toccano
    non possono influenzarsi nel passo successivo (nessuna cella ha vicini in entrambe)."""
    d = b | (b << 1) | (b >> 1)
    return (d | (d << SIDE) | (d >> SIDE)) & MASK


def periodico(b, tmax=150, pmax=30):
    """Primo istante t0 da cui l'evoluzione isolata e' periodica: (t0, periodo, stato a t0)."""
    storia = {}
    for t in range(tmax + 1):
        if b == 0:
            return None
        if b in storia:
            t0 = storia[b]
            return (t0, t - t0, b) if t - t0 <= pmax else None
        storia[b] = t
        b = step(b)
    return None


def esito_gun(riferimento, fine=END):
    """Esito = nucleo canonico della Gosper gun per almeno 91 istanti consecutivi fino a `fine`."""
    mask, fasi = reference_detector(riferimento)

    def esito(b, t0=0):
        prev, serie = -2, 0
        for t in range(t0, fine + 1):
            f = fasi.get(b & mask, -1)
            if f < 0:
                serie = 0
            elif f == (prev + 1) % 30:
                serie += 1
            else:
                serie = 1
            prev = f
            if t < fine:
                b = step(b)
        return serie >= 91
    return esito


def esito_stato_finale(riferimento, fine):
    """Esito = griglia identica al riferimento all'istante `fine` (per ricette senza glider in fuga)."""
    bersaglio = evolve(riferimento, fine)

    def esito(b, t0=0):
        return evolve(b, fine - t0) == bersaglio
    return esito


class Livelli:
    """impronta=False: versione 1 (solo prodotto, fase e scadenza per inserimento).
    impronta='geometrica' (o True): versione 2, aggiunta dopo gli errori sulla prima ricetta col
      blinker: finche' il prodotto non e' formato, il 'cantiere' del modulo (la sua evoluzione isolata)
      non deve avvicinarsi a meno di 3 celle dall'evoluzione isolata del resto. Prudente.
    impronta='esatta': versione 3, aggiunta dopo i falsi negativi della 2: cantiere e resto, evoluti
      separatamente, non devono interagire prima della formazione (l'evoluzione dell'unione coincide
      con l'unione delle evoluzioni). Sempre un confronto fra sottosistemi isolati."""

    def __init__(self, oggetti, esito, tmax=150, kmax=4, pmax=30, impronta='esatta'):
        self.oggetti = list(oggetti)
        self.esito = esito
        self.tmax = tmax
        self.impronta = 'geometrica' if impronta is True else impronta
        rif = reduce(or_, self.oggetti)
        self.frames = [rif]
        for _ in range(tmax + 1):
            self.frames.append(step(self.frames[-1]))
        self.moduli = self._trova(kmax, pmax)
        for m in self.moduli:
            m['D'] = self._scadenza(m)
            m['p_eff'] = self._periodo_efficace(m)
        self.consumatori = self._consumatori()

    def _resto(self, S):
        altri = [o for i, o in enumerate(self.oggetti) if i not in S]
        return reduce(or_, altri) if altri else 0

    def _trova(self, kmax, pmax):
        moduli, usati = [], set()
        for k in range(2, kmax + 1):
            for S in combinations(range(len(self.oggetti)), k):
                if usati & set(S):
                    continue  # moduli minimali e disgiunti
                r = periodico(reduce(or_, (self.oggetti[i] for i in S)), self.tmax, pmax)
                if r is None:
                    continue
                tau, p, prod = r
                if self.frames[tau] & prod != prod:
                    continue  # il prodotto deve comparire nel riferimento, stessa fase e posizione
                moduli.append({'S': S, 'tau': tau, 'p': p, 'prod': prod})
                usati |= set(S)
        return moduli

    def _scadenza(self, m):
        """Ultimo T per cui inserire il prodotto (fase coerente) al tempo T da' ancora l'esito."""
        g, D = self._resto(m['S']), None
        for T in range(self.tmax + 1):
            if T >= m['tau']:
                if not self.esito(g | evolve(m['prod'], T - m['tau']), T):
                    break
                D = T
            g = step(g)
        return D

    def _periodo_efficace(self, m):
        """Piu' piccolo spostamento di fase q (divisore di p) che, inserito a tau, non cambia l'esito."""
        p = m['p']
        if p == 1 or m['D'] is None:
            return p
        resto = evolve(self._resto(m['S']), m['tau'])
        for q in range(1, p):
            if p % q == 0 and self.esito(resto | evolve(m['prod'], q), m['tau']):
                return q
        return p

    def _consumatori(self):
        """Glider fuori dai moduli che (a) non toccano i glider del modulo prima che il prodotto sia
        formato e (b) insieme al modulo formano un sottosistema chiuso: la sua evoluzione isolata,
        sovrapposta a quella del resto, ricostruisce esattamente il riferimento. Il prodotto finale del
        sottosistema deve diventare periodico (periodo p_fin) senza glider in fuga."""
        in_modulo = {i for m in self.moduli for i in m['S']}
        out = {}
        for g in range(len(self.oggetti)):
            if g in in_modulo:
                continue
            for k, m in enumerate(self.moduli):
                S = set(m['S']) | {g}
                sub, membri, resto = (reduce(or_, (self.oggetti[i] for i in S)),
                                      reduce(or_, (self.oggetti[i] for i in m['S'])),
                                      self._resto(S))
                libero, ok = self.oggetti[g], True
                for t in range(self.tmax + 1):
                    if sub | resto != self.frames[t] or (t <= m['tau'] and sub != membri | libero):
                        ok = False
                        break
                    sub, membri, resto, libero = step(sub), step(membri), step(resto), step(libero)
                if not ok:
                    continue
                fin = periodico(reduce(or_, (self.oggetti[i] for i in S)), 4 * self.tmax, 30)
                if fin is not None:
                    out[g] = (k, fin[1])
                    break
        return out

    def predici(self, scarti):
        """scarti: {indice glider: d} con d<0 = ritardo. Restituisce (previsione, motivo)."""
        scarti = {i: d for i, d in scarti.items() if d != 0}
        in_modulo = {i: k for k, m in enumerate(self.moduli) for i in m['S']}
        for i in scarti:
            if i not in in_modulo and i not in self.consumatori:
                return False, 'glider senza intermedio persistente'
        for k, m in enumerate(self.moduli):
            cons = [g for g, (kk, _) in self.consumatori.items() if kk == k]
            assert len(cons) <= 1, 'un solo consumatore per modulo in questa versione'
            r_c = -scarti.get(cons[0], 0) if cons else 0
            toccato = r_c != 0 or any(i in scarti for i in m['S'])
            if not toccato:
                continue
            if m['D'] is None:
                return False, 'modulo senza scadenza misurabile'
            if any(i in scarti for i in m['S']):
                sub = reduce(or_, (sposta(self.oggetti[i], scarti.get(i, 0)) for i in m['S']))
                r = periodico(sub, self.tmax, m['p'])
                if r is None or r[1] != m['p']:
                    return False, 'il modulo non forma un oggetto dello stesso periodo'
                t0, p, stato = r
                fase = next((q for q in range(p) if stato == evolve(m['prod'], q)), None)
                if fase is None:
                    return False, 'il modulo forma un altro oggetto o in altra posizione'
                ritardo_fase = (t0 - m['tau'] - fase) % p
            else:
                t0, ritardo_fase = m['tau'], 0
            if self.impronta:
                cantiere = reduce(or_, (sposta(self.oggetti[i], scarti.get(i, 0)) for i in m['S']))
                resto = reduce(or_, (sposta(o, scarti.get(i, 0)) for i, o in enumerate(self.oggetti)
                                     if i not in m['S']), 0)
                for _ in range(t0):
                    if self.impronta == 'geometrica':
                        conflitto = dilata(cantiere) & dilata(resto)
                    else:
                        conflitto = (cantiere & resto) or step(cantiere | resto) != step(cantiere) | step(resto)
                    if conflitto:
                        return False, 'cantiere del modulo raggiunto da altri prima della formazione'
                    cantiere, resto = step(cantiere), step(resto)
            if (r_c - ritardo_fase) % m['p_eff']:
                return False, 'fase relativa non multipla del periodo efficace'
            if t0 > m['D'] + r_c + MARGINE:
                return False, 'prodotto pronto dopo la scadenza'
            if cons and r_c % self.consumatori[cons[0]][1]:
                return False, 'prodotto finale sfasato'
        return True, 'assorbito dal livello meso'

    def descrivi(self):
        righe = []
        for m in self.moduli:
            c = np.argwhere(array(m['prod']))
            righe.append(f"modulo {m['S']}: oggetto di {len(c)} celle a {c.min(0).tolist()}, periodo {m['p']} "
                         f"(efficace {m['p_eff']}), formato a t={m['tau']}, scadenza per inserimento D={m['D']}")
        for g, (k, pf) in self.consumatori.items():
            righe.append(f"glider {g}: consumatore terminale del modulo {self.moduli[k]['S']}, "
                         f"prodotto finale di periodo {pf}")
        if not self.moduli:
            righe.append('nessun modulo: nessun intermedio persistente separabile')
        return '\n'.join(righe)
