"""Tabella in tempo reale nel terminale, senza dipendenze esterne.

Non tocca il calcolo: ridisegna al massimo ogni `intervallo` secondi. Se l'uscita non e' un
terminale (file, pipe, CI) oppure con LIVE=0 nell'ambiente, stampa solo la tabella finale.
"""
import os
import sys
import time


class Tabella:
    def __init__(self, titolo, colonne, intervallo=0.2, attiva=None):
        self.titolo = titolo
        self.colonne = list(colonne)
        self.righe = {}
        self.stato_testo = ''
        if attiva is None:
            attiva = sys.stdout.isatty() and os.environ.get('LIVE', '1') != '0'
        self.attiva = attiva
        self.intervallo = intervallo
        self.ultimo = 0.0
        self.linee = 0
        self.inizio = time.monotonic()

    def riga(self, chiave, **valori):
        self.righe.setdefault(chiave, {}).update(valori)
        self._forse()

    def somma(self, chiave, campo, n=1):
        r = self.righe.setdefault(chiave, {})
        r[campo] = r.get(campo, 0) + n
        self._forse()

    def stato(self, testo):
        self.stato_testo = testo
        self._forse()

    def testo(self):
        celle = [[self._fmt(self.righe[k].get(c, '')) for c in self.colonne] for k in self.righe]
        larg = [max([len(c)] + [len(r[i]) for r in celle]) for i, c in enumerate(self.colonne)]
        sep = '+'.join('-' * (w + 2) for w in larg)
        out = [self.titolo,
               ' | '.join(c.ljust(w) for c, w in zip(self.colonne, larg)),
               sep]
        out += [' | '.join(v.rjust(w) if i else v.ljust(w) for i, (v, w) in enumerate(zip(r, larg)))
                for r in celle]
        trascorsi = time.monotonic() - self.inizio
        out.append(f'{self.stato_testo}  [{trascorsi:.1f} s]' if self.stato_testo else f'[{trascorsi:.1f} s]')
        return '\n'.join(out)

    @staticmethod
    def _fmt(v):
        return f'{v:.3f}' if isinstance(v, float) else str(v)

    def _forse(self):
        if not self.attiva:
            return
        ora = time.monotonic()
        if ora - self.ultimo >= self.intervallo:
            self.ultimo = ora
            self._disegna()

    def _disegna(self):
        t = self.testo()
        if self.linee:
            sys.stdout.write(f'\x1b[{self.linee}F\x1b[J')
        sys.stdout.write(t + '\n')
        sys.stdout.flush()
        self.linee = t.count('\n') + 1

    def chiudi(self):
        if self.attiva:
            self._disegna()
        else:
            print(self.testo(), flush=True)
        self.linee = 0
