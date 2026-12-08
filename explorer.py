#!/usr/bin/env python3
"""Interactive explorer for "Levels by Construction" (Conway's Game of Life).

Change when each glider of a Gosper-gun synthesis arrives, read what the level predictor
expects, then run the simulation and compare. The explorer calls the paper's own engine
(gosper_experiment.py) and predictor (livelli.py), so what it shows is what the paper reports.

    pip install -r requirements.txt -r requirements-gui.txt
    python explorer.py                       # press H for help

A positive delay means that the glider arrives later. The paper's shift d is minus the delay.

Command-line options (useful for screenshots and scripted demos):
    --synthesis ten|eight   --preset NAME   --delays 0:60,1:60   --time T   --select 0,1
    --zoom 0|1|2   --no-help   --help-overlay   --screenshot FILE.png
"""
import argparse
import os
import random
import sys
import time
from functools import reduce
from operator import or_
from pathlib import Path

import numpy as np

try:
    import pygame
except ImportError:
    sys.exit('The explorer needs pygame:  pip install pygame-ce   (or: pip install pygame)')

from gosper_experiment import END, SIDE, SOURCES, array, reference_detector, step, variations
from livelli import MARGINE, Livelli, esito_gun, evolve, periodico, sposta

# ------------------------------------------------------------------------------------- model

GUN_STREAK = 91                 # esito_gun: canonical core for >= 91 consecutive generations up to END
DELAY_MIN, DELAY_MAX = -40, 160
TITLES = {'ten': '10-glider synthesis', 'eight': '8-glider synthesis'}
REASONS = {
    'assorbito dal livello meso': 'every delay is absorbed by a module',
    'glider senza intermedio persistente': 'a delayed glider belongs to no module',
    'modulo senza scadenza misurabile': 'a module has no measurable deadline',
    'il modulo non forma un oggetto dello stesso periodo': 'the delayed module does not build the same object',
    'il modulo forma un altro oggetto o in altra posizione': 'the delayed module builds another object, or elsewhere',
    'cantiere del modulo raggiunto da altri prima della formazione':
        'other gliders reach the construction site before the product forms',
    'fase relativa non multipla del periodo efficace': 'relative phase is not a multiple of the effective period',
    'prodotto pronto dopo la scadenza': 'the product is ready after its deadline',
    'prodotto finale sfasato': 'the final product is out of phase',
}


def run(board, until=END):
    frames = [board]
    for _ in range(until):
        frames.append(step(frames[-1]))
    return frames


def streaks(frames, mask, phases):
    """Consecutive generations in which the gun core is seen in successive phases (as in esito_gun)."""
    out, prev, s = [], -2, 0
    for f in frames:
        ph = phases.get(f & mask, -1)
        if ph < 0:
            s = 0
        elif ph == (prev + 1) % 30:
            s += 1
        else:
            s = 1
        prev = ph
        out.append(s)
    return out


def bbox(b):
    c = np.argwhere(array(b))
    return c.min(0), c.max(0)


class Recipe:
    """One synthesis: its gliders, the modules found by the predictor and the reference run."""

    def __init__(self, name):
        self.name = name
        self.rif, self.objs = next(variations(SOURCES[name], True))
        self.n = len(self.objs)
        self.levels = Livelli(self.objs, esito_gun(self.rif))
        self.modules = self.levels.moduli
        self.module_of = {i: k for k, m in enumerate(self.modules) for i in m['S']}
        self.mask, self.phases = reference_detector(self.rif)
        self.ref = run(self.rif)
        self.ref_streak = streaks(self.ref, self.mask, self.phases)
        self.heading = []                       # one diagonal cell every 4 generations
        for o in self.objs:
            a, _ = bbox(o)
            b, _ = bbox(evolve(o, 4))
            self.heading.append((int(b[0] - a[0]), int(b[1] - a[1])))
        lo = np.min([bbox(f)[0] for f in self.ref], 0)
        hi = np.max([bbox(f)[1] for f in self.ref], 0)
        self.center = ((lo + hi) // 2).tolist()
        self.core_box = bbox(self.mask)
        self._cells = {}

    def cells(self, i, delay):
        key = (i, delay)
        if key not in self._cells:
            self._cells[key] = np.argwhere(array(sposta(self.objs[i], -delay)))
        return self._cells[key]

    def board(self, delays):
        return reduce(or_, (sposta(o, -delays[i]) for i, o in enumerate(self.objs)))

    def predict(self, delays):
        """Both predictor versions of the paper: v1 (Table 1) and v3 (construction-site check)."""
        shifts = {i: -r for i, r in enumerate(delays) if r}
        out = {}
        for tag, footprint in (('v1', False), ('v3', 'esatta')):
            self.levels.impronta = footprint
            ok, why = self.levels.predici(shifts)
            out[tag] = (ok, 'no delay: the reference synthesis' if not shifts else REASONS.get(why, why))
        self.levels.impronta = 'esatta'
        return out

    def formation(self, k, delays):
        """When module k, simulated alone with these delays, settles into its product (None: never)."""
        m = self.modules[k]
        if not any(delays[i] for i in m['S']):
            return m['tau']
        sub = reduce(or_, (sposta(self.objs[i], -delays[i]) for i in m['S']))
        r = periodico(sub, self.levels.tmax, m['p'])
        if r is None or r[1] != m['p'] or not any(r[2] == evolve(m['prod'], q) for q in range(m['p'])):
            return None
        return r[0]

    def product_name(self, k):
        m = self.modules[k]
        return 'block' if m['p'] == 1 and m['prod'].bit_count() == 4 else f"p{m['p']} object"


class Trial:
    """A configuration of delays: full simulation (for checking only) and the predictions."""

    def __init__(self, recipe, delays):
        self.delays = tuple(delays)
        board = recipe.board(delays)
        self.valid = board.bit_count() == 5 * recipe.n
        self.frames = run(board)
        self.streak = streaks(self.frames, recipe.mask, recipe.phases)
        self.diff = [(f ^ r).bit_count() for f, r in zip(self.frames, recipe.ref)]
        self.gun = self.streak[END] >= GUN_STREAK
        self.onset = END - self.streak[END] + 1 if self.gun else None
        nonzero = [t for t, d in enumerate(self.diff) if d]
        self.same_from = None if self.diff[END] else (nonzero[-1] + 1 if nonzero else 0)
        self.prediction = recipe.predict(delays) if self.valid else None
        self.formed = [recipe.formation(k, delays) for k in range(len(recipe.modules))]
        self.labels = np.zeros((SIDE, SIDE), np.int16)
        for i in range(recipe.n):
            c = recipe.cells(i, delays[i])
            self.labels[c[:, 0], c[:, 1]] = i + 1


PRESETS = [
    ('Reference', 'ten', {},
     'The published 10-glider synthesis. Two pairs of gliders build a block each (modules A and B); '
     'the queen bees then turn the blocks into a Gosper gun.'),
    ('Blocks +60', 'ten', {0: 60, 1: 60},
     'Module A arrives 60 generations late. A block is a still life: once built it keeps no record '
     'of when it was built, so the delay is absorbed. The construction-site check (v3) vetoes it '
     'wrongly, as the paper reports.'),
    ('Blocks +61', 'ten', {0: 61, 1: 61},
     'One generation more: the block forms after its deadline and the queen bee meets an empty space.'),
    ('Offset 20', 'ten', {1: 20},
     'Only glider 1 is 20 late. A different collision builds the same block in the same place; the '
     'predictor finds it by simulating the pair alone.'),
    ('Queen bee +30', 'ten', {2: 30, 3: 30, 4: 30},
     'The first queen bee is one gun period late. No module explains it and the predictor says no gun, '
     'yet two transients merge: the run equals the reference from generation 58 on.'),
    ('Glider 5 +1', 'ten', {5: 1},
     'Glider 5 belongs to no module: nothing persistent forms from it alone, so one generation is enough '
     'to break the gun.'),
    ('8 gliders +1', 'eight', {0: 1},
     'The 8-glider synthesis has no persistent intermediate. Every delay tested breaks it.'),
]

# ------------------------------------------------------------------------------------- view

W, H = 1280, 800
BOARD = pygame.Rect(16, 16, 768, 768)
PX = 800                                     # panel left edge
PW = W - PX - 16                             # panel width
ZOOMS = [(192, 4), (128, 6), (96, 8)]        # cells shown, pixels per cell
SPEEDS = [2, 5, 10, 20, 30, 60, 120]         # generations per second

BG = (12, 15, 21)
PANEL = (19, 23, 31)
PANEL_2 = (27, 33, 44)
PANEL_HI = (40, 49, 64)
BORDER = (46, 56, 72)
TEXT = (226, 231, 238)
MUTED = (132, 144, 162)
FAINT = (78, 88, 104)
ACCENT = (86, 204, 182)
ACCENT_DIM = (26, 64, 60)
MODULE = [(92, 178, 255), (198, 140, 255), (255, 186, 92)]
FREE = (228, 232, 240)
TRAIL = (120, 170, 210)
SELECT = (255, 208, 92)
GOOD = (98, 210, 130)
BAD = (240, 98, 98)
EXTRA = (255, 150, 66)
MISSING = (58, 92, 168)

HELP = [
    ('What you are looking at', None),
    ('Gliders collide and build a Gosper glider gun. In the 10-glider synthesis two pairs of gliders '
     'first build a block each. A block is a still life: once built, it keeps no record of when it was '
     'built. So a pair can arrive late, up to a deadline, and the gun still forms.', 'p'),
    ('The level predictor finds such modules by itself, measures their deadlines, and predicts the '
     'outcome of a delay from the modules alone, without running the full synthesis. Gliders outside '
     'every module have no persistent intermediate: delaying one of them breaks the gun. The 8-glider '
     'synthesis has no module at all.', 'p'),
    ('Delays are in generations; a positive delay means the glider arrives later. Moving a glider one '
     'cell back along its path delays it by 4 generations. The outcome is the paper\'s: a gun means that '
     'the gun core is recognized for at least 91 consecutive generations up to t = 240.', 'p'),
    ('Change the delays, read the prediction, then run to t = 240 and compare.', 'p'),
    ('Controls', None),
    ('Mouse|click a glider or its row to select it; drag a glider along its path to delay it', 'k'),
    ('|Shift-click adds to the selection; the wheel on a row changes that delay', 'k'),
    ('|click or drag on the timeline to move in time; the wheel on the board zooms', 'k'),
    ('↑ ↓|delay the selection by 1 generation (Shift: 10)      0  zero the selection', 'k'),
    ('Tab|next glider      M  select the whole module      R  reset all delays', 'k'),
    ('Space|run / pause      ← →  one generation      Home / End  t = 0 / outcome', 'k'),
    (', .|slower / faster (also [ ])      Z  zoom      D  colour the differences from the reference', 'k'),
    ('S|switch synthesis      X  export the configuration as RLE (Golly)      P  screenshot', 'k'),
    ('H|this help      Esc  close the help, then quit', 'k'),
]


def font(size, mono=False, bold=False):
    names = ('dejavusansmono,menlo,consolas,liberationmono' if mono else
             'dejavusans,notosans,helveticaneue,helvetica,segoeui,arial,liberationsans')
    return pygame.font.SysFont(names, size, bold=bold)


def to_rle(board, comments):
    a = array(board)
    ys, xs = np.nonzero(a)
    a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    body, pending = '', 0
    for k, row in enumerate(a):
        if k:
            pending += 1
        live = np.nonzero(row)[0]
        if not len(live):
            continue
        if pending:
            body += (str(pending) if pending > 1 else '') + '$'
            pending = 0
        row, i = row[:live[-1] + 1], 0
        while i < len(row):
            j = i
            while j < len(row) and row[j] == row[i]:
                j += 1
            body += (str(j - i) if j - i > 1 else '') + ('o' if row[i] else 'b')
            i = j
    body += '!'
    lines = [body[i:i + 70] for i in range(0, len(body), 70)]
    head = [f'#C {c}' for c in comments] + [f'x = {a.shape[1]}, y = {a.shape[0]}, rule = B3/S23']
    return '\n'.join(head + lines) + '\n'


class App:
    def __init__(self, args):
        if args.screenshot:
            os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
        pygame.init()
        flags = 0 if args.screenshot else pygame.SCALED | pygame.RESIZABLE
        self.screen = pygame.display.set_mode((W, H), flags)
        pygame.display.set_caption('Levels by Construction — explorer')
        self.f_title = font(22, bold=True)
        self.f_big = font(26, bold=True)
        self.f_body = font(15)
        self.f_bold = font(15, bold=True)
        self.f_small = font(13)
        self.f_tiny = font(11)
        self.f_mono = font(13, mono=True)
        self.cache = {}
        self.screen.fill(BG)
        self.text('Finding modules and deadlines…', (W // 2, H // 2), self.f_body, MUTED, 'center')
        pygame.display.flip()

        self.recipes = {name: Recipe(name) for name in ('ten', 'eight')}
        self.delays = {name: [0] * r.n for name, r in self.recipes.items()}
        self.name = args.synthesis
        self.sel = {0}
        self.trials = {}
        self.t, self.playing, self.speed = 0.0, False, 3
        self.zoom, self.diff_mode = args.zoom, True
        self.show_help = args.help_overlay or not (args.no_help or args.screenshot)
        self.seen, self.scored, self.score = {}, set(), [0, 0, 0]
        self.note, self.flash = None, None
        self.drag = self.scrub = None
        self.rng = random.Random()
        self.hits, self.rows = [], []
        self.gaps = {}
        self.mouse = (0, 0)
        self.timeline = pygame.Rect(0, 0, 0, 0)

        if args.preset:
            match = [p for p in PRESETS if p[0].lower().replace(' ', '') == args.preset.lower().replace(' ', '')]
            if not match:
                sys.exit('unknown preset; choose from: ' + ', '.join(p[0] for p in PRESETS))
            self.apply_preset(match[0])
        if args.delays:
            d = [0] * self.recipe.n
            for part in args.delays.split(','):
                i, r = part.split(':')
                d[int(i)] = int(r)
            self.set_delays(d)
        if args.select:
            self.sel = {int(i) for i in args.select.split(',')}
        if args.time:
            self.seek(args.time)

    # ------------------------------------------------------------------ state
    @property
    def recipe(self):
        return self.recipes[self.name]

    @property
    def key(self):
        return self.name, tuple(self.delays[self.name])

    @property
    def trial(self):
        k = self.key
        if k not in self.trials:
            if len(self.trials) > 400:
                self.trials.clear()
            self.trials[k] = Trial(self.recipe, self.delays[self.name])
        return self.trials[k]

    @property
    def ti(self):
        return int(self.t)

    @property
    def revealed(self):
        return self.seen.get(self.key, 0) >= END

    def set_delays(self, delays, note=None):
        delays = [max(DELAY_MIN, min(DELAY_MAX, int(r))) for r in delays]
        if delays != self.delays[self.name]:
            self.delays[self.name] = delays
            self.t, self.playing = 0.0, False
        self.note = note

    def bump(self, dv):
        d = list(self.delays[self.name])
        for i in self.sel:
            d[i] += dv
        self.set_delays(d)

    def switch(self, name):
        if name != self.name:
            self.name = name
            self.sel = {0}
            self.t, self.playing, self.note = 0.0, False, None

    def apply_preset(self, preset):
        label, name, delays, note = preset
        self.switch(name)
        d = [0] * self.recipe.n
        for i, r in delays.items():
            d[i] = r
        self.set_delays(d, note)
        self.t, self.playing = 0.0, False
        self.sel = set(delays) or {0}

    def random_preset(self):
        R = self.recipe
        for _ in range(50):
            d = [0] * R.n
            kind = self.rng.choice(['module', 'module', 'single', 'pair', 'group'])
            if kind == 'module' and R.modules:
                r = self.rng.randint(1, 80)
                for i in self.rng.choice(R.modules)['S']:
                    d[i] = r
            elif kind == 'single':
                d[self.rng.randrange(R.n)] = self.rng.choice([self.rng.randint(1, 40), self.rng.randint(-8, -1)])
            elif kind == 'pair':
                for i in self.rng.sample(range(R.n), 2):
                    d[i] = self.rng.randint(0, 40)
            else:
                r = self.rng.choice([30, 60, self.rng.randint(1, 60)])
                for i in self.rng.sample(range(R.n), 3):
                    d[i] = r
            if any(d) and R.board(d).bit_count() == 5 * R.n:
                self.set_delays(d, 'A random configuration. Read the prediction, then run it.')
                self.sel = {i for i, r in enumerate(d) if r} or {0}
                return

    def seek(self, t):
        self.t = float(max(0, min(END, t)))
        self.playing = False
        self.reached()

    def reached(self):
        k = self.key
        self.seen[k] = max(self.seen.get(k, 0), self.ti)
        tr = self.trial
        if self.seen[k] >= END and k not in self.scored and tr.valid and any(k[1]):
            self.scored.add(k)
            self.score[0] += 1
            self.score[1] += tr.prediction['v1'][0] == tr.gun
            self.score[2] += tr.prediction['v3'][0] == tr.gun

    def say(self, msg):
        self.flash = (msg, time.time() + 3.5)

    # ------------------------------------------------------------------ coordinates
    def view(self):
        n, px = ZOOMS[self.zoom]
        cy, cx = self.recipe.center
        return (int(np.clip(cy - n // 2, 0, SIDE - n)), int(np.clip(cx - n // 2, 0, SIDE - n)), n, px)

    def to_screen(self, r, c):
        r0, c0, _, px = self.view()
        return BOARD.x + (c - c0) * px, BOARD.y + (r - r0) * px

    def to_cell(self, x, y):
        r0, c0, _, px = self.view()
        return r0 + (y - BOARD.y) / px, c0 + (x - BOARD.x) / px

    def glider_at(self, x, y):
        if not BOARD.collidepoint(x, y) or self.ti:
            return None
        r, c = self.to_cell(x, y)
        best, dist = None, 2.5
        for i in range(self.recipe.n):
            cells = self.recipe.cells(i, self.delays[self.name][i]) + 0.5
            d = np.abs(cells - (r, c)).max(1).min()
            if d < dist:
                best, dist = i, d
        return best

    # ------------------------------------------------------------------ events
    def handle(self, ev):
        shift = pygame.key.get_mods() & pygame.KMOD_SHIFT
        if ev.type == pygame.MOUSEMOTION:
            self.mouse = ev.pos
            if self.drag:
                self.drag_to(ev.pos)
            elif self.scrub:
                self.seek_x(ev.pos[0])
        elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            if self.show_help:
                self.show_help = False
                return
            for rect, action in reversed(self.hits):
                if rect.collidepoint(ev.pos):
                    action()
                    return
            if self.timeline.collidepoint(ev.pos):
                self.scrub = True
                self.seek_x(ev.pos[0])
                return
            i = self.glider_at(*ev.pos)
            if i is not None:
                if shift:
                    self.sel ^= {i}
                elif i not in self.sel:
                    self.sel = {i}
                moving = set(self.sel) if i in self.sel else {i}
                self.drag = dict(i=i, start=self.to_cell(*ev.pos), base=list(self.delays[self.name]), moving=moving)
                self.note = None
        elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
            self.drag = self.scrub = None
        elif ev.type == pygame.MOUSEWHEEL:
            step_ = ev.y * (10 if shift else 1)
            for rect, i in self.rows:
                if rect.collidepoint(self.mouse):
                    d = list(self.delays[self.name])
                    d[i] += step_
                    self.set_delays(d)
                    return
            if BOARD.collidepoint(self.mouse):
                self.zoom = int(np.clip(self.zoom + (1 if ev.y > 0 else -1), 0, len(ZOOMS) - 1))
        elif ev.type == pygame.KEYDOWN:
            self.key_down(ev.key, shift)

    def key_down(self, k, shift):
        if self.show_help:
            self.show_help = False
            if k in (pygame.K_ESCAPE, pygame.K_h):
                return
        if k in (pygame.K_ESCAPE, pygame.K_q):
            pygame.event.post(pygame.event.Event(pygame.QUIT))
        elif k == pygame.K_h:
            self.show_help = True
        elif k == pygame.K_SPACE:
            self.play()
        elif k == pygame.K_RIGHT:
            self.seek(self.ti + (10 if shift else 1))
        elif k == pygame.K_LEFT:
            self.seek(self.ti - (10 if shift else 1))
        elif k == pygame.K_HOME:
            self.seek(0)
        elif k == pygame.K_END:
            self.seek(END)
        elif k in (pygame.K_UP, pygame.K_PLUS, pygame.K_KP_PLUS, pygame.K_EQUALS):
            self.bump(10 if shift else 1)
        elif k in (pygame.K_DOWN, pygame.K_MINUS, pygame.K_KP_MINUS):
            self.bump(-10 if shift else -1)
        elif k == pygame.K_TAB:
            n = self.recipe.n
            i = max(self.sel) if self.sel else -1
            self.sel = {(i + (-1 if shift else 1)) % n}
            self.note = None
        elif k == pygame.K_m:
            i = min(self.sel) if self.sel else 0
            if i in self.recipe.module_of:
                self.sel = set(self.recipe.modules[self.recipe.module_of[i]]['S'])
            else:
                self.say(f'Glider {i} belongs to no module')
        elif k in (pygame.K_0, pygame.K_KP0):
            d = list(self.delays[self.name])
            for i in self.sel:
                d[i] = 0
            self.set_delays(d)
        elif k == pygame.K_r:
            self.set_delays([0] * self.recipe.n)
        elif k == pygame.K_s:
            self.switch('eight' if self.name == 'ten' else 'ten')
        elif k == pygame.K_d:
            self.diff_mode = not self.diff_mode
        elif k == pygame.K_z:
            self.zoom = (self.zoom + 1) % len(ZOOMS)
        elif k in (pygame.K_LEFTBRACKET, pygame.K_COMMA):
            self.faster(-1)
        elif k in (pygame.K_RIGHTBRACKET, pygame.K_PERIOD):
            self.faster(+1)
        elif k == pygame.K_x:
            self.export_rle()
        elif k == pygame.K_p:
            self.save_png()

    def faster(self, dv):
        self.speed = int(np.clip(self.speed + dv, 0, len(SPEEDS) - 1))

    def play(self):
        if self.ti >= END:
            self.t = 0.0
        self.playing = not self.playing

    def drag_to(self, pos):
        r, c = self.to_cell(*pos)
        r0, c0 = self.drag['start']
        hy, hx = self.recipe.heading[self.drag['i']]
        forward = ((r - r0) * hy + (c - c0) * hx) / 2       # diagonal cells along the path
        dv = -int(round(4 * forward))                         # one cell back = 4 generations later
        d = list(self.drag['base'])
        for j in self.drag['moving']:
            d[j] += dv
        self.set_delays(d)

    def seek_x(self, x):
        tl = self.timeline_plot
        self.seek(round((x - tl.x) / tl.w * END))

    def tick(self, dt):
        if self.flash and time.time() > self.flash[1]:
            self.flash = None
        if self.playing:
            self.t = min(END, self.t + SPEEDS[self.speed] * dt)
            self.reached()
            if self.ti >= END:
                self.playing = False

    # ------------------------------------------------------------------ output
    def describe(self):
        d = self.delays[self.name]
        moved = [f'g{i}{r:+d}' for i, r in enumerate(d) if r]
        return f"{self.name}_" + ('_'.join(moved) if moved else 'reference')

    def export_rle(self):
        Path('exports').mkdir(exist_ok=True)
        tr = self.trial
        path = Path('exports') / f'{self.describe()}.rle'
        d = self.delays[self.name]
        path.write_text(to_rle(self.recipe.board(d), [
            f'{TITLES[self.name]}, delays (generations, + = later): ' +
            (', '.join(f'glider {i}: {r:+d}' for i, r in enumerate(d) if r) or 'none'),
            f"Outcome at t = {END}: {'Gosper gun' if tr.gun else 'no gun'}",
            'Exported by explorer.py, Levels by Construction (Bailo)']))
        self.say(f'Saved {path}')

    def save_png(self, path=None):
        Path('exports').mkdir(exist_ok=True)
        path = path or Path('exports') / f'{self.describe()}_t{self.ti}.png'
        pygame.image.save(self.screen, str(path))
        self.say(f'Saved {path}')

    # ------------------------------------------------------------------ drawing helpers
    def text(self, s, pos, f, color=TEXT, anchor='topleft'):
        key = (s, id(f), color)
        surf = self.cache.get(key)
        if surf is None:
            if len(self.cache) > 3000:
                self.cache.clear()
            surf = self.cache[key] = f.render(s, True, color)
        r = surf.get_rect(**{anchor: pos})
        self.screen.blit(surf, r)
        return r

    def wrap(self, s, f, width):
        lines, cur = [], ''
        for word in s.split():
            trial = f'{cur} {word}'.strip()
            if f.size(trial)[0] <= width:
                cur = trial
            else:
                lines.append(cur)
                cur = word
        return lines + [cur] if cur else lines

    def button(self, rect, label, action, active=False, f=None, color=None):
        hover = rect.collidepoint(self.mouse)
        pygame.draw.rect(self.screen, ACCENT_DIM if active else PANEL_HI if hover else PANEL_2, rect,
                         border_radius=6)
        pygame.draw.rect(self.screen, ACCENT if active else BORDER, rect, 1, border_radius=6)
        self.text(label, rect.center, f or self.f_small, color or TEXT, 'center')
        self.hits.append((rect, action))

    def icon_button(self, rect, kind, action):
        hover = rect.collidepoint(self.mouse)
        pygame.draw.rect(self.screen, PANEL_HI if hover else PANEL_2, rect, border_radius=5)
        pygame.draw.rect(self.screen, BORDER, rect, 1, border_radius=5)
        cx, cy = rect.center
        col = TEXT
        if kind == 'play':
            pygame.draw.polygon(self.screen, col, [(cx - 4, cy - 5), (cx - 4, cy + 5), (cx + 5, cy)])
        elif kind == 'pause':
            pygame.draw.rect(self.screen, col, (cx - 5, cy - 5, 3, 10))
            pygame.draw.rect(self.screen, col, (cx + 2, cy - 5, 3, 10))
        elif kind == 'start':
            pygame.draw.rect(self.screen, col, (cx - 6, cy - 5, 2, 10))
            pygame.draw.polygon(self.screen, col, [(cx + 5, cy - 5), (cx + 5, cy + 5), (cx - 3, cy)])
        elif kind == 'end':
            pygame.draw.polygon(self.screen, col, [(cx - 5, cy - 5), (cx - 5, cy + 5), (cx + 3, cy)])
            pygame.draw.rect(self.screen, col, (cx + 4, cy - 5, 2, 10))
        elif kind in ('slower', 'faster'):
            pygame.draw.rect(self.screen, col, (cx - 4, cy - 1, 9, 2))
            if kind == 'faster':
                pygame.draw.rect(self.screen, col, (cx - 1, cy - 4, 2, 9))
        self.hits.append((rect, action))

    def card(self, y, h, title, right=None):
        r = pygame.Rect(PX, y, PW, h)
        pygame.draw.rect(self.screen, PANEL, r, border_radius=8)
        pygame.draw.rect(self.screen, BORDER, r, 1, border_radius=8)
        self.text(title, (PX + 12, y + 8), self.f_tiny, MUTED)
        if right:
            self.text(right, (PX + PW - 12, y + 8), self.f_tiny, MUTED, 'topright')
        return r

    def glider_color(self, i):
        k = self.recipe.module_of.get(i)
        return FREE if k is None else MODULE[k % len(MODULE)]

    # ------------------------------------------------------------------ board
    def gap_overlay(self, n, px):
        if (n, px) not in self.gaps:
            s = pygame.Surface((n * px, n * px), pygame.SRCALPHA)
            for k in range(n + 1):
                pygame.draw.line(s, (*BG, 255), (k * px, 0), (k * px, n * px))
                pygame.draw.line(s, (*BG, 255), (0, k * px), (n * px, k * px))
            self.gaps[(n, px)] = s
        return self.gaps[(n, px)]

    def draw_board(self):
        R, T, t = self.recipe, self.trial, self.ti
        r0, c0, n, px = self.view()
        sl = (slice(r0, r0 + n), slice(c0, c0 + n))
        rgb = np.empty((n, n, 3), np.float32)
        rgb[:] = BG
        if t == 0:
            lab = T.labels[sl]
            for i in range(R.n):
                rgb[lab == i + 1] = self.glider_color(i)
        else:
            heat = np.zeros((n, n), np.float32)
            for j, w in ((4, .08), (3, .14), (2, .24), (1, .40)):
                if t - j >= 0:
                    heat = np.maximum(heat, w * array(T.frames[t - j])[sl])
            rgb += heat[..., None] * (np.array(TRAIL, np.float32) - np.array(BG, np.float32))
            cur = array(T.frames[t])[sl].astype(bool)
            if self.diff_mode:
                ref = array(R.ref[t])[sl].astype(bool)
                rgb[cur & ref] = FREE
                rgb[cur & ~ref] = EXTRA
                rgb[~cur & ref] = MISSING
            else:
                rgb[cur] = FREE
        surf = pygame.surfarray.make_surface(rgb.astype(np.uint8).transpose(1, 0, 2))
        surf = pygame.transform.scale(surf, (n * px, n * px))
        surf.blit(self.gap_overlay(n, px), (0, 0))
        self.screen.blit(surf, BOARD.topleft)
        self.screen.set_clip(BOARD)

        # gun-core window: what the observer checks
        lo, hi = R.core_box
        x0, y0 = self.to_screen(lo[0], lo[1])
        x1, y1 = self.to_screen(hi[0] + 1, hi[1] + 1)
        on = T.streak[t] > 0
        pygame.draw.rect(self.screen, GOOD if on else FAINT, (x0, y0, x1 - x0, y1 - y0), 1, border_radius=4)
        self.text('gun core window' + (f' · core seen for {T.streak[t]} generations' if on else ''), (x0 + 2, y1 + 3),
                  self.f_tiny, GOOD if on else FAINT)

        # module products: where each block must be by its deadline
        for k, m in enumerate(R.modules):
            lo, hi = bbox(m['prod'])
            x0, y0 = self.to_screen(lo[0] - 1, lo[1] - 1)
            x1, y1 = self.to_screen(hi[0] + 2, hi[1] + 2)
            col = MODULE[k % len(MODULE)]
            pygame.draw.rect(self.screen, col, (x0, y0, x1 - x0, y1 - y0), 1, border_radius=3)
            self.text('ABCDE'[k], (x1 + 3, y0 - 2), self.f_tiny, col)

        if t == 0:
            d = self.delays[self.name]
            for i in range(R.n):
                cells = R.cells(i, d[i])
                lo, hi = cells.min(0), cells.max(0)
                x0, y0 = self.to_screen(lo[0], lo[1])
                x1, y1 = self.to_screen(hi[0] + 1, hi[1] + 1)
                col = self.glider_color(i)
                if d[i]:                       # rail back to the undelayed position
                    ref_c = R.cells(i, 0).mean(0) + 0.5
                    a = self.to_screen(*ref_c)
                    b = self.to_screen(*(cells.mean(0) + 0.5))
                    pygame.draw.line(self.screen, FAINT, a, b, 1)
                    pygame.draw.circle(self.screen, FAINT, a, 3, 1)
                hy, hx = R.heading[i]
                cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                tip = (cx + hx * px * 4.2, cy + hy * px * 4.2)
                pygame.draw.line(self.screen, col, (cx + hx * px * 2.2, cy + hy * px * 2.2), tip, 1)
                if i in self.sel:
                    pygame.draw.rect(self.screen, SELECT, (x0 - 4, y0 - 4, x1 - x0 + 8, y1 - y0 + 8), 2,
                                     border_radius=5)
                self.text(str(i), (x0 - 6, y0 - 6) if hx > 0 else (x1 + 6, y0 - 6), self.f_small,
                          SELECT if i in self.sel else col, 'topright' if hx > 0 else 'topleft')
        self.screen.set_clip(None)
        pygame.draw.rect(self.screen, BORDER, BOARD, 1)

        # overlay: generation counter and legend
        badge = pygame.Rect(BOARD.x + 10, BOARD.y + 10, 132, 40)
        s = pygame.Surface(badge.size, pygame.SRCALPHA)
        s.fill((*PANEL, 220))
        self.screen.blit(s, badge)
        self.text(f't = {t}', (badge.x + 10, badge.y + 6), self.f_big)
        if t == 0:
            legend = [(MODULE[0], 'module A'), (MODULE[1], 'module B'), (FREE, 'no module'),
                      (SELECT, 'selected')] if R.modules else [(FREE, 'glider'), (SELECT, 'selected')]
        elif self.diff_mode:
            legend = [(FREE, 'as in the reference run'), (EXTRA, 'only in this run'),
                      (MISSING, 'only in the reference run')]
        else:
            legend = [(FREE, 'live cell')]
        x = BOARD.x + 12
        y = BOARD.bottom - 24
        for col, label in legend:
            pygame.draw.rect(self.screen, col, (x, y + 3, 10, 10), border_radius=2)
            r = self.text(label, (x + 15, y), self.f_small, MUTED)
            x = r.right + 16
        self.text(f'zoom {"×1 ×1.5 ×2".split()[self.zoom]}  (Z)', (BOARD.right - 10, BOARD.bottom - 24),
                  self.f_small, FAINT, 'topright')

    # ------------------------------------------------------------------ panel
    def draw_panel(self):
        R, T = self.recipe, self.trial
        y = 14
        self.text('Levels by Construction', (PX, y), self.f_title)
        self.text('explorer', (PX + PW, y + 7), self.f_small, MUTED, 'topright')
        y += 34
        half = (PW - 8) // 2
        for j, name in enumerate(('ten', 'eight')):
            self.button(pygame.Rect(PX + j * (half + 8), y, half, 28), TITLES[name],
                        lambda nm=name: self.switch(nm), active=self.name == name, f=self.f_body)
        y += 36

        # gliders
        RH = 19
        c = self.card(y, 32 + RH * R.n, 'GLIDERS', 'DELAY (GENERATIONS, + = LATER)')
        self.rows = []
        d = self.delays[self.name]
        yy = y + 26
        for i in range(R.n):
            row = pygame.Rect(PX + 4, yy, PW - 8, RH)
            sel = i in self.sel
            if sel:
                pygame.draw.rect(self.screen, (52, 46, 26), row, border_radius=4)
            elif row.collidepoint(self.mouse):
                pygame.draw.rect(self.screen, PANEL_2, row, border_radius=4)
            self.rows.append((row, i))
            col = self.glider_color(i)
            pygame.draw.rect(self.screen, col, (PX + 12, yy + 5, 9, 9), border_radius=2)
            self.text(f'glider {i}', (PX + 28, yy + 1), self.f_body, SELECT if sel else TEXT)
            k = R.module_of.get(i)
            if k is None:
                info = 'no module'
                info_col = FAINT
            else:
                m = R.modules[k]
                mates = '+'.join(str(j) for j in m['S'])
                info = f"module {'ABCDE'[k]} ({mates}) → {R.product_name(k)}, D = {m['D']}"
                info_col = col
            self.text(info, (PX + 104, yy + 2), self.f_small, info_col)
            minus = pygame.Rect(PX + PW - 104, yy + 1, 22, 17)
            plus = pygame.Rect(PX + PW - 30, yy + 1, 22, 17)
            self.button(minus, '−', lambda i=i: self.nudge(i, -1))
            self.button(plus, '+', lambda i=i: self.nudge(i, +1))
            self.text(f'{d[i]:+d}' if d[i] else '0', (PX + PW - 56, yy + 1), self.f_bold,
                      SELECT if d[i] else MUTED, 'midtop')
            self.hits.append((pygame.Rect(row.x, row.y, minus.x - row.x - 4, row.h),
                              lambda i=i: self.pick(i)))
            yy += RH
        y = c.bottom + 8

        # prediction
        c = self.card(y, 92, 'PREDICTION · MADE BEFORE RUNNING, FROM THE MODULES ALONE')
        yy = y + 22
        if not T.valid:
            self.text('Invalid: two gliders overlap at t = 0.', (PX + 12, yy + 10), self.f_body, BAD)
        else:
            for tag, label in (('v1', 'Level predictor (v1)'), ('v3', 'With construction-site check (v3)')):
                ok, why = T.prediction[tag]
                self.text(label, (PX + 12, yy), self.f_body)
                r = self.text('GUN' if ok else 'NO GUN', (PX + PW - 12, yy), self.f_bold,
                              ACCENT if ok else EXTRA, 'topright')
                if self.revealed:
                    right = ok == T.gun
                    self.text('right' if right else 'wrong', (r.x - 10, yy + 1), self.f_small,
                              GOOD if right else BAD, 'topright')
                self.text(why, (PX + 12, yy + 18), self.f_small, MUTED)
                yy += 34
        y = c.bottom + 8

        # simulation
        c = self.card(y, 84, f'SIMULATION · OUTCOME OBSERVED AT t = {END}')
        bx = PX + PW - 10
        for kind, action in (('faster', lambda: self.faster(+1)), (None, None),
                             ('slower', lambda: self.faster(-1)), ('end', lambda: self.seek(END)),
                             ('pause' if self.playing else 'play', self.play), ('start', lambda: self.seek(0))):
            if kind is None:
                r = self.text(f'{SPEEDS[self.speed]} gen/s', (bx - 4, y + 7), self.f_tiny, MUTED, 'topright')
                bx = r.x - 6
                continue
            rect = pygame.Rect(bx - 24, y + 5, 24, 18)
            self.icon_button(rect, kind, action)
            bx = rect.x - 4
        yy = y + 28
        t = self.ti
        dt = T.diff[t]
        if dt:
            self.text(f'{dt} cells differ from the reference run', (PX + 12, yy), self.f_body, EXTRA)
        else:
            self.text('identical to the reference run' + (' at this generation' if t else ''),
                      (PX + 12, yy), self.f_body, GOOD if any(self.delays[self.name]) else MUTED)
        yy += 22
        if self.revealed:
            if T.gun:
                msg = f'Outcome: Gosper gun — core stable from t = {T.onset}'
            else:
                msg = 'Outcome: no gun at t = 240'
            self.text(msg, (PX + 12, yy), self.f_bold, GOOD if T.gun else BAD)
            yy += 19
            if T.same_from is not None and any(self.delays[self.name]):
                self.text(f'Identical to the reference from generation {T.same_from} on.', (PX + 12, yy),
                          self.f_small, MUTED)
            elif T.gun:
                self.text('A gun, but not cell for cell the reference run.', (PX + 12, yy), self.f_small, MUTED)
        else:
            self.text('Run to t = 240 to see the outcome (Space, or End to jump).', (PX + 12, yy),
                      self.f_body, MUTED)
        y = c.bottom + 8

        # timeline
        self.draw_timeline(y)
        y = self.timeline.bottom + 8

        # presets
        bw = (PW - 3 * 6) // 4
        items = PRESETS + [('Random', None, None, None)]
        for j, p in enumerate(items):
            rect = pygame.Rect(PX + (j % 4) * (bw + 6), y + (j // 4) * 31, bw, 26)
            act = (lambda p=p: self.apply_preset(p)) if p[1] else self.random_preset
            current = p[1] == self.name and p[2] is not None and self.preset_match(p)
            self.button(rect, p[0], act, active=current)
        y += 64

        # note
        note = self.note or self.glider_note()
        for line in self.wrap(note, self.f_small, PW)[:4]:
            self.text(line, (PX, y), self.f_small, TEXT if self.note else MUTED)
            y += 16

        # footer
        s = self.score
        if s[0]:
            self.text(f'Checked {s[0]}: level predictor right {s[1]}/{s[0]}, with site check {s[2]}/{s[0]}',
                      (PX, H - 38), self.f_small, ACCENT)
        self.text('H help · Space run · ←→ step · ↑↓ delay · drag gliders along their path',
                  (PX, H - 22), self.f_small, FAINT)

    def nudge(self, i, dv):
        d = list(self.delays[self.name])
        d[i] += dv * (10 if pygame.key.get_mods() & pygame.KMOD_SHIFT else 1)
        self.set_delays(d)

    def pick(self, i):
        if pygame.key.get_mods() & pygame.KMOD_SHIFT:
            self.sel ^= {i}
        else:
            self.sel = {i}
        self.note = None

    def preset_match(self, p):
        d = [0] * self.recipe.n
        for i, r in p[2].items():
            d[i] = r
        return d == self.delays[self.name]

    def glider_note(self):
        R = self.recipe
        if len(self.sel) != 1:
            return f"{len(self.sel)} gliders selected: ↑ ↓ or drag delays them together."
        i = next(iter(self.sel))
        k = R.module_of.get(i)
        if k is None:
            return (f'Glider {i} belongs to no module: nothing persistent forms from it alone, so the '
                    f'predictor gives it no tolerance.')
        m = R.modules[k]
        others = ', '.join(str(j) for j in m['S'] if j != i)
        return (f"Glider {i} is in module {'ABCDE'[k]}: with glider {others} it builds a "
                f"{R.product_name(k)} (period {m['p']}) at t = {m['tau']}. Inserting the finished "
                f"{R.product_name(k)} still works up to t = D = {m['D']}; the predictor allows a margin "
                f"μ = {MARGINE}. Press M to select the whole module.")

    def draw_timeline(self, y):
        R, T = self.recipe, self.trial
        rows = [('gun core', 'core')] + [('≠ reference', 'diff')] + \
               [(f"module {'ABCDE'[k]}", k) for k in range(len(R.modules))]
        h = 26 + 18 * len(rows) + 18
        c = self.card(y, h, 'TIMELINE · CLICK OR DRAG TO MOVE IN TIME')
        self.timeline = c
        plot = pygame.Rect(PX + 150, y + 24, PW - 164, 18 * len(rows))
        self.timeline_plot = plot
        sx = plot.w / END
        seen = self.seen.get(self.key, 0)
        for j, (label, kind) in enumerate(rows):
            ry = plot.y + 18 * j
            if isinstance(kind, int):
                label += f" · D+μ {R.modules[kind]['D'] + MARGINE}"
            self.text(label, (PX + 12, ry + 1), self.f_small,
                      MODULE[kind % len(MODULE)] if isinstance(kind, int) else MUTED)
            pygame.draw.rect(self.screen, PANEL_2, (plot.x, ry + 4, plot.w, 10), border_radius=3)
            if kind == 'core':
                upto = max(seen, self.ti)
                for t in range(upto + 1):
                    if T.streak[t]:
                        pygame.draw.rect(self.screen, GOOD, (plot.x + t * sx, ry + 4, max(1, sx), 10))
                start = END - GUN_STREAK + 1
                pygame.draw.line(self.screen, MUTED, (plot.x + start * sx, ry + 1), (plot.x + start * sx, ry + 16))
            elif kind == 'diff':
                upto = max(seen, self.ti)
                for t in range(upto + 1):
                    col = EXTRA if T.diff[t] else (46, 88, 70)
                    pygame.draw.rect(self.screen, col, (plot.x + t * sx, ry + 4, max(1, sx), 10))
            else:
                m = R.modules[kind]
                col = MODULE[kind % len(MODULE)]
                dl = m['D'] + MARGINE
                pygame.draw.rect(self.screen, (*[v // 3 for v in col],), (plot.x, ry + 4, dl * sx, 10),
                                 border_radius=3)
                pygame.draw.line(self.screen, col, (plot.x + dl * sx, ry + 1), (plot.x + dl * sx, ry + 16), 2)
                f = T.formed[kind]
                if f is None:
                    self.text('✕ product never forms', (plot.x + 4, ry + 1), self.f_tiny, BAD)
                else:
                    late = f > dl
                    fx = plot.x + min(f, END) * sx
                    pygame.draw.circle(self.screen, BAD if late else col, (fx, ry + 9), 5)
                    label = f'formed t = {f}' + (' (late)' if late else '')
                    w = self.f_tiny.size(label)[0]
                    right = fx + 9 + w > plot.right
                    lx = fx - 9 - w if right else fx + 9
                    pygame.draw.rect(self.screen, PANEL, (lx - 3, ry + 2, w + 6, 14), border_radius=3)
                    self.text(label, (lx, ry + 2), self.f_tiny, BAD if late else TEXT)
        ay = plot.bottom + 2
        for t in (0, 60, 120, 180, 240):
            self.text(str(t), (plot.x + t * sx, ay), self.f_tiny, FAINT, 'midtop')
        x = plot.x + self.ti * sx
        pygame.draw.line(self.screen, SELECT, (x, plot.y - 2), (x, plot.bottom), 2)

    def draw_help(self):
        veil = pygame.Surface((W, H), pygame.SRCALPHA)
        veil.fill((6, 8, 12, 215))
        self.screen.blit(veil, (0, 0))
        bw = W - 340
        height = 66 + 70
        for s, kind in HELP:
            height += 26 if kind is None else 22 if kind == 'k' else \
                20 * len(self.wrap(s, self.f_body, bw - 64)) + 6
        box = pygame.Rect(170, (H - height) // 2, bw, height)
        pygame.draw.rect(self.screen, PANEL, box, border_radius=12)
        pygame.draw.rect(self.screen, BORDER, box, 1, border_radius=12)
        x, y = box.x + 32, box.y + 26
        self.text('Levels by Construction — explorer', (x, y), self.f_title)
        y += 40
        for s, kind in HELP:
            if kind is None:
                y += 6
                self.text(s.upper(), (x, y), self.f_tiny, ACCENT)
                y += 20
            elif kind == 'p':
                for line in self.wrap(s, self.f_body, box.w - 64):
                    self.text(line, (x, y), self.f_body)
                    y += 20
                y += 6
            else:
                k, v = s.split('|')
                self.text(k, (x, y), self.f_bold, SELECT)
                self.text(v, (x + 80, y), self.f_body)
                y += 22
        self.text('Any key or click to start', (box.centerx, box.bottom - 28), self.f_small, MUTED, 'center')

    def draw(self):
        self.hits = []
        self.screen.fill(BG)
        self.draw_board()
        self.draw_panel()
        if self.flash:
            r = self.text(self.flash[0], (BOARD.centerx, BOARD.y + 24), self.f_body, TEXT, 'midtop')
            pygame.draw.rect(self.screen, ACCENT, r.inflate(20, 10), 1, border_radius=6)
        if self.show_help:
            self.draw_help()

    def loop(self):
        clock = pygame.time.Clock()
        while True:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    pygame.quit()
                    return
                self.handle(ev)
            self.tick(clock.tick(60) / 1000)
            self.draw()
            pygame.display.flip()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--synthesis', choices=('ten', 'eight'), default='ten')
    ap.add_argument('--preset', help='one of: ' + ', '.join(p[0] for p in PRESETS))
    ap.add_argument('--delays', help='glider:delay pairs, e.g. 0:60,1:60 (positive = later)')
    ap.add_argument('--time', type=int, default=0, help='generation to show')
    ap.add_argument('--select', help='selected gliders, e.g. 0,1')
    ap.add_argument('--zoom', type=int, default=2, choices=range(len(ZOOMS)))
    ap.add_argument('--no-help', action='store_true', help='do not open the help at start')
    ap.add_argument('--help-overlay', action='store_true', help='show the help (with --screenshot)')
    ap.add_argument('--screenshot', help='render one frame to this PNG and exit')
    args = ap.parse_args()
    app = App(args)
    if args.screenshot:
        app.draw()
        app.flash = None
        app.draw()
        pygame.image.save(app.screen, args.screenshot)
        pygame.quit()
        return
    app.loop()


if __name__ == '__main__':
    main()
