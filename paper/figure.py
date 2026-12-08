"""Figures and RLE files for the paper. Run from the project root:  python paper/figure.py
Every figure is regenerated from the result CSVs and from fresh Life simulations."""
import ast
import csv
import re
import sys
from functools import reduce
from operator import or_
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import os
os.chdir(ROOT)
from gosper_experiment import SOURCES, variations, array, step, pack, SIDE  # noqa: E402
from livelli import evolve, sposta, esito_gun  # noqa: E402
from gerarchia import senza_glider  # noqa: E402

OUT = ROOT / 'paper' / 'fig'
RLE = ROOT / 'paper' / 'rle'

# validated categorical slots (light mode) + chrome inks; contrast relief = direct labels
C1, C2, C3 = '#257de0', '#f47230', '#00b894'
INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
CELL, NEUTRAL, CRIT = '#3a3a3a', '#efefef', '#dc3c3d'
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'mathtext.fontset': 'cm',
    'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'xtick.labelsize': 7,
    'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.edgecolor': AXIS, 'axes.labelcolor': INK,
    'xtick.color': INK2, 'ytick.color': INK2, 'axes.linewidth': 0.6, 'pdf.fonttype': 42,
    'savefig.bbox': 'tight', 'savefig.pad_inches': 0.03, 'legend.frameon': False})
W = 6.3  # text width in inches


def gun10():
    return next(variations(SOURCES['ten'], True))


def gun8():
    return next(variations(SOURCES['eight'], True))


def panel(ax, layers, region, title=None, grid=True):
    """layers: list of (bigint, color) painted in order onto a white board."""
    y0, y1, x0, x1 = region
    img = np.ones((y1 - y0, x1 - x0, 3))
    for b, col in layers:
        if b:
            img[array(b)[y0:y1, x0:x1].astype(bool)] = to_rgb(col)
    ax.imshow(img, interpolation='nearest', extent=(x0 - .5, x1 - .5, y1 - .5, y0 - .5))
    if grid:
        for x in range(x0, x1 + 1):
            ax.axvline(x - .5, color='#f3f3f3', lw=0.25, zorder=0.5)
        for y in range(y0, y1 + 1):
            ax.axhline(y - .5, color='#f3f3f3', lw=0.25, zorder=0.5)
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(AXIS), s.set_linewidth(0.5)
    if title:
        ax.set_title(title, color=INK, pad=3)


def bbox(bs, pad=2):
    c = np.argwhere(array(reduce(or_, bs)))
    return (c[:, 0].min() - pad, c[:, 0].max() + pad + 1, c[:, 1].min() - pad, c[:, 1].max() + pad + 1)


def by_group(t, objs, groups):
    """Colour a reference cell by group when it coincides with that group's isolated evolution
    and with no other group's; everything else is plain ink."""
    ref = evolve(reduce(or_, objs), t)
    iso = {g: evolve(reduce(or_, (objs[i] for i in idx)), t) for g, (idx, _) in groups.items()}
    layers = [(ref, CELL)]
    for g, (idx, col) in groups.items():
        own = ref & iso[g]
        for h in groups:
            if h != g:
                own &= ~iso[h]
        layers.append((own, col))
    return layers


def save(fig, name):
    fig.savefig(OUT / f'{name}.pdf')
    fig.savefig(OUT / f'{name}.png', dpi=200)
    plt.close(fig)
    print('wrote', name)


# ---------------------------------------------------------------------------------------------
def fig_anatomy():
    rif10, o10 = gun10()
    rif8, o8 = gun8()
    g10 = {'block pairs': ([0, 1, 8, 9], C1), 'queen bee 1': ([2, 3, 4], C2), 'queen bee 2': ([5, 6, 7], C3)}
    g8 = {'unit 1': ([0, 2, 3, 4], C2), 'unit 2': ([1, 5, 6, 7], C3)}
    r10 = bbox([evolve(rif10, t) for t in (0, 30, 60)], 3)
    r10 = (r10[0], r10[1] + 4, r10[2] - 6, r10[3])
    r8 = bbox([evolve(rif8, t) for t in (0, 20, 40)], 3)
    t10, t8 = (0, 4, 20, 35, 50, 74), (0, 10, 19, 24, 37, 74)
    hr = [(r10[1] - r10[0]) / (r10[3] - r10[2]), (r8[1] - r8[0]) / (r8[3] - r8[2])]
    fig, axs = plt.subplots(2, 6, figsize=(W, 0.95 * W / 6 * sum(hr) + 0.5),
                            gridspec_kw={'hspace': 0.18, 'wspace': 0.08, 'height_ratios': hr})
    for ax, t in zip(axs[0], t10):
        panel(ax, by_group(t, o10, g10), r10, f'$t={t}$', grid=False)
    for ax, t in zip(axs[1], t8):
        panel(ax, by_group(t, o8, g8), r8, f'$t={t}$', grid=False)
    axs[0, 0].set_ylabel('10 gliders', color=INK)
    axs[1, 0].set_ylabel('8 gliders', color=INK)
    h = [Patch(color=c, label=n) for n, (_, c) in g10.items()] + [Patch(color=CELL, label='interacting')]
    axs[0, 5].legend(handles=h, loc='upper left', bbox_to_anchor=(1.02, 1.0), handlelength=1)
    h = [Patch(color=c, label=n) for n, (_, c) in g8.items()] + [Patch(color=CELL, label='interacting')]
    axs[1, 5].legend(handles=h, loc='upper left', bbox_to_anchor=(1.02, 1.0), handlelength=1)
    save(fig, 'fig1_anatomy')


def strip(ax, xs, ok, label, y, pred=None, col=C1):
    for x, s in zip(xs, ok):
        ax.add_patch(plt.Rectangle((x - .45, y - .35), .9, .7, color=col if s else NEUTRAL, lw=0))
    if pred is not None:
        for x, p, s in zip(xs, pred, ok):
            if p != s:
                ax.plot(x, y, marker='x', color=CRIT, ms=4, mew=1)
    ax.text(xs[0] - 2, y, label, ha='right', va='center', color=INK, fontsize=7)


def read_csv(name):
    return list(csv.DictReader(open(ROOT / name)))


def fig_windows():
    rows = [r for r in read_csv('moduli_risultati.csv') if r['ricetta'] == 'ten' and r['test'] == 'A']
    rif, o = gun10()
    es = esito_gun(rif)
    fig, (a, b) = plt.subplots(2, 1, figsize=(W, 3.2), gridspec_kw={'hspace': 0.95, 'height_ratios': [1.6, 1]})
    y = 0
    for mod, tau, D in (('(0, 1)', 4, 62), ('(8, 9)', 4, 67)):
        rr = sorted((-ast.literal_eval(r['scarti'])[0], r['esito'] == '1', r['previsione_v1'] == '1')
                    for r in rows if r['glider'] == mod)
        xs, ok, pr = zip(*rr)
        strip(a, xs, ok, f'block {mod}: common delay $r$', y, pr)
        a.axvline(D - tau + 2 + .5, ymin=0, ymax=1, color=INK2, lw=0.6, ls=(0, (2, 2)))
        # insertion of the finished block at time T, plotted at T - tau
        idx = [0, 1] if mod == '(0, 1)' else [8, 9]
        prod = evolve(o[idx[0]] | o[idx[1]], tau)
        rest = reduce(or_, (x for i, x in enumerate(o) if i not in idx))
        ins = []
        g = evolve(rest, tau)
        for T in range(tau + 1, tau + 85):
            g = step(g)
            ins.append(es(g | prod, T))
        strip(a, list(range(1, 85)), ins, f'block {mod}: inserted at $T=\\tau+r$', y - 1, col=C3)
        y -= 2.4
    a.set_xlim(-45, 86), a.set_ylim(-3.9, 0.6)
    a.set_yticks([]), a.set_xticks([1, 20, 40, 60, 84])
    a.spines[['left', 'right', 'top']].set_visible(False)
    a.set_xlabel('generations $r$ (delay of the pair, or insertion time minus formation time)')
    a.set_title('(a) Slack of the two block modules (dashed: predicted limit $D-\\tau+\\mu$)', loc='left')
    # (b) hierarchical vs monolithic offsets
    from finestra import profilo
    xs = list(range(-60, 61))
    for y, (nome, g1, g2, lab) in enumerate((('ten', [2, 3, 4], [5, 6, 7], '10 gliders: queen bee 1 vs 2'),
                                             ('eight', [0, 2, 3, 4], [1, 5, 6, 7], '8 gliders: unit 1 vs 2'))):
        okset = set(profilo(nome, g1, g2))
        strip(b, xs, [x in okset for x in xs], lab, -y * 1.2, col=C2)
    cat = [r for r in read_csv('catena_risultati.csv') if r['famiglia'].startswith('A1')]
    b.set_xlim(-95, 62), b.set_ylim(-1.9, 0.8)
    b.set_yticks([]), b.set_xticks([-60, -30, 0, 30, 60])
    b.spines[['left', 'right', 'top']].set_visible(False)
    b.set_xlabel('relative offset between the two sub-assemblies (generations)')
    b.set_title('(b) Relative offsets between the two sub-assemblies that still yield the gun', loc='left')
    h = [Patch(color=C1, label='succeeds (delay)'), Patch(color=C3, label='succeeds (insertion)'),
         Patch(color=C2, label='succeeds (offset)'), Patch(color=NEUTRAL, label='fails'),
         Line2D([], [], color=CRIT, marker='x', lw=0, label='prediction error')]
    fig.legend(handles=h, loc='lower center', ncol=5, bbox_to_anchor=(0.5, -0.08), handlelength=1)
    save(fig, 'fig2_windows')


def recipe_cells(path, key='glider'):
    txt = open(ROOT / path).read()
    return [pack(ast.literal_eval(c)) for c in re.findall(rf'{key} \S+: celle (\[.*\])', txt)]


def oscillator_recipe(k):
    txt = open(ROOT / 'protocollo_oscillatore.txt').read()
    block = txt.split(f'# ricetta {k} ')[1].split('# ricetta')[0]
    return [pack(ast.literal_eval(c)) for c in re.findall(r'glider [ABC]: celle (\[.*\])', block)], block


def fig_checkerboards():
    rows = read_csv('oscillatore_risultati.csv')
    picks = (8, 4, 10)
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.45), gridspec_kw={'wspace': 0.12})
    for ax, k in zip(axs, picks):
        _, block = oscillator_recipe(k)
        cells = int(re.search(r'oggetto p2 di (\d+) celle', block).group(1))
        rr = [r for r in rows if r['ricetta'] == str(k) and r['famiglia'].startswith('T3')]
        for r in rr:
            s = ast.literal_eval(r['scarti_ABC'])
            x, y = -s[2], -s[0]
            ok = r['esito'] == '1'
            ax.add_patch(plt.Rectangle((x - .5, y - .5), 1, 1, color=C1 if ok else 'white', lw=0))
            if r['previsione_v1'] != r['esito']:
                ax.plot(x, y, marker='x', color=CRIT, ms=3.2, mew=0.9)
            if r['previsione_v2'] != r['esito']:
                ax.plot(x, y, marker='o', mfc='none', mec=C2, ms=3.6, mew=0.8)
        ax.set_xlim(.5, 24.5), ax.set_ylim(24.5, .5), ax.set_aspect('equal')
        ax.set_xticks([1, 6, 12, 18, 24]), ax.set_yticks([1, 6, 12, 18, 24] if k == picks[0] else [])
        ax.set_title(f'recipe {k} ({cells}-cell p2)', loc='left')
        ax.set_xlabel('delay of consumer $C$')
        for s in ax.spines.values():
            s.set_color(AXIS)
    axs[0].set_ylabel('common delay of producers $A,B$')
    h = [Patch(color=C1, label='outcome unchanged'), Patch(facecolor='white', edgecolor=AXIS, label='outcome changed'),
         Line2D([], [], color=CRIT, marker='x', lw=0, label='v1 error'),
         Line2D([], [], color=C2, marker='o', mfc='none', lw=0, label='v2 error')]
    fig.legend(handles=h, loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.12), handlelength=1)
    save(fig, 'fig4_checkerboards')


def fig_construction_site():
    (A, B, C), block = oscillator_recipe(8)
    tau = int(re.search(r'formato a t=(\d+)', block).group(1))

    def footprint(b, t0, t1):
        u = 0
        b = evolve(b, t0)
        for _ in range(t0, t1 + 1):
            u |= b
            b = step(b)
        return u

    def contact(x, y, tmax=150):
        for t in range(tmax):
            if step(x | y) != step(x) | step(y):
                return t + 1
            x, y = step(x), step(y)
        return None
    cases = []
    for r in (0, 18):
        a, b = sposta(A, -r), sposta(B, -r)
        tc = contact(a | b, C)
        cases.append((r, a | b, tc))
    region = bbox([footprint(ab, 0, tau + r) | footprint(C, 0, tc) for r, ab, tc in cases], 2)
    fig, axs = plt.subplots(1, 2, figsize=(W * 0.72, 2.7), gridspec_kw={'wspace': 0.08})
    for ax, (r, ab, tc) in zip(axs, cases):
        site = footprint(ab, 0, tau + r)
        path = footprint(C, 0, tc - 1)
        panel(ax, [(path, '#cfe9e2'), (site, '#cfe0f7'), (evolve(ab, tc - 1), C1), (evolve(C, tc - 1), CRIT)],
              region, f'({"ab"[r > 0]}) ' + ('on time' if r == 0 else f'delayed by {r}'), grid=False)
        ax.set_xlabel(f'blinker ready at $t={tau + r}$\ncontact at $t={tc}$', color=INK)
    h = [Patch(color='#cfe0f7', label='construction site of A+B'), Patch(color='#cfe9e2', label="consumer's path"),
         Patch(color=C1, label='A+B at contact'), Patch(color=CRIT, label='consumer at contact')]
    fig.legend(handles=h, loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.2), handlelength=1)
    save(fig, 'fig5_construction_site')


def fig_deadline_float():
    rows = read_csv('catena_risultati.csv')
    fig, axs = plt.subplots(1, 2, figsize=(W, 1.9), gridspec_kw={'wspace': 0.1})
    for ax, (fam, bi, D) in zip(axs, (('A2', 0, 62), ('A3', 8, 67))):
        for r in rows:
            if not r['famiglia'].startswith(fam):
                continue
            s = dict(ast.literal_eval(r['scarti']))
            rb, rq = -s.get(bi, 0), -s.get(2, 0)
            ax.add_patch(plt.Rectangle((rb - 4.5, rq - 4.5), 9, 9, color=C1 if r['esito'] == '1' else NEUTRAL, lw=0))
            if r['previsione_v1'] != r['esito']:
                ax.plot(rb, rq, marker='x', color=CRIT, ms=4)
        q = np.array([-5, 45])
        ax.plot(D - 4 + 2 + q, q, color=INK, lw=0.8, ls=(0, (3, 2)))
        ax.set_xlim(-5, 115), ax.set_ylim(-5, 45)
        ax.set_xlabel(f'delay of block pair ({bi},{bi + 1}) $r_b$')
        ax.set_title(f'({"ab"[bi // 8]}) block ({bi},{bi + 1}): predicted edge $r_b = {D - 2} + r_q$', loc='left')
        ax.set_xticks(range(0, 111, 20)), ax.set_yticks(range(0, 41, 10) if bi == 0 else [])
    axs[0].set_ylabel('queen-bee delay $r_q$')
    h = [Patch(color=C1, label='gun forms'), Patch(color=NEUTRAL, label='gun fails'),
         Line2D([], [], color=INK, ls=(0, (3, 2)), label='predicted deadline (shifts with $r_q$)')]
    fig.legend(handles=h, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.24))
    save(fig, 'fig7_deadline_float')


def fig_combs():
    cat = [r for r in read_csv('catena_risultati.csv') if r['famiglia'].startswith('B1')]
    p3 = [r for r in read_csv('scala_risultati_p3.csv') if r['famiglia'].startswith('F1')]
    p15 = [r for r in read_csv('scala_risultati_p15.csv') if r['famiglia'].startswith('F1')]
    series = (('gun core (p30) read by glider $E$', cat, 30, 90),
              ('blinker (p2) + oscillator p3 read by $C$', p3, 6, 24),
              ('blinker (p2) + oscillator p15 read by $C$', p15, 30, 120))
    fig, axs = plt.subplots(3, 1, figsize=(W, 2.3), gridspec_kw={'hspace': 1.15})
    for ax, (lab, rr, m, xmax) in zip(axs, series):
        for r in rr:
            x = -dict(ast.literal_eval(r['scarti']))[max(dict(ast.literal_eval(r['scarti'])))]
            ok, pr = r['esito'] == '1', r['previsione_v1'] == '1'
            ax.add_patch(plt.Rectangle((x - .45, -.4), .9, .8, color=C1 if ok else NEUTRAL, lw=0))
            if ok != pr:
                ax.plot(x, 0, marker='x', color=CRIT, ms=4)
        ax.set_xlim(0, xmax + 1), ax.set_ylim(-.6, .6), ax.set_yticks([])
        ax.set_xticks(range(m, xmax + 1, m))
        ax.spines[['left', 'right', 'top']].set_visible(False)
        ax.set_title(f'{lab}: tolerated delays are multiples of {m}', loc='left')
    axs[-1].set_xlabel('delay of the consumer alone (generations)')
    h = [Patch(color=C1, label='outcome unchanged'), Patch(color=NEUTRAL, label='changed'),
         Line2D([], [], color=CRIT, marker='x', lw=0, label='predicted success; product forms after observation time')]
    fig.legend(handles=h, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.2))
    save(fig, 'fig8_combs')


def fig_crt():
    rr = [r for r in read_csv('scala_risultati_p3.csv') if r['famiglia'].startswith('F2')]
    ok = {}
    for r in rr:
        s = dict(ast.literal_eval(r['scarti']))
        key = (-s.get(0, 0), -s.get(2, 0))
        ok.setdefault(key, [])
        if r['esito'] == '1':
            ok[key].append(-s.get(5, 0))
    fig, ax = plt.subplots(figsize=(W * 0.62, 2.0))
    for (rb, rp), cs in ok.items():
        x, y = rb, rp
        ax.add_patch(plt.Rectangle((x - .5, y - .5), 1, 1, facecolor='#e3eefb' if cs else 'white',
                                   edgecolor=GRID, lw=0.6))
        ax.text(x, y, ', '.join(map(str, sorted(cs))) if cs else '—', ha='center', va='center', fontsize=7,
                color=INK if cs else INK2)
    ax.set_xlim(-.5, 3.5), ax.set_ylim(5.5, -.5)
    ax.set_xticks(range(4)), ax.set_yticks(range(6))
    ax.set_xlabel('delay of blinker producers $r_2$')
    ax.set_ylabel('delay of p3 producers $r_3$')
    ax.set_title('consumer delays $r_C\\in[0,11]$ that succeed', loc='left')
    for s in ax.spines.values():
        s.set_color(AXIS)
    save(fig, 'fig9_crt')


def fig_catchup():
    """Queen bee 1 (gliders 2,3,4) delayed by 30: compare with the UNshifted reference."""
    rif, o = gun10()
    R = [rif]
    P = [reduce(or_, (sposta(x, -30 if i in (2, 3, 4) else 0) for i, x in enumerate(o)))]
    for _ in range(100):
        R.append(step(R[-1]))
        P.append(step(P[-1]))
    nd = [bin(P[t] ^ R[t]).count('1') for t in range(101)]
    last = max(t for t in range(101) if nd[t])
    ts = (20, 40, 50, last + 1)
    region = bbox([P[t] ^ R[t] for t in range(last + 1)], 6)
    fig = plt.figure(figsize=(W, 1.75))
    gs = fig.add_gridspec(1, 5, width_ratios=[1.7, 1, 1, 1, 1], wspace=0.08)
    ax = fig.add_subplot(gs[0])
    ax.plot(range(101), nd, color=C1, lw=1.2)
    ax.axvline(last + 1, color=AXIS, lw=0.6, ls='--')
    ax.text(last + 3, max(nd) * 0.8, f'identical\nfrom $t={last + 1}$', color=INK, fontsize=7, va='top')
    ax.set_xlabel('generation $t$')
    ax.set_ylabel(r"cells of $x'(t)\,\triangle\,x(t)$")
    ax.set_xlim(0, 100), ax.set_ylim(0, max(nd) * 1.08)
    ax.grid(axis='y', color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.set_title('(a) cells that differ', color=INK, pad=3, loc='left')
    for k, t in enumerate(ts):
        a = fig.add_subplot(gs[k + 1])
        d = P[t] ^ R[t]
        panel(a, [(R[t] & P[t], '#9a9a9a'), (P[t] & d, C2), (R[t] & d, C1)], region,
              ('(b) ' if k == 0 else '') + f'$t={t}$', grid=False)
    h = [Patch(color='#9a9a9a', label='in both runs'), Patch(color=C2, label='only in delayed run'),
         Patch(color=C1, label='only in reference')]
    fig.legend(handles=h, loc='lower center', ncol=3, bbox_to_anchor=(0.66, -0.1))
    save(fig, 'fig10_catchup')


def fig_syntheses():
    def first(path, p):
        r = next(r for r in csv.DictReader(open(ROOT / path)) if r['periodo'] == str(p) and r['senza_glider_in_fuga'] == '1')
        return [pack(ast.literal_eval(r[k])) for k in ('A', 'B', 'C')]
    from livelli import periodico
    fig, axs = plt.subplots(2, 4, figsize=(W * 0.8, 2.9), gridspec_kw={'wspace': 0.06, 'hspace': 0.22})
    for row, (path, p, steps) in zip(axs, (('sintesi_tre_glider.csv', 3, (0, 1, 2)),
                                          ('sintesi_tre_glider_estesa.csv', 15, (0, 5, 10)))):
        g = first(path, p)
        tau, _, prod = periodico(reduce(or_, g), 300, p)
        region = bbox([reduce(or_, g)] + [evolve(prod, k) for k in range(p)], 2)
        panel(row[0], [(g[0], C1), (g[1], C2), (g[2], C3)], region, '$t=0$')
        row[0].set_ylabel(f'period {p}', color=INK)
        for ax, k in zip(row[1:], steps):
            panel(ax, [(evolve(prod, k), CELL)], region, f'$t={tau + k}$')
    save(fig, 'fig11_syntheses')


# ---------------------------------------------------------------------------------------------
def to_rle(b, name, comment):
    c = np.argwhere(array(b))
    y0, x0 = c.min(0)
    a = np.zeros(c.max(0) - [y0, x0] + 1, dtype=bool)
    a[c[:, 0] - y0, c[:, 1] - x0] = True
    lines = []
    for row in a:
        s, run, prev = '', 0, None
        for v in list(row) + [None]:
            ch = None if v is None else ('o' if v else 'b')
            if ch == prev:
                run += 1
                continue
            if prev is not None and not (prev == 'b' and ch is None):
                s += (str(run) if run > 1 else '') + prev
            prev, run = ch, 1
        lines.append(s)
    body = '$'.join(lines) + '!'
    body = '\n'.join(body[i:i + 70] for i in range(0, len(body), 70))
    with open(RLE / f'{name}.rle', 'w') as f:
        f.write(f'#N {name}\n#C {comment}\nx = {a.shape[1]}, y = {a.shape[0]}, rule = B3/S23\n{body}\n')
    print('wrote', name + '.rle')


def write_rles():
    rif10, o10 = gun10()
    rif8, o8 = gun8()
    to_rle(rif10, 'gosper_10_glider_synthesis', 'Johnston & Greene 2022, Fig. 5.4 (copy.sh RLE).')
    to_rle(rif8, 'gosper_8_glider_synthesis', 'Classic 8-glider synthesis (copy.sh RLE).')
    to_rle(reduce(or_, (sposta(x, -60 if i in (0, 1) else 0) for i, x in enumerate(o10))),
           'gosper_10_block01_delayed60', 'Block pair (0,1) delayed by 60 generations: still a Gosper gun.')
    to_rle(reduce(or_, (sposta(x, -30 if i in (2, 3, 4) else 0) for i, x in enumerate(o10))),
           'gosper_10_queenbee1_delayed30', 'Queen bee 1 delayed by 30: identical to the undelayed synthesis from generation 58 on.')
    E = pack(ast.literal_eval(re.search(r'E: celle (\[.*\])', open(ROOT / 'protocollo_catena.txt').read()).group(1)))
    to_rle(rif10 | E, 'gosper_10_plus_consumer_E', 'Three levels: blocks (p1), gun core (p30), consumer E.')
    for p, path in ((3, 'protocollo_scala_p3.txt'), (15, 'protocollo_scala_p15.txt')):
        g = recipe_cells(path)
        to_rle(reduce(or_, g), f'blinker_p{p}_consumer', f'Consumer C reads a blinker and a p{p} oscillator.')
    for k in (8, 4, 10):
        g, _ = oscillator_recipe(k)
        to_rle(reduce(or_, g), f'p2_recipe_{k}', 'Two gliders make a p2 intermediate; the third consumes it.')


if __name__ == '__main__':
    which = sys.argv[1:] or ['all']
    jobs = {'anatomy': fig_anatomy, 'windows': fig_windows, 'checker': fig_checkerboards,
            'site': fig_construction_site, 'float': fig_deadline_float, 'combs': fig_combs, 'crt': fig_crt,
            'catchup': fig_catchup, 'synth': fig_syntheses, 'rle': write_rles}
    for k, f in jobs.items():
        if 'all' in which or k in which:
            f()
