"""Checks that the key numbers of the paper come out of the code in this repository.

    python tests/test_key_numbers.py        # a few seconds, no extra packages
    python -m pytest tests                  # the same checks, if pytest is installed

The explorer checks are skipped when pygame is not installed.
"""
import os
import sys
from functools import reduce
from operator import or_

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gosper_experiment import SOURCES, variations, step, parse   # noqa: E402
from livelli import Livelli, esito_gun, sposta                     # noqa: E402

_cache = {}


def recipe(name):
    if name not in _cache:
        rif, objs = next(variations(SOURCES[name], True))
        esito = esito_gun(rif)
        _cache[name] = rif, objs, esito, Livelli(objs, esito, impronta=False)   # v1, as in Table 1
    return _cache[name]


def board(objs, delays):
    """delays: {glider: generations later}; the paper's shift is minus the delay."""
    return reduce(or_, (sposta(o, -delays.get(i, 0)) for i, o in enumerate(objs)))


def test_reference_syntheses_build_the_gun():
    for name in ('ten', 'eight'):
        rif, _, esito, _ = recipe(name)
        assert esito(rif), name


def test_modules_and_deadlines():
    _, _, _, L = recipe('ten')
    found = [(m['S'], m['p'], m['tau'], m['D']) for m in L.moduli]
    assert found == [((0, 1), 1, 4, 62), ((8, 9), 1, 4, 67)], found
    assert recipe('eight')[3].moduli == []


def test_168_common_block_delays_without_error():
    """Calibration row of Table 1: common delays 1..84 of each block pair, 0 errors (v1)."""
    _, objs, esito, L = recipe('ten')
    cases = errors = 0
    tolerated = {}
    for m in L.moduli:
        for r in range(1, 85):
            delays = {i: r for i in m['S']}
            b = board(objs, delays)
            if b.bit_count() != 5 * len(objs):
                continue
            cases += 1
            outcome = esito(b)
            errors += L.predici({i: -r for i in delays})[0] != outcome
            if outcome:
                tolerated[m['S']] = r
    assert cases == 168 and errors == 0, (cases, errors)
    assert tolerated == {(0, 1): 60, (8, 9): 65}, tolerated


def test_offset_20_exception():
    _, objs, esito, L = recipe('ten')
    for delays, expected in (({1: 20}, True), ({8: 20}, True), ({1: 20, 8: 20}, True),
                             ({0: 20}, False), ({9: 20}, False), ({1: 19}, False), ({1: 21}, False)):
        assert esito(board(objs, delays)) == expected, delays
    assert L.predici({1: -20, 8: -20})[0]


def test_queen_bee_delayed_by_one_gun_period_merges():
    """Section 7: the run differs in two cells at t = 57 and equals the reference from t = 58."""
    rif, objs, esito, L = recipe('ten')
    b = board(objs, {2: 30, 3: 30, 4: 30})
    assert esito(b)
    assert L.predici({2: -30, 3: -30, 4: -30}) == (False, 'glider senza intermedio persistente')
    last_diff = None
    for t in range(401):
        if b != rif:
            last_diff = t, (b ^ rif).bit_count()
        b, rif = step(b), step(rif)
    assert last_diff == (57, 2), last_diff
    others = [off for off in range(-60, 61) if off not in (0, 30)]
    for off in others:
        d1, d2 = (off, 0) if off > 0 else (0, -off)
        delays = {**{i: d1 for i in (2, 3, 4)}, **{i: d2 for i in (5, 6, 7)}}
        bb = board(objs, delays)
        if bb.bit_count() == 50:
            assert not esito(bb), off


def test_eight_glider_synthesis_breaks_under_any_single_delay():
    _, objs, esito, L = recipe('eight')
    for i in range(len(objs)):
        for r in (1, 2, 4, 30):
            assert not esito(board(objs, {i: r})), (i, r)
            assert not L.predici({i: -r})[0]


def _explorer():
    try:
        import pygame  # noqa: F401
    except ImportError:
        return None
    os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
    import explorer
    return explorer


def test_explorer_agrees_with_the_paper_code():
    E = _explorer()
    if E is None:
        print('  (skipped: pygame not installed)')
        return
    R = E.Recipe('ten')
    _, objs, esito, _ = recipe('ten')
    for label, name, delays, _ in E.PRESETS:
        if name != 'ten':
            continue
        d = [delays.get(i, 0) for i in range(R.n)]
        T = E.Trial(R, d)
        assert T.gun == esito(board(objs, delays)), label
    T = E.Trial(R, [0, 0, 30, 30, 30, 0, 0, 0, 0, 0])
    assert T.same_from == 58 and T.diff[57] == 2


def test_rle_export_round_trip():
    E = _explorer()
    if E is None:
        print('  (skipped: pygame not installed)')
        return
    import numpy as np
    from gosper_experiment import array
    _, objs, _, _ = recipe('ten')
    b = board(objs, {0: 60, 1: 60})
    text = E.to_rle(b, ['test'])
    body = ''.join(l for l in text.splitlines() if not l.startswith(('#', 'x')))
    ys, xs = np.nonzero(array(b))
    assert parse(body) == {(int(y - ys.min()), int(x - xs.min())) for y, x in zip(ys, xs)}


if __name__ == '__main__':
    import time
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith('test_') and callable(fn):
            t0 = time.perf_counter()
            try:
                fn()
                print(f'ok    {name}  ({time.perf_counter() - t0:.1f} s)')
            except AssertionError as e:
                failed += 1
                print(f'FAIL  {name}: {e}')
    print('all checks passed' if not failed else f'{failed} check(s) failed')
    sys.exit(1 if failed else 0)
