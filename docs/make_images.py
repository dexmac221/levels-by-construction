"""Regenerates the README images with the explorer itself.  Run from the repository root:

    python docs/make_images.py
"""
import os
import sys
import types

os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
sys.path.insert(0, os.getcwd())
import pygame                      # noqa: E402
from PIL import Image              # noqa: E402  (Pillow comes with matplotlib)
import explorer as E               # noqa: E402


def app(preset, time=0, select=None):
    args = types.SimpleNamespace(screenshot='x', synthesis='ten', preset=preset, delays=None, select=select,
                                 time=time, zoom=2, no_help=True, help_overlay=False)
    return E.App(args)


def screenshot(path, preset, time=0):
    a = app(preset, time)
    a.draw()
    pygame.image.save(a.screen, path)


def merge_gif(path, t_max=110):
    a = app('Queen bee +30')
    region = pygame.Rect(340, 20, 372, 510)          # the part of the board where the action is
    frames, durations = [], []
    for t in range(t_max + 1):
        a.t = float(t)
        a.hits = []
        a.screen.fill(E.BG)
        a.draw_board()
        sub = a.screen.subsurface(region).copy()
        pygame.draw.rect(sub, E.PANEL, (8, 8, 150, 40), border_radius=6)
        sub.blit(a.f_big.render(f't = {t}', True, E.TEXT), (18, 12))
        d = a.trial.diff[t]
        s = a.f_body.render(f'{d} cells differ' if d else 'identical to the reference', True,
                            E.EXTRA if d else E.GOOD)
        pygame.draw.rect(sub, E.PANEL, (8, 52, s.get_width() + 20, 26), border_radius=6)
        sub.blit(s, (18, 56))
        img = Image.frombytes('RGB', sub.get_size(), pygame.image.tobytes(sub, 'RGB'))
        frames.append(img.quantize(colors=64, method=Image.Quantize.MEDIANCUT))
        durations.append(1400 if t in (57, 58) else 2500 if t == t_max else 70)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)


if __name__ == '__main__':
    screenshot('docs/explorer_blocks60.png', 'Blocks +60', 240)
    screenshot('docs/explorer_edit.png', 'Blocks +60', 0)
    screenshot('docs/explorer_eight.png', '8 gliders +1', 240)
    merge_gif('docs/queenbee30_merge.gif')
    pygame.quit()
    print('README images written to docs/')
