# Levels by Construction

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25080519.svg)](https://doi.org/10.5281/zenodo.25080519)

Code, data, patterns and an interactive explorer for the preprint
*Levels by Construction: Modules, Deadlines and Phase Composition in Glider Syntheses of Conway's Game of
Life* by Gian Luca Bailo ([`paper/main.pdf`](paper/main.pdf); Zenodo, doi:[10.5281/zenodo.25080519](https://doi.org/10.5281/zenodo.25080519)).

In a glider synthesis, some subsets of gliders first build a persistent object, such as a block or an
oscillator. Once built, a still life keeps no record of when it was built. Its builders can therefore
arrive late, up to a deadline, and the construction still succeeds. An oscillator of period p accepts
only delays that are multiples of p. The paper turns this into a predictor. The predictor finds these
modules automatically and measures their deadlines. It then predicts the outcome of a perturbation from
the modules alone, without running the full perturbed synthesis. The paper also maps where this
description fails.

![The explorer: block pair delayed by 60 generations](docs/explorer_blocks60.png)

## Try it

Python 3.10 or later:

    git clone https://github.com/dexmac221/levels-by-construction.git
    cd levels-by-construction
    pip install -r requirements.txt -r requirements-gui.txt
    python explorer.py

Use the explorer in four steps:

1. Change when each glider arrives. Drag a glider back along its path, or use the arrow keys.
2. Read what the predictor expects.
3. Run the real simulation to t = 240, the observation time used in the paper.
4. Compare the outcome with the prediction.

The explorer shows two versions of the predictor. The level predictor (v1) is the one behind the paper's
Table 1. The second version (v3) adds the construction-site check. Press **H** in the explorer for help.

The explorer calls the same engine (`gosper_experiment.py`) and predictor (`livelli.py`) as the paper,
so its numbers are the paper's numbers. Only the explorer needs `pygame-ce`; classic `pygame` 2 also
works. Everything else needs only NumPy, SciPy and scikit-learn.

### What to try

| Preset | What happens |
|---|---|
| Blocks +60 | Block pair (0,1) arrives 60 generations late. The block absorbs the delay and the gun forms; from generation 69 on the run is identical to the reference. v1 predicts this correctly. v3 vetoes it wrongly, as the paper reports. |
| Blocks +61 | One generation more. The block forms after its deadline and the gun fails. |
| Offset 20 | Only glider 1 is 20 generations late. A different collision builds the same block in the same place. The predictor finds this by simulating the pair alone. |
| Queen bee +30 | The first queen bee is one gun period late. No module explains this, so the predictor says *no gun*. Yet two transients merge, and the run equals the reference from generation 58 on (Section 7 of the paper). |
| Glider 5 +1 | Glider 5 belongs to no module, and a single generation of delay breaks the gun. |
| 8 gliders +1 | The 8-glider synthesis of the same gun has no persistent intermediate. Every delay tested breaks it. |
| Random | A random configuration: guess the outcome, then run it. |

<p align="center">
  <img src="docs/explorer_edit.png" width="49%" alt="Editing: block pair (0,1) moved back along its path by 60 generations">
  <img src="docs/explorer_eight.png" width="49%" alt="The 8-glider synthesis with one glider delayed by one generation: no gun">
</p>

*Left:* block pair (0,1) moved back along its path by 60 generations, before the run. The rails show how
far each glider was moved, and the timeline shows when the block forms against its deadline. *Right:*
the 8-glider synthesis with one glider one generation late, at t = 240. Orange cells exist only in this
run and blue cells only in the reference run: the gun never forms.

<p align="center">
  <img src="docs/queenbee30_merge.gif" alt="Queen bee delayed by 30: the run merges with the reference at generation 58">
</p>

The first queen bee is 30 generations late. Until t = 57 the run differs from the reference; from t = 58
on, every cell is the same. No module explains this, and the predictor says *no gun*.

Press **X** to export the current configuration as an RLE file for [Golly](https://golly.sourceforge.io/).

## Check the key numbers

    python tests/test_key_numbers.py

This takes about 3 seconds and checks the following numbers from the paper:

- the module deadlines (D = 62 and D = 67);
- the 168 common block-pair delays, with 0 prediction errors and tolerances of 60 and 65 generations;
- the offset-20 exception;
- the queen-bee merge: 2 cells differ at t = 57, and the run is identical to the reference from t = 58
  to t = 400;
- the failure of every other offset in [−60, 60];
- the fragility of the 8-glider synthesis.

It also checks that the explorer agrees with the paper code. The same checks run on every push (GitHub
Actions).

## Reproduce the paper

Run these from the repository root:

    python gosper_experiment.py                                       # first stage (~20 s)
    python intermedio.py && python segnale.py && python sincronizzazione.py
    python blocchi.py && python eccezione.py && python controllo.py
    python moduli.py                                                  # ~7 s
    python oscillatore.py                                             # ~90 s
    python catena.py                                                  # ~3 min
    python finestra.py                                                # ~3 s
    python cerca_tre_glider.py && python cerca_tre_glider.py 10 120 sintesi_tre_glider_estesa.csv
    python scala_periodi.py 3 && python scala_periodi.py 15 sintesi_tre_glider_estesa.csv
    python paper/figure.py
    cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main

All CSV files regenerate byte for byte; this was checked for the original pipeline. Predictions and
protocols (`previsioni_*.csv`, `protocollo_*.txt`) were written **before** the perturbed runs. Run the
scripts in a terminal to see live tables, or set `LIVE=0` to turn them off.

## Contents

| Path | What it is |
|---|---|
| `explorer.py` | interactive explorer (pygame) |
| `tests/test_key_numbers.py` | checks of the paper's key numbers |
| `docs/` | images for this README; `python docs/make_images.py` regenerates them with the explorer |
| `paper/main.pdf`, `paper/main.tex`, `paper/refs.bib`, `paper/fig/` | the preprint, its sources and figures |
| `paper/figure.py` | regenerates every figure and RLE file from the result files |
| `paper/rle/*.rle` | key patterns for Golly |
| `gosper_experiment.py` | Life engine (bit-parallel B3/S23 on a 192×192 board), RLE sources, first-stage experiment |
| `livelli.py` | single-level predictor (modules, deadlines, effective period) |
| `gerarchia.py` | nested levels and prediction by composition |
| `moduli.py` | Gosper gun tests (10- and 8-glider syntheses) |
| `oscillatore.py` | 16 three-glider recipes with period-2 intermediates |
| `catena.py` | chain: blocks → gun core (p30) → consumer glider |
| `cerca_tre_glider.py` | deterministic search for three-glider syntheses of p3 and p15 oscillators |
| `scala_periodi.py` | a consumer reading a blinker and a p3 or p15 oscillator |
| `finestra.py` | the windowed-level hypothesis and the queen-bee delay by one gun period |
| `intermedio.py`, `segnale.py`, `sincronizzazione.py`, `blocchi.py`, `eccezione.py`, `controllo.py` | earlier pipeline (frozen time-zero rule, substitutions, independent dense-array check) |
| `vista.py` | live terminal tables (no effect on results) |
| `*.csv`, `*.txt` | predictions, protocols and results |

Identifiers and file names in the research code are in Italian, the project's working language. The paper
and the explorer are in English. Glossary:

| Italian | English |
|---|---|
| *modulo* | module |
| *scadenza* | deadline |
| *periodo efficace* | effective period |
| *cantiere* | construction site |
| *previsione* | prediction |
| *esito* | outcome |
| *ritardo*, *scarto* | delay, shift |

## Licence

- **Code** (`*.py`): MIT licence, see [`LICENSE`](LICENSE).
- **Text, figures, data and patterns**: Creative Commons Attribution 4.0 International (CC BY 4.0), see
  [`LICENSE-CC-BY-4.0.txt`](LICENSE-CC-BY-4.0.txt).

The archive deposited on Zenodo with the preprint releases all of its content, code included, under
CC BY 4.0. The MIT grant for the code in this repository is an additional permission.

The 10- and 8-glider syntheses of the Gosper gun come from public pattern collections and are credited
in the paper. The first is Fig. 5.4 of Johnston & Greene, *Conway's Game of Life: Mathematics and
Construction* (2022). The second is `gosperglidergun_synth.rle` from the
[copy.sh pattern collection](https://copy.sh/life/examples/gosperglidergun_synth.rle).

## Citation

Please cite the preprint: doi:[10.5281/zenodo.25080519](https://doi.org/10.5281/zenodo.25080519).

    @misc{bailo2026levels,
      author    = {Bailo, Gian Luca},
      title     = {Levels by Construction: Modules, Deadlines and Phase Composition
                   in Glider Syntheses of Conway's Game of Life},
      year      = {2026},
      publisher = {Zenodo},
      doi       = {10.5281/zenodo.25080519},
      url       = {https://doi.org/10.5281/zenodo.25080519},
      note      = {Preprint}
    }

## AI assistance

The research code, the paper and this explorer were developed with AI assistance under the author's
direction. The paper's AI-use statement gives the details. The author checked the results and is
responsible for them.
