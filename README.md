# Carbon monoxide and cardiac development: a benchmark-dose re-analysis

Analysis code and data for the manuscript:

> **Benchmark doses and a diffusion-limited-growth account of low-level carbon
> monoxide effects on cardiac development in the chick embryo.**
> Joshua Durrans, Filipa R. Matias, Alexander G. Fletcher, Mari Herigstad.

A single, self-contained Python script (`co_cardiac_analysis.py`) reproduces
every figure and table in the paper from one data workbook. It fits
hierarchical Bayesian dose-response models to four cardiac endpoints, derives
benchmark doses as points of departure, translates ambient CO into embryonic
carboxyhaemoglobin, and runs the diffusion-limited-growth model of the
wall-thickness plateau.

This is a re-analysis of the individual-embryo measurements underlying
[Matias et al. (2024)](https://doi.org/10.1002/bdr2.2330). No new experiments
were performed. A companion study applying the same framework to human cells
is at [AlexFletcher/hird_2026_sublethal](https://github.com/AlexFletcher/hird_2026_sublethal).

## Repository contents

```
.
├── co_cardiac_analysis.py      # the analysis (loaders, models, figures, tables, CLI)
├── requirements.txt            # pip dependencies
├── environment.yml             # conda environment (recommended on Windows)
├── setup.cfg                   # flake8 style config (PEP 8, line length 99)
├── CITATION.cff                # how to cite this repository
├── LICENSE                     # MIT licence (code)
├── data/
│   ├── matias_2024_individual_embryo.xlsx   # individual-embryo measurements
│   ├── DATA_DICTIONARY.md                   # every column, and the CO-column trap
│   └── LICENSE                              # CC BY 4.0 licence (data)
└── outputs/
    ├── table_1_parameters.csv  # reference outputs, for checking reproduction
    ├── table_s1.csv
    └── selfcheck.csv
```

## What it produces

| Output | File | Needs model fit? |
|--------|------|------------------|
| Figure 1 — analysis schematic | `figure1_schematic.png` | no |
| Figure 2 — ventricular wall dose-response and BMD | `figure2_wall.png` | yes |
| Figure 3 — septum and atrial wall | `figure3_septum_atrial.png` | yes |
| Figure 4 — heart weight, non-monotonicity | `figure4_heart.png` | yes |
| Figure 5 — diffusion-limited growth of the wall | `figure5_diffusion.png` | no |
| Figure S1 — internal-dose sensitivity to *M* and *p*O₂ | `figureS1_internal_dose.png` | no |
| Table 1 — model parameters, with derived values | `table_1_parameters.csv` | no |
| Table S1 — heart-weight model weights | `table_s1.csv` | yes |
| Self-check against the manuscript | `selfcheck.csv` | yes |

Figure numbering matches the manuscript. Every figure is written three times
from the same draw: a 300-dpi `.png` (raster preview and submission) and
vector `.pdf` and `.svg` (for final production and hand-editing, with fonts
embedded). The table above lists the PNG names; the PDF and SVG carry the same
basenames.

## Install

With pip:

```bash
pip install -r requirements.txt
```

With conda (recommended on Windows, where it installs PyMC's compiler
toolchain cleanly):

```bash
conda env create -f environment.yml
conda activate co-cardiac
```

## Run

From the repository root:

```bash
python co_cardiac_analysis.py --all
```

That fits every model once (4 chains × 1500 draws after 3000 tuning
iterations — the production settings; roughly 6 minutes on two cores), caches
the posteriors, and writes all figures and tables to `outputs/`.

Rebuild individual pieces, reusing the cached fits:

```bash
python co_cardiac_analysis.py --figure 2
python co_cardiac_analysis.py --figure 1 5 S1          # the three that need no fit
python co_cardiac_analysis.py --table
python co_cardiac_analysis.py --selfcheck
python co_cardiac_analysis.py --refit --all            # force a fresh fit
python co_cardiac_analysis.py --help
```

Options: `--data PATH`, `--outdir DIR`, `--figure N [N ...]` (1–5, S1),
`--table`, `--selfcheck`, `--all`, `--refit`, `--draws`, `--tune`,
`--chains`, `--cores`, `--seed`.

### The fit cache

The first run that needs a fit samples each model and pickles the posterior
under `outputs/_cache/`, keyed on a hash of the data, priors, seed and sampler
settings. Later runs that only rebuild a figure or a table reuse the cache and
finish in seconds. The cache is invalidated automatically if you pass
`--refit`, change the data, or change `--draws/--tune/--chains`. These files
are git-ignored.

### Self-check

`--selfcheck` recomputes the headline numbers and prints them beside the
values reported in the manuscript, with a tolerance on each, writing
`selfcheck.csv`. Run it after any change of environment or PyMC version, and
before archiving a release.

## Reproducibility notes

* The production run used 4 chains × 1500 draws after 3000 tuning iterations,
  `target_accept = 0.99` for the hierarchical models and `0.95` for the
  non-hierarchical ones. Credible intervals are 90% equal-tailed. Model
  averaging is pseudo-BMA on PSIS-LOO, without the Bayesian bootstrap
  correction.
* **Known difference under newer libraries.** On PyMC 6.5.0 / ArviZ 1.3.0 the
  self-check reproduces 17 of its 19 quantities within tolerance, including
  every model weight, the septal benchmark doses, the heart-weight weights and
  the convexity probability. Two differ: the model-averaged ventricular-wall
  BMD(1SD) comes out at 4.5 ppm against the published 4.0, and its upper bound
  (BMDU) at 26.8 ppm against 19.0. The lower bound (BMDL 0.70 vs 0.74) and
  every per-shape weight are unchanged, so the qualitative conclusion — a
  saturating low-dose rise with a point of departure in the low single figures
  of ppm and a wide upper tail — is unaffected. The model-averaged BMD is a
  weighted mixture with a heavy upper tail, which is the quantity most
  sensitive to sampler version. Resolve this before submission, either by
  pinning the library versions used for the run of record or by updating the
  Results, and record the versions you used.
* Report your own versions with
  `python -c "import pymc, arviz; print(pymc.__version__, arviz.__version__)"`.
* The script pins BLAS to one thread per process before importing NumPy
  (standard for MCMC; it also avoids a sampler crash seen on some constrained
  systems).
* Design decisions encoded in the analysis (see Methods): dose is the
  *measured* chamber CO, not the nominal target; the ventricular wall and
  heart weight carry a non-centred egg-batch random intercept, the septum and
  atrial wall do not, because they carry no batch label; the septum and atrial
  wall are placed on the measured group-mean CO scale (see
  [`data/DATA_DICTIONARY.md`](data/DATA_DICTIONARY.md)); candidate shapes are
  linear, log-linear, Emax and Hill, with the log-linear evaluated as
  log(1 + *c*/*c*₀) so that it stays defined at zero dose.
* Symbol convention, matching the manuscript: the heart-weight growth-restriction
  pair is (*S*, *K*ₛ) and the compensatory-hypertrophy pair is (*R*, *K*ᵣ).
  *D* is reserved for the oxygen diffusivity in the diffusion-limited-growth
  model, where only the lumped combination *k* = *V*/(2*D*) is identifiable.
* Figure 5 is illustrative rather than fitted: its parameters are listed in
  `DIFF` at the top of the figure's section, and the observed points are
  derived from the data at run time rather than hardcoded.

## Data

See [`data/DATA_DICTIONARY.md`](data/DATA_DICTIONARY.md) for a description of
every column — in particular the CO column, which holds measured chamber
concentrations for two endpoints and target setpoints for the other two.

## Citing

If you use this code or data, please cite the manuscript (above) and this
repository — see [`CITATION.cff`](CITATION.cff). On archiving a release to
Zenodo you will receive a DOI; add it to `CITATION.cff` and to the
manuscript's data-availability statement.

## Licence

This repository is dual-licensed:

- **Code** (`co_cardiac_analysis.py`) — MIT Licence (see [`LICENSE`](LICENSE)).
- **Data** (`data/`) — Creative Commons Attribution 4.0 International, CC BY
  4.0 (see [`data/LICENSE`](data/LICENSE)), redistributed with the permission
  of the authors of the original study.

Copyright is held by the University of Sheffield and Sheffield Hallam
University (the authors' institutions).

## Contact

Alexander G. Fletcher — a.g.fletcher@sheffield.ac.uk
