# Data dictionary

## `matias_2024_individual_embryo.xlsx`

The individual-embryo measurements underlying Matias FR, Groves I, Durrans J,
Herigstad M (2024), *Carbon monoxide affects early cardiac development in an
avian model*, Birth Defects Research 116(3):e2330,
[doi:10.1002/bdr2.2330](https://doi.org/10.1002/bdr2.2330). Obtained from the
authors of the original study with their permission. No new data were
collected for the re-analysis.

Fertilised eggs were incubated to embryonic day 9 under continuous exposure to
air or to CO at nominal concentrations of 3, 9 and 18 ppm, delivered without
breaching the shell (Garner et al., 2026). Chamber CO was measured
periodically through incubation, so realised exposure is known and departs
somewhat from the nominal target.

### Sheets

| Sheet | Use |
|-------|-----|
| `Sheet1` | The analysis input. All six egg batches are present. |
| `Sheet1 (2)` | An earlier working copy, retained for provenance. The ventricular-wall rows of one batch are absent, so **it must not be used for the analysis**. |

`co_cardiac_analysis.py` reads `Sheet1` explicitly.

### Layout of `Sheet1`

Row 1 holds the column names and row 2 a units/notes line; data begin on row 3.
The loader therefore reads with `header=0` and drops the first row.

| Col | Name | Loader name | Units | Notes |
|-----|------|-------------|-------|-------|
| A | batch # | `batch` | — | Egg batch, each a biological repeat. Batches 3–8. Used as the grouping factor for the random intercept. |
| B | CO | `CO` | ppm | **Two different quantities, depending on the endpoint — see below.** |
| C | Egg weight | `egg_wt` | g | Not modelled. |
| D | Embryo weight | `embryo_wt` | g | Used only to express heart weight on a relative basis (Table S1). |
| E | Stage | `stage` | HH | Hamburger–Hamilton stage. Not modelled. |
| F | Length | `length` | cm | Not modelled. |
| G | Ankle length | `ankle` | cm | Not modelled. |
| H | Toe length | `toe` | cm | Not modelled. |
| I | Heart weight | `heart_wt` | g | Converted to mg as `heart_mg`. n = 40. |
| J | Ventricular wall | `vwall` | µm | Mean of three sections, each measured three times. n = 35. |
| K | Ventricular wall SD | `vwall_sd` | µm | Within-embryo SD across the nine measurements. Not modelled. |
| L | Atrial wall | `awall` | µm | n = 16. |
| M | Atrial wall SD | `awall_sd` | µm | Not modelled. |
| N | Septum thickness | `septum` | µm | n = 17. |
| O | Septum thickness SD | `septum_sd` | µm | Not modelled. |

### The CO column holds two different things

This is the one trap in the dataset, and the analysis handles it explicitly.

* For the **ventricular wall** and **heart weight**, column B is the
  **measured** chamber CO for that embryo's batch-by-condition chamber. All
  embryos sharing a chamber share a value. These endpoints are modelled on the
  measured dose, with batch as a grouping factor.

* For the **septum** and **atrial wall**, column B holds the **target
  setpoints** (0, 1, 8 and 25 ppm), not measured CO. The targeting was out:
  realised exposure exceeded the lowest target and fell short of the two
  highest, so the setpoints match neither the nominal groups nor the measured
  concentrations. Mari Herigstad confirmed (16 November 2026) that these four
  groups are the air, 3, 9 and 18 ppm nominal groups, and that individual eggs
  cannot be matched to the ventricular-wall embryos.

  The analysis therefore maps each setpoint, in dose order, onto the measured
  group-mean CO of the corresponding nominal group:

  | Setpoint (ppm) | Mapped measured group mean (ppm) |
  |----------------|----------------------------------|
  | 0 | 0.00 |
  | 1 | 3.22 |
  | 8 | 7.46 |
  | 25 | 17.57 |

  This is more accurate than the target and puts every endpoint on the same
  measured-CO scale. These two endpoints carry no batch label, so they are
  fitted without a random intercept and their benchmark doses are group-level
  only, with wider uncertainty than the ventricular-wall estimate. The mapping
  lives in `SETPOINT_TO_MEASURED` in `co_cardiac_analysis.py`.

### Missing values

Every endpoint column is sparse: the septum and atrial wall were measured
later, on the same published material, for a subset of embryos. The loader
drops rows endpoint by endpoint rather than listwise, so each model uses every
embryo for which that endpoint exists.
