"""
co_cardiac_analysis.py
======================
Single, self-contained script that reproduces every quantitative figure and
table in the manuscript:

    Benchmark doses and a diffusion-limited-growth account of low-level carbon
    monoxide effects on cardiac development in the chick embryo.
    Joshua Durrans, Filipa R. Matias, Alexander G. Fletcher, Mari Herigstad.

It re-analyses the individual-embryo measurements underlying Matias et al.
(2024, Birth Defects Research, doi:10.1002/bdr2.2330). No new data are used.

Run from the repository root:

    python co_cardiac_analysis.py --all

That fits every dose-response model once in PyMC with the No-U-Turn sampler
(4 chains x 1500 draws after 3000 tuning iterations, target_accept = 0.99),
caches each posterior under the output folder, and writes all figures and
tables to outputs/. Later runs reuse the cache and finish in seconds.

Figure numbering matches the manuscript:

    Figure 1   analysis schematic                         (no model fit)
    Figure 2   ventricular wall dose-response and BMD     (fit)
    Figure 3   septum and atrial wall                     (fit)
    Figure 4   heart weight, non-monotonicity             (fit)
    Figure 5   diffusion-limited growth of the wall       (no model fit)
    Figure S1  internal-dose sensitivity to M and pO2     (no model fit)

Every figure is written three times from the same draw: a 300-dpi .png and
vector .pdf and .svg with fonts embedded.

Design rules enforced here (see the manuscript Methods):
  * Font Arial, falling back to Liberation Sans (metric-identical).
  * Figures authored at 6.5 in wide and inserted 1:1, so every text element
    renders at >= 9 pt in the manuscript.
  * Multi-panel figures carry bold uppercase (A), (B) labels.
  * Colour is colour-blind safe (Okabe-Ito qualitative, viridis sequential)
    and never the only cue: line style and marker shape are redundant with it.

"""
import os
# Pin BLAS to one thread per process before NumPy is imported. Standard for
# MCMC, and it avoids a sampler crash seen on some constrained systems.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse            # noqa: E402
import hashlib             # noqa: E402
import json                # noqa: E402
import pickle              # noqa: E402
import sys                 # noqa: E402
import warnings            # noqa: E402

import numpy as np         # noqa: E402
import pandas as pd        # noqa: E402
import matplotlib          # noqa: E402
matplotlib.use("Agg")      # noqa: E402
import matplotlib as mpl                      # noqa: E402
import matplotlib.pyplot as plt               # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch   # noqa: E402
from scipy.special import logsumexp           # noqa: E402

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans",
                        "DejaVu Sans"],
    "pdf.fonttype": 42, "ps.fonttype": 42,     # editable text in vector output
    "svg.fonttype": "none",
    "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "lines.linewidth": 1.8,
})
WIDTH = 6.5                     # inches; full text width, figures inserted 1:1

# Okabe-Ito colour-blind-safe qualitative palette
OI = dict(blue="#0072B2", orange="#E69F00", green="#009E73", verm="#D55E00",
          sky="#56B4E9", purple="#CC79A7", yellow="#F0E442",
          black="#000000", grey="#7F7F7F")
# Dose-response shapes: distinct hue AND distinct dash (redundant encoding)
SHAPE = {"linear":     (OI["blue"],   "-"),
         "log-linear": (OI["orange"], (0, (5, 2))),
         "Emax":       (OI["green"],  (0, (3, 1, 1, 1))),
         "Hill":       (OI["purple"], (0, (1, 1)))}
MEANMARK = OI["verm"]
DATACOL = "#333333"

# ---------------------------------------------------------------------------
# Physical constants for the internal-dose (Haldane) translation
# ---------------------------------------------------------------------------
PTOT = 760.0            # total pressure, mmHg
M_HALD = 220.0          # Haldane affinity constant, human value
PO2_EMB = 60.0          # arterialised oxygen tension, embryo, mmHg
PO2_AD = 95.0           # arterialised oxygen tension, adult, mmHg
M_LO, M_HI = 135.0, 250.0        # vertebrate range (Delvau et al. 2019)
PO2_LO, PO2_HI = 45.0, 90.0      # plausible embryonic arterialised range
COHB_ENDOGENOUS = 0.8            # percentage points


def cohb(ppm, M=M_HALD, pO2=PO2_EMB):
    """Steady-state COHb (%) from ambient CO (ppm) by the Haldane relation."""
    pco = np.asarray(ppm, dtype=float) * 1e-6 * PTOT
    return 100.0 * M * pco / (M * pco + pO2)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
COLUMNS = ["batch", "CO", "egg_wt", "embryo_wt", "stage", "length", "ankle",
           "toe", "heart_wt", "vwall", "vwall_sd", "awall", "awall_sd",
           "septum", "septum_sd"]

# The septum and atrial-wall rows carry target setpoints (0, 1, 8, 25 ppm),
# not measured CO: the targeting was out, so realised exposure exceeded the
# lowest target and fell short of the two highest. Mari Herigstad confirmed
# (16 Nov 2026) that the four groups are the air, 3, 9 and 18 ppm nominal
# groups and that individual eggs cannot be matched across endpoints. We map
# each setpoint, in dose order, onto the measured group-mean CO of the
# corresponding nominal group, which is more accurate than the target and puts
# every endpoint on the same measured-CO scale.
SETPOINT_TO_MEASURED = {0.0: 0.0, 1.0: 3.22, 8.0: 7.46, 25.0: 17.57}


def load_data(path):
    """Read the individual-embryo workbook and return a tidy frame."""
    df = pd.read_excel(path, sheet_name="Sheet1", header=0).iloc[1:]
    df = df.reset_index(drop=True)
    df.columns = COLUMNS
    for c in COLUMNS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["heart_mg"] = df["heart_wt"] * 1000.0
    return df


def wall_arrays(df):
    """Ventricular wall: per-embryo measured CO, thickness and batch index."""
    d = df.dropna(subset=["vwall"]).copy()
    C = d["CO"].to_numpy(float)
    Y = d["vwall"].to_numpy(float)
    _, binv = np.unique(d["batch"].to_numpy(), return_inverse=True)
    return C, Y, binv, int(binv.max() + 1)


def heart_arrays(df):
    """Heart weight (mg): per-embryo measured CO, weight and batch index."""
    d = df.dropna(subset=["heart_mg"]).copy()
    C = d["CO"].to_numpy(float)
    Y = d["heart_mg"].to_numpy(float)
    _, binv = np.unique(d["batch"].to_numpy(), return_inverse=True)
    return C, Y, binv, int(binv.max() + 1)


def grouped_arrays(df, col):
    """Septum or atrial wall: group-mean CO (recoded) and per-embryo values."""
    d = df.dropna(subset=[col]).copy()
    C = np.array([SETPOINT_TO_MEASURED[c] for c in d["CO"].to_numpy(float)])
    return C, d[col].to_numpy(float)


def wall_group_summary(df):
    """Observed ventricular-wall group means, used by Figure 5."""
    C, Y, _, _ = wall_arrays(df)
    edges = [(C == 0), (C > 0) & (C < 6), (C >= 6) & (C < 12), (C >= 12)]
    ppm = np.array([C[g].mean() for g in edges])
    mean = np.array([Y[g].mean() for g in edges])
    se = np.array([Y[g].std(ddof=1) / np.sqrt(g.sum()) for g in edges])
    return ppm, mean, se


# ---------------------------------------------------------------------------
# Dose-response shapes, model averaging and benchmark doses
# ---------------------------------------------------------------------------
def f_lin(c, sp):
    return sp[0] + sp[1] * c


def f_log(c, sp):
    return sp[0] + sp[1] * np.log1p(c)


def f_emax(c, sp):
    E = np.exp(sp[1]); EC = np.exp(sp[2])
    return sp[0] + E * c / (EC + c)


def f_hill(c, sp):
    E = np.exp(sp[1]); EC = np.exp(sp[2]); h = np.exp(sp[3])
    return sp[0] + E * c ** h / (EC ** h + c ** h)


FSHAPE = {"linear": f_lin, "log-linear": f_log, "Emax": f_emax, "Hill": f_hill}
NSP = {"linear": 2, "log-linear": 2, "Emax": 3, "Hill": 4}


def bmd(name, ch, rho):
    """Benchmark dose per posterior draw, in closed form for each shape."""
    if name == "linear":
        b = ch[:, 1]
        return np.where(b > 0, rho / np.where(b > 0, b, np.nan), np.inf)
    if name == "log-linear":
        b = ch[:, 1]
        return np.where(b > 0, np.expm1(rho / np.where(b > 0, b, np.nan)), np.inf)
    if name == "Emax":
        E = np.exp(ch[:, 1]); EC = np.exp(ch[:, 2])
        return np.where(E > rho, EC * rho / (E - rho), np.inf)
    E = np.exp(ch[:, 1]); EC = np.exp(ch[:, 2]); h = np.exp(ch[:, 3])
    return np.where(E > rho, EC * (rho / (E - rho)) ** (1.0 / h), np.inf)


def summ(x):
    """Posterior 5th, 50th and 95th percentiles, ignoring non-finite draws."""
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    return np.percentile(x, [5, 50, 95]) if len(x) else np.array([np.nan] * 3)


def model_average(res, W, rho, rng, n=40000):
    """Mixture of per-shape BMD posteriors, weighted by pseudo-BMA weight."""
    parts = []
    for name, ch in res.items():
        b = bmd(name, ch, rho)
        b = b[np.isfinite(b)]
        nk = int(round(W[name] * n))
        if nk > 0 and len(b):
            parts.append(rng.choice(b, nk, replace=True))
    return np.concatenate(parts) if parts else np.array([np.inf])




# ===========================================================================
# Bayesian inference (PyMC / NUTS)
# ===========================================================================
# Non-centred batch random effects (tau * z, z ~ N(0,1)) keep the
# hierarchical funnel well conditioned for NUTS. target_accept is raised for
# the hierarchical models, which are the one place divergences can appear.
#
# Posterior draws are returned in the column layout the closed-form BMD
# helpers and the mean functions above expect:
#     linear      [a0, b]
#     log-linear  [a0, b]
#     Emax        [a0, logE, logEC]
#     Hill        [a0, logE, logEC, logh]
# The heart-weight shapes carry their own natural-parameter columns.
#
# Symbol note: the growth-restriction pair is (S, K_s) and the compensatory-
# hypertrophy pair is (R, K_r), matching the manuscript. D is reserved for
# the oxygen diffusivity in the diffusion-limited-growth model (Figure 5).
# ---------------------------------------------------------------------------
DRAWS, TUNE, CHAINS = 1500, 3000, 4
TA_HIER, TA_FLAT = 0.99, 0.95
EPS = 1e-6              # guards c**h at the control dose (c = 0) for gradients
CACHE_VERSION = "nuts-1"

_OPTS = dict(draws=DRAWS, tune=TUNE, chains=CHAINS, cores=1,
             cache_dir=None, no_cache=False)


def _sample(seed, target_accept):
    import pymc as pm
    return pm.sample(draws=_OPTS["draws"], tune=_OPTS["tune"],
                     chains=_OPTS["chains"], cores=_OPTS["cores"],
                     random_seed=seed, target_accept=target_accept,
                     progressbar=False, idata_kwargs={"log_likelihood": True},
                     compute_convergence_checks=False)


def _key(tag, seed, ta, parts):
    h = hashlib.sha256()
    h.update(f"{CACHE_VERSION}|{tag}|{seed}|{ta}|"
             f"{_OPTS['draws']}|{_OPTS['tune']}|{_OPTS['chains']}".encode())
    for p in parts:
        if isinstance(p, np.ndarray):
            a = np.ascontiguousarray(p)
            h.update(f"{a.dtype}|{a.shape}".encode())
            h.update(a.tobytes())
        else:
            h.update(repr(p).encode())
    return h.hexdigest()[:16]


def _load_or_sample(key, sample_fn):
    """Load a pickled posterior, or sample and cache it. The cache key hashes
    the data, priors, seed and sampler settings, so a re-run loads the
    posterior instead of resampling. A load failure (say after a library
    upgrade) is caught and the fit simply reruns."""
    cdir = _OPTS["cache_dir"]
    path = os.path.join(cdir, key + ".pkl") if cdir else None
    if path and not _OPTS["no_cache"] and os.path.exists(path):
        try:
            with open(path, "rb") as f:
                return pickle.load(f)
        except Exception:
            pass                      # stale or unreadable cache: refit
    idata = sample_fn()
    if path and not _OPTS["no_cache"]:
        try:
            os.makedirs(cdir, exist_ok=True)
            tmp = path + ".tmp"
            with open(tmp, "wb") as f:
                pickle.dump(idata, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, path)     # atomic: an interrupted write leaves no half file
        except Exception:
            pass
    return idata


def _run(tag, seed, ta, key_parts, cols, vn, build):
    """Load a cached fit or sample it, then return (ch, idata, diag, vn)."""
    import pymc as pm
    key = _key(tag, seed, ta, key_parts)

    def sample_fn():
        with pm.Model():
            build()
            return _sample(seed, ta)

    idata = _load_or_sample(key, sample_fn)
    return _stack(idata, cols), idata, diagnostics(idata, vn), vn


def _stack(idata, cols):
    """Flatten the posterior over (chain, draw) and stack the named columns as
    an (S, p) array. A column is a name ('a0') or a ('log', name) tuple, which
    takes the log of a positive random variable."""
    post = idata.posterior
    out = []
    for c in cols:
        if isinstance(c, tuple) and c[0] == "log":
            out.append(np.log(np.asarray(post[c[1]]).reshape(-1)))
        else:
            out.append(np.asarray(post[c]).reshape(-1))
    return np.column_stack(out)


def _loo_field(loo, *names):
    """Read a field from an ArviZ LOO result across ArviZ versions."""
    for n in names:
        if hasattr(loo, n):
            return getattr(loo, n)
        try:
            return loo[n]
        except Exception:
            continue
    raise KeyError(names)


def diagnostics(idata, var_names):
    """Max split-R-hat and min bulk/tail ESS over var_names, the divergence
    count, the max Pareto-k, and elpd_loo."""
    import arviz as az
    rh = az.rhat(idata, var_names=var_names)
    eb = az.ess(idata, var_names=var_names, method="bulk")
    et = az.ess(idata, var_names=var_names, method="tail")
    maxrhat = max(float(np.asarray(rh[v]).max()) for v in var_names)
    minbulk = min(float(np.asarray(eb[v]).min()) for v in var_names)
    mintail = min(float(np.asarray(et[v]).min()) for v in var_names)
    ndiv = int(np.asarray(idata.sample_stats["diverging"]).sum())
    loo = az.loo(idata, pointwise=True)
    try:
        pk = float(np.nanmax(np.asarray(_loo_field(loo, "pareto_k"))))
    except Exception:
        pk = np.nan
    return dict(rhat=maxrhat, ess_bulk=minbulk, ess_tail=mintail,
                divergences=ndiv, pareto_k=pk,
                elpd_loo=float(_loo_field(loo, "elpd", "elpd_loo")))


# ---------------------------------------------------------------------------
# Hierarchical dose-response (ventricular wall, Figure 2)
# ---------------------------------------------------------------------------
def fit_hier(shape, C, Y, binv, K, a0_mu, a0_sd, sigma_sc, tau_sc, seed,
             slope_sd_lin=20.0, slope_sd_log=100.0, emax_sc=250.0,
             ec_lo=0.1, ec_hi=500.0, h_sd=0.5):
    """One hierarchical fit. `shape` in {linear, log-linear, Emax, Hill}."""
    import pymc as pm
    import pytensor.tensor as pt
    Clog = np.log1p(C)
    COLS = {"linear":     (["a0", "b"], ["a0", "b", "sigma", "tau"]),
            "log-linear": (["a0", "b"], ["a0", "b", "sigma", "tau"]),
            "Emax":       (["a0", ("log", "E"), "logEC"],
                           ["a0", "E", "logEC", "sigma", "tau"]),
            "Hill":       (["a0", ("log", "E"), "logEC", "logh"],
                           ["a0", "E", "logEC", "logh", "sigma", "tau"])}
    cols, vn = COLS[shape]

    def build():
        a0 = pm.Normal("a0", a0_mu, a0_sd)
        sigma = pm.HalfNormal("sigma", sigma_sc)
        tau = pm.HalfNormal("tau", tau_sc)
        z = pm.Normal("z", 0.0, 1.0, shape=K)
        re = tau * z[binv]
        if shape == "linear":
            b = pm.Normal("b", 0.0, slope_sd_lin); mean = a0 + b * C
        elif shape == "log-linear":
            b = pm.Normal("b", 0.0, slope_sd_log); mean = a0 + b * Clog
        elif shape == "Emax":
            E = pm.HalfNormal("E", emax_sc)
            logEC = pm.Uniform("logEC", np.log(ec_lo), np.log(ec_hi))
            mean = a0 + E * C / (pt.exp(logEC) + C)
        elif shape == "Hill":
            E = pm.HalfNormal("E", emax_sc)
            logEC = pm.Uniform("logEC", np.log(ec_lo), np.log(ec_hi))
            logh = pm.Normal("logh", 0.0, h_sd)
            EC = pt.exp(logEC); h = pt.exp(logh); Cp = C + EPS
            mean = a0 + E * Cp ** h / (EC ** h + Cp ** h)
        else:
            raise ValueError(shape)
        pm.Normal("y", mu=mean + re, sigma=sigma, observed=Y)

    key_parts = [shape, C, Y, binv, K, a0_mu, a0_sd, sigma_sc, tau_sc,
                 slope_sd_lin, slope_sd_log, emax_sc, ec_lo, ec_hi, h_sd]
    return _run(f"hier:{shape}", seed, TA_HIER, key_parts, cols, vn, build)


def fit_hier_emax_prior(C, Y, binv, K, a0_sd, emax_sc, ec_prior, seed):
    """Prior-sensitivity Emax fit for the wall (Figure 2B). `ec_prior` is None
    for the base log-uniform EC50, or (mean, sd) for a normal prior on logEC."""
    import pymc as pm
    import pytensor.tensor as pt
    cols = ["a0", ("log", "E"), "logEC"]
    vn = ["a0", "E", "logEC", "sigma", "tau"]

    def build():
        a0 = pm.Normal("a0", 400.0, a0_sd)
        sigma = pm.HalfNormal("sigma", 80.0)
        tau = pm.HalfNormal("tau", 60.0)
        z = pm.Normal("z", 0.0, 1.0, shape=K)
        E = pm.HalfNormal("E", emax_sc)
        if ec_prior is None:
            logEC = pm.Uniform("logEC", np.log(0.1), np.log(500.0))
        else:
            logEC = pm.Normal("logEC", ec_prior[0], ec_prior[1])
        mean = a0 + E * C / (pt.exp(logEC) + C) + tau * z[binv]
        pm.Normal("y", mu=mean, sigma=sigma, observed=Y)

    key_parts = ["emax_prior", C, Y, binv, K, a0_sd, emax_sc, repr(ec_prior)]
    ch, idata, diag, _ = _run("hier:emax_prior", seed, TA_HIER, key_parts,
                              cols, vn, build)
    return ch, idata, diag


# ---------------------------------------------------------------------------
# Heart weight (Figure 4)
# ---------------------------------------------------------------------------
def fit_heart(shape, C, Y, binv, K, seed):
    """Heart-weight model. `shape` in {null, monotonic, quadratic,
    competing-process}. Columns: null [a0]; monotonic [a0, logS, logKs];
    quadratic [a0, b1, b2]; competing-process [a0, logS, logKs, logR, logKr]."""
    import pymc as pm
    import pytensor.tensor as pt
    x = np.log1p(C)
    COLS = {"null":      (["a0"], ["a0", "sigma", "tau"]),
            "monotonic": (["a0", ("log", "S"), "logKs"],
                          ["a0", "S", "logKs", "sigma", "tau"]),
            "quadratic": (["a0", "b1", "b2"],
                          ["a0", "b1", "b2", "sigma", "tau"]),
            "competing-process": (["a0", ("log", "S"), "logKs",
                                   ("log", "R"), "logKr"],
                                  ["a0", "S", "logKs", "R", "logKr",
                                   "sigma", "tau"])}
    cols, vn = COLS[shape]

    def build():
        a0 = pm.Normal("a0", 24.0, 6.0)
        sigma = pm.HalfNormal("sigma", 6.0)
        tau = pm.HalfNormal("tau", 4.0)
        z = pm.Normal("z", 0.0, 1.0, shape=K)
        re = tau * z[binv]
        if shape == "null":
            mean = a0 + 0.0 * C
        elif shape == "monotonic":
            S = pm.HalfNormal("S", 15.0)
            logKs = pm.Uniform("logKs", np.log(0.1), np.log(500.0))
            mean = a0 - S * C / (pt.exp(logKs) + C)
        elif shape == "quadratic":
            b1 = pm.Normal("b1", 0.0, 8.0); b2 = pm.Normal("b2", 0.0, 5.0)
            mean = a0 + b1 * x + b2 * x * x
        elif shape == "competing-process":
            S = pm.HalfNormal("S", 15.0)
            logKs = pm.Uniform("logKs", np.log(0.1), np.log(500.0))
            R = pm.HalfNormal("R", 15.0)
            # K_r carries an informative prior centred on the ventricular-wall
            # EC50 (see the manuscript Methods).
            logKr = pm.Normal("logKr", np.log(4.0), 0.6)
            mean = (a0 - S * C / (pt.exp(logKs) + C)
                    + R * C / (pt.exp(logKr) + C))
        else:
            raise ValueError(shape)
        pm.Normal("y", mu=mean + re, sigma=sigma, observed=Y)

    key_parts = [shape, C, Y, binv, K]
    return _run(f"heart:{shape}", seed, TA_HIER, key_parts, cols, vn, build)


# ---------------------------------------------------------------------------
# Non-hierarchical dose-response (septum and atrial wall, Figure 3)
# ---------------------------------------------------------------------------
def fit_flat(shape, C, Y, ctrl, seed):
    """Non-hierarchical fit (residual scale only), on the grouped dose.
    `shape` in {linear, log-linear, Emax, Hill, quad, null}."""
    import pymc as pm
    import pytensor.tensor as pt
    ac = abs(ctrl); x = np.log1p(C); sig_sc = Y.std() * 1.5
    COLS = {"null":       (["a0"], ["a0", "sigma"]),
            "linear":     (["a0", "b"], ["a0", "b", "sigma"]),
            "log-linear": (["a0", "b"], ["a0", "b", "sigma"]),
            "Emax":       (["a0", ("log", "E"), "logEC"],
                           ["a0", "E", "logEC", "sigma"]),
            "Hill":       (["a0", ("log", "E"), "logEC", "logh"],
                           ["a0", "E", "logEC", "logh", "sigma"]),
            "quad":       (["a0", "b1", "b2"], ["a0", "b1", "b2", "sigma"])}
    cols, vn = COLS[shape]

    def build():
        sigma = pm.HalfNormal("sigma", sig_sc)
        if shape == "null":
            a0 = pm.Normal("a0", ctrl, ac); mean = a0 + 0.0 * C
        else:
            a0 = pm.Normal("a0", ctrl, 0.5 * ac + 1e-9)
            if shape == "linear":
                b = pm.Normal("b", 0.0, ac); mean = a0 + b * C
            elif shape == "log-linear":
                b = pm.Normal("b", 0.0, ac); mean = a0 + b * x
            elif shape == "Emax":
                E = pm.HalfNormal("E", 2 * ac + 1.0)
                logEC = pm.Uniform("logEC", np.log(0.05), np.log(500.0))
                mean = a0 + E * C / (pt.exp(logEC) + C)
            elif shape == "Hill":
                E = pm.HalfNormal("E", 2 * ac + 1.0)
                logEC = pm.Uniform("logEC", np.log(0.05), np.log(500.0))
                logh = pm.Normal("logh", 0.0, 0.5)
                EC = pt.exp(logEC); h = pt.exp(logh); Cp = C + EPS
                mean = a0 + E * Cp ** h / (EC ** h + Cp ** h)
            elif shape == "quad":
                b1 = pm.Normal("b1", 0.0, 2 * ac); b2 = pm.Normal("b2", 0.0, ac)
                mean = a0 + b1 * x + b2 * x * x
            else:
                raise ValueError(shape)
        pm.Normal("y", mu=mean, sigma=sigma, observed=Y)

    key_parts = [shape, C, Y, ctrl]
    return _run(f"flat:{shape}", seed, TA_FLAT, key_parts, cols, vn, build)


# ---------------------------------------------------------------------------
# PSIS-LOO pseudo-BMA weights over a set of fitted posteriors
# ---------------------------------------------------------------------------
def loo_weights(idata_dict):
    """Pseudo-BMA (PSIS-LOO) weights and per-model elpd_loo: the softmax-of-
    elpd recipe, on LOO rather than WAIC. Returns (weights, elpd)."""
    import arviz as az
    try:
        cmp = az.compare(idata_dict, method="pseudo-BMA")
        weights = {k: float(cmp.loc[k, "weight"]) for k in idata_dict}
        elpd = {k: float(cmp.loc[k, "elpd"]) for k in idata_dict}
        return weights, elpd
    except Exception:
        # Fallback for ArviZ versions whose compare() signature differs.
        elpd = {}
        for k, idata in idata_dict.items():
            elpd[k] = float(_loo_field(az.loo(idata), "elpd", "elpd_loo"))
        vals = np.array([elpd[k] for k in idata_dict])
        w = np.exp(vals - logsumexp(vals))
        return {k: float(wi) for k, wi in zip(idata_dict, w)}, elpd


# ===========================================================================
# Figure helpers
# ===========================================================================
def add_panels(fig, axes, letters):
    """Bold uppercase (A), (B) just outside the top-left of each axes."""
    fig.canvas.draw()
    for ax, L in zip(axes, letters):
        bb = ax.get_position()
        fig.text(max(bb.x0 - 0.050, 0.002), min(bb.y1 + 0.030, 0.985),
                 f"({L})", fontsize=11, fontweight="bold", va="bottom",
                 ha="left")


def finish(fig, stem, height, outdir, axes=None, letters=None):
    """Write one figure as 300-dpi PNG plus vector PDF and SVG."""
    fig.set_size_inches(WIDTH, height)
    fig.tight_layout()
    if axes is not None:
        add_panels(fig, axes, letters)
    for ext in ("png", "pdf", "svg"):
        # no bbox_inches='tight': the 6.5 in width must be preserved
        fig.savefig(os.path.join(outdir, f"{stem}.{ext}"), dpi=300)
    plt.close(fig)
    print(f"  wrote {stem}.png / .pdf / .svg")


def _tint(hexcol, a):
    r, g, b = (int(hexcol[i:i + 2], 16) for i in (1, 3, 5))
    r = int(r + (255 - r) * a); g = int(g + (255 - g) * a)
    b = int(b + (255 - b) * a)
    return f"#{r:02x}{g:02x}{b:02x}"


# ===========================================================================
# Figure 1 — analysis schematic (no model fit)
# ===========================================================================
def fig1_schematic(outdir, **_):
    fig, ax = plt.subplots(figsize=(WIDTH, 5.0))
    ax.set_xlim(0, 100); ax.set_ylim(20, 100); ax.axis("off")

    def box(cx, cy, w, h, edge, text, fs=9):
        ax.add_patch(FancyBboxPatch(
            (cx - w / 2, cy - h / 2), w, h,
            boxstyle="round,pad=0.3,rounding_size=2.2", linewidth=1.4,
            edgecolor=edge, facecolor=_tint(edge, 0.84), zorder=3))
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fs,
                color="#1b1b1b", zorder=4, linespacing=1.3)

    def arrow(x1, y1, x2, y2, col, lw=2.0, ls="-", mut=13, alpha=1.0):
        ax.add_patch(FancyArrowPatch(
            (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=mut,
            linewidth=lw, color=col, linestyle=ls, alpha=alpha,
            shrinkA=1, shrinkB=1, zorder=2))

    yS, bw, bh = 76, 18, 17
    spine = [(10, OI["orange"], "CO exposure\nin ovo\n0–18 ppm, E9"),
             (30, OI["sky"], "Uptake across\neggshell\nτ ≈ 18 min"),
             (50, OI["blue"], "Embryonic\nCOHb\n(internal dose)"),
             (70, OI["green"], "Hypoxia / HIF-1α\n→ myocyte\ngrowth"),
             (90, "#1b3a5b", "Cardiac\nmorphology")]
    for cx, e, tx in spine:
        box(cx, yS, bw, bh, e, tx)
    for i in range(len(spine) - 1):
        arrow(spine[i][0] + bw / 2, yS, spine[i + 1][0] - bw / 2, yS,
              "#555555", lw=2.2)
    ax.text(50, 95, "The mechanistic chain from exposure to phenotype",
            ha="center", va="center", fontsize=10, color="#1b3a5b",
            fontweight="bold")

    yA, aw, ah = 34, 29, 18
    analyses = [(20, OI["blue"], "Internal dose",
                 "Haldane / CFK relation\nambient CO → COHb", 50),
                (50, OI["green"], "Mechanistic model",
                 "diffusion-limited growth,\ncoupled effect ODEs", 70),
                (80, "#1b3a5b", "Dose–response",
                 "benchmark doses as\npoints of departure", 90)]
    for cx, e, title, sub, linkx in analyses:
        ax.add_patch(FancyBboxPatch(
            (cx - aw / 2, yA - ah / 2), aw, ah,
            boxstyle="round,pad=0.3,rounding_size=2.2", linewidth=1.4,
            edgecolor=e, facecolor=_tint(e, 0.9), zorder=3))
        ax.text(cx, yA + 4.2, title, ha="center", va="center", fontsize=9,
                color=e, fontweight="bold", zorder=4)
        ax.text(cx, yA - 3.0, sub, ha="center", va="center", fontsize=9,
                color="#1b1b1b", zorder=4, linespacing=1.3)
        arrow(cx, yA + ah / 2, linkx, yS - bh / 2, e, lw=1.4,
              ls=(0, (4, 2)), mut=10, alpha=0.9)
    ax.text(50, 51, "Analyses of the existing data (no new experiments)",
            ha="center", va="center", fontsize=10, color="#1b3a5b",
            fontweight="bold", zorder=6,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor="none"))
    finish(fig, "figure1_schematic", 4.0, outdir)


# ===========================================================================
# Figure 2 — ventricular wall: dose-response, model averaging, BMD
# ===========================================================================
RHO_SD, RHO_PCT = 65.0, 40.0        # 1 SD and 10% benchmark responses (µm)


def fig2_wall(outdir, df, seed=11, **_):
    rng = np.random.default_rng(seed)
    C, Y, binv, K = wall_arrays(df)
    names = list(SHAPE)
    res, idat, diag = {}, {}, {}
    for i, nm in enumerate(names):
        ch, idata, dg, _ = fit_hier(nm, C, Y, binv, K,
                                    400.0, 120.0, 80.0, 60.0, seed=100 + i)
        res[nm], idat[nm], diag[nm] = ch, idata, dg
    W, _ = loo_weights(idat)

    aSD = np.percentile(model_average(res, W, RHO_SD, rng), [5, 50, 95])
    a10 = np.percentile(model_average(res, W, RHO_PCT, rng), [5, 50, 95])

    psens = {"base prior": (250, 120, None), "tight prior": (150, 60, None),
             "loose prior": (400, 120, (np.log(5), 1.0))}
    ps_rows = []
    for j, (lab, (Es, asd, ecl)) in enumerate(psens.items()):
        ch, _, _ = fit_hier_emax_prior(C, Y, binv, K, asd, Es, ecl,
                                       seed=140 + j)
        ps_rows.append((lab, summ(bmd("Emax", ch, RHO_SD))))

    print("[wall] weights " + ", ".join(f"{n} {W[n]:.2f}" for n in names))
    print(f"[wall] model-averaged BMD(1SD) {aSD[1]:.1f} "
          f"[{aSD[0]:.2f}, {aSD[2]:.1f}]  BMD(10%) {a10[1]:.1f} [{a10[0]:.2f}]")
    print("[wall] diagnostics " + "; ".join(
        f"{n} Rhat {diag[n]['rhat']:.3f} ESS {diag[n]['ess_bulk']:.0f} "
        f"div {diag[n]['divergences']} k {diag[n]['pareto_k']:.2f}"
        for n in names))

    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 3.9))
    dg_ = np.linspace(0, 22, 200)
    for n in names:
        col, ls = SHAPE[n]; ch = res[n]
        cv = np.array([FSHAPE[n](dg_, ch[i, :NSP[n]])
                       for i in rng.choice(len(ch), 800, replace=False)])
        ax[0].plot(dg_, np.median(cv, 0), color=col, ls=ls, lw=1.8,
                   label=f"{n} ({W[n]:.2f})")
    mix = []
    for n in names:
        nk = int(round(W[n] * 3000))
        if nk > 0:
            idx = rng.choice(len(res[n]), nk, replace=True)
            mix.append(np.array([FSHAPE[n](dg_, res[n][i, :NSP[n]])
                                 for i in idx]))
    lo, _, hi = np.percentile(np.concatenate(mix, 0), [5, 50, 95], 0)
    ax[0].fill_between(dg_, lo, hi, color="#B0B0B0", alpha=.30, lw=0,
                       label="averaged 90%")
    ax[0].scatter(C, Y, color=DATACOL, s=24, zorder=5, edgecolor="white",
                  lw=.5)
    ax[0].set_xlabel("Measured CO (ppm)")
    ax[0].set_ylabel("Ventricular wall thickness (µm)")
    ax[0].set_title("Dose–response and averaged fit"); ax[0].set_xlim(0, 22)
    ax[0].legend(loc="lower right", framealpha=.9, handlelength=2.4)

    rows = [(n, summ(bmd(n, res[n], RHO_SD)), SHAPE[n][0]) for n in names]
    rows.append(("model-averaged", aSD, OI["black"]))
    rows += [(lab, p, OI["grey"]) for lab, p in ps_rows]
    rows = rows[::-1]
    for i, (lab, pp, c) in enumerate(rows):
        ax[1].plot([pp[0], pp[2]], [i, i], color=c, lw=2.2)
        ax[1].plot(pp[1], i, "o", color=c, ms=6)
    ax[1].set_yticks(range(len(rows)))
    ax[1].set_yticklabels([r[0] for r in rows])
    ax[1].set_xlabel("Benchmark dose (ppm), 1 SD response")
    ax[1].set_title("BMD by shape and prior"); ax[1].set_xlim(0, 25)
    ax[1].axhspan(-0.5, 2.5, color="#EDEDED", alpha=.7, zorder=0)
    finish(fig, "figure2_wall", 3.9, outdir, axes=ax, letters=["A", "B"])
    return dict(weights=W, bmd_sd=aSD, bmd_10=a10, diag=diag)


# ===========================================================================
# Figure 3 — septum and atrial wall (grouped dose, no batch term)
# ===========================================================================
def fig3_septum_atrial(outdir, df, seed=23, **_):
    import arviz as az
    rng = np.random.default_rng(seed)
    Csep, Ysep = grouped_arrays(df, "septum")
    Catr, Yatr = grouped_arrays(df, "awall")

    def analyse(nm, C, Y, seed0):
        ctrl = Y[C == 0]
        cm, cs = ctrl.mean(), ctrl.std(ddof=1)
        names = list(SHAPE)
        res, idat, diag = {}, {}, {}
        for i, s in enumerate(names):
            ch, idata, d, _ = fit_flat(s, C, Y, cm, seed=seed0 + i)
            res[s], idat[s], diag[s] = ch, idata, d
        W, _ = loo_weights(idat)
        aSD = summ(model_average(res, W, cs, rng))
        a10 = summ(model_average(res, W, 0.10 * cm, rng))
        print(f"[{nm}] n={len(Y)} ctrl {cm:.1f}+/-{cs:.1f}  "
              f"avg BMD(1SD) {aSD[1]:.1f} [{aSD[0]:.2f}, {aSD[2]:.1f}]  "
              f"BMD(10%) {a10[1]:.2f}")
        print(f"[{nm}] diagnostics " + "; ".join(
            f"{s} Rhat {diag[s]['rhat']:.3f} ESS {diag[s]['ess_bulk']:.0f} "
            f"div {diag[s]['divergences']} k {diag[s]['pareto_k']:.2f}"
            for s in names))
        return dict(res=res, W=W, names=names, C=C, Y=Y, aSD=aSD, a10=a10)

    sep = analyse("septum", Csep, Ysep, 300)
    atr = analyse("atrial", Catr, Yatr, 310)

    # Atrial non-monotonicity check: quadratic against a flat null by PSIS-LOO
    actrl = Yatr[Catr == 0].mean()
    chn, idn, _, _ = fit_flat("null", Catr, Yatr, actrl, seed=330)
    chq, idq, _, _ = fit_flat("quad", Catr, Yatr, actrl, seed=331)
    en = float(_loo_field(az.loo(idn), "elpd", "elpd_loo"))
    eq = float(_loo_field(az.loo(idq), "elpd", "elpd_loo"))
    xs = -chq[:, 1] / (2 * chq[:, 2])
    conv = (chq[:, 2] < 0) & (xs > 0) & (xs < np.log1p(Catr.max()))
    print(f"[atrial] dElpd(quad-null)={eq - en:.2f}  "
          f"P(concave interior max)={conv.mean():.2f}")

    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 3.7))

    def draw(a, D, title, ylab):
        dg_ = np.linspace(0, 18, 220)
        for n in D["names"]:
            col, ls = SHAPE[n]; ch = D["res"][n]
            cv = np.array([FSHAPE[n](dg_, ch[i, :NSP[n]])
                           for i in rng.choice(len(ch), 600, replace=False)])
            a.plot(dg_, np.median(cv, 0), color=col, ls=ls, lw=1.7,
                   label=f"{n} ({D['W'][n]:.2f})")
        mix = []
        for n in D["names"]:
            nk = int(round(D["W"][n] * 3000))
            if nk > 0:
                idx = rng.choice(len(D["res"][n]), nk, replace=True)
                mix.append(np.array([FSHAPE[n](dg_, D["res"][n][i, :NSP[n]])
                                     for i in idx]))
        lo, _, hi = np.percentile(np.concatenate(mix, 0), [5, 50, 95], 0)
        a.fill_between(dg_, lo, hi, color="#B0B0B0", alpha=.28, lw=0,
                       label="averaged 90%")
        jit = D["C"] + rng.normal(0, 0.35, len(D["C"]))
        a.scatter(jit, D["Y"], color=DATACOL, s=24, zorder=5,
                  edgecolor="white", lw=.5)
        for dd in sorted(set(D["C"])):
            yy = D["Y"][D["C"] == dd]
            if len(yy):
                a.plot(dd, yy.mean(), "D", color=MEANMARK, ms=7, zorder=6,
                       markeredgecolor="white", markeredgewidth=.5)
        a.set_xlabel("CO (ppm)"); a.set_ylabel(ylab); a.set_title(title)
        a.set_xlim(-0.5, 18)
        a.legend(loc="lower right", framealpha=.9, handlelength=2.4)

    draw(ax[0], sep, f"Septum (BMD {sep['aSD'][1]:.1f} ppm)",
         "Septal thickness (µm)")
    draw(ax[1], atr, "Atrial wall (weak increase)",
         "Atrial wall thickness (µm)")
    finish(fig, "figure3_septum_atrial", 3.7, outdir, axes=ax,
           letters=["A", "B"])
    return dict(septum=sep, atrial=atr)


# ===========================================================================
# Figure 4 — heart weight: non-monotonicity and competing processes
# ===========================================================================
def h_null(c, sp):
    return np.full_like(np.asarray(c, dtype=float), sp[0])


def h_mono(c, sp):
    S = np.exp(sp[1]); Ks = np.exp(sp[2])
    return sp[0] - S * c / (Ks + c)


def h_quad(c, sp):
    x = np.log1p(c)
    return sp[0] + sp[1] * x + sp[2] * x * x


def h_comp(c, sp):
    S = np.exp(sp[1]); Ks = np.exp(sp[2])
    R = np.exp(sp[3]); Kr = np.exp(sp[4])
    return sp[0] - S * c / (Ks + c) + R * c / (Kr + c)


HEART_MODELS = {"null": (h_null, 1), "monotonic": (h_mono, 3),
                "quadratic": (h_quad, 3), "competing-process": (h_comp, 5)}


def _heart_weights(C, Y, binv, K, seed0):
    """Fit the four heart-weight models and return draws, weights, P(convex)."""
    res, idat, diag = {}, {}, {}
    for i, nm in enumerate(HEART_MODELS):
        ch, idata, d, _ = fit_heart(nm, C, Y, binv, K, seed=seed0 + i)
        res[nm], idat[nm], diag[nm] = ch, idata, d
    W, _ = loo_weights(idat)
    q = res["quadratic"]
    xmin = -q[:, 1] / (2 * q[:, 2])
    conv = (q[:, 2] > 0) & (xmin > 0) & (xmin < np.log1p(C.max()))
    return res, W, diag, float(conv.mean()), np.expm1(xmin[conv])


def fig4_heart(outdir, df, seed=7, **_):
    rng = np.random.default_rng(seed)
    C, Y, binv, K = heart_arrays(df)
    res, W, diag, pconv, dmin = _heart_weights(C, Y, binv, K, 400)
    print("[heart] weights " + ", ".join(f"{n} {W[n]:.2f}" for n in HEART_MODELS)
          + f"  P(convex interior min)={pconv:.2f}")
    if len(dmin):
        print(f"[heart] minimising dose {np.median(dmin):.1f} ppm "
              f"[{np.percentile(dmin, 5):.1f}, {np.percentile(dmin, 95):.1f}]")
    print("[heart] diagnostics " + "; ".join(
        f"{n} Rhat {diag[n]['rhat']:.3f} ESS {diag[n]['ess_bulk']:.0f} "
        f"div {diag[n]['divergences']} k {diag[n]['pareto_k']:.2f}"
        for n in HEART_MODELS))

    cmod = {"null": (OI["grey"], (0, (1, 1))),
            "monotonic": (OI["sky"], (0, (5, 2))),
            "quadratic": (OI["blue"], "-"),
            "competing-process": (OI["black"], (0, (3, 1, 1, 1)))}
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 3.9))
    jit = C + rng.normal(0, 0.25, len(C))
    ax[0].scatter(jit, Y, color=DATACOL, s=24, alpha=.85, edgecolor="white",
                  lw=.5, zorder=5)
    for g in [(C == 0), (C > 0) & (C < 6), (C >= 6) & (C < 12), (C >= 12)]:
        if g.sum():
            ax[0].plot(C[g].mean(), Y[g].mean(), "D", color=MEANMARK, ms=7,
                       zorder=6, markeredgecolor="white", markeredgewidth=.5)
    dg_ = np.linspace(0, 18, 200)
    best = max(W, key=W.get)
    for n in HEART_MODELS:
        col, ls = cmod[n]; f, nsp = HEART_MODELS[n]
        cv = np.array([f(dg_, res[n][i, :nsp])
                       for i in rng.choice(len(res[n]), 600, replace=False)])
        ax[0].plot(dg_, np.median(cv, 0), color=col, ls=ls,
                   lw=2.4 if n == best else 1.6, label=f"{n} ({W[n]:.2f})")
    ax[0].set_xlabel("Measured CO (ppm)"); ax[0].set_ylabel("Heart weight (mg)")
    ax[0].set_title("Heart-weight model comparison"); ax[0].set_ylim(6.5, 38)
    ax[0].legend(loc="upper right", framealpha=.9, handlelength=2.4)

    md = np.median(res["competing-process"][:, :5], 0)
    M0 = md[0]; S = np.exp(md[1]); Ks = np.exp(md[2])
    R = np.exp(md[3]); Kr = np.exp(md[4])
    restr = S * dg_ / (Ks + dg_); hyp = R * dg_ / (Kr + dg_)
    net = M0 - restr + hyp
    ax[1].axhline(M0, color=OI["grey"], ls=(0, (1, 1)), lw=1.4,
                  label="baseline $M_0$")
    ax[1].plot(dg_, M0 - restr, color=OI["blue"], ls=(0, (5, 2)), lw=1.8,
               label="− growth restriction")
    ax[1].plot(dg_, M0 + hyp, color=OI["orange"], ls=(0, (3, 1, 1, 1)), lw=1.8,
               label="+ compensatory hypertrophy")
    ax[1].plot(dg_, net, color=OI["black"], lw=2.6, label="net")
    ax[1].fill_between(dg_, net, M0, where=net < M0, color=OI["blue"],
                       alpha=.10)
    ax[1].set_xlabel("Measured CO (ppm)"); ax[1].set_ylabel("Heart weight (mg)")
    ax[1].set_title("Competing-process decomposition"); ax[1].set_ylim(8, 31)
    ax[1].legend(loc="lower left", framealpha=.9, handlelength=2.4)
    finish(fig, "figure4_heart", 3.9, outdir, axes=ax, letters=["A", "B"])
    return dict(weights=W, p_convex=pconv)


# ===========================================================================
# Figure 5 — diffusion-limited growth of the embryonic ventricular wall
# ===========================================================================
# Illustrative, not fitted. C_l is in relative units with the control lumen
# set to 1; C_crit is the viability threshold as a fraction of that control
# value; k is the lumped Krogh coefficient V/(2D), the only combination of the
# oxygen diffusivity D and the volumetric consumption rate V that the reduced
# model identifies; beta is the fall in luminal oxygen per percentage point of
# COHb. W0, A and K_H are the calibrated hypertrophic-drive parameters.
DIFF = dict(Cl0=1.0, beta=0.060, k=1.923e-6, Ccrit=0.20,
            W0=397.0, A=190.0, KH=1.2)


def fig5_diffusion(outdir, df, **_):
    P = DIFF
    def Cl(u):
        return P["Cl0"] * (1 - P["beta"] * u)

    def drive(u):
        return P["W0"] + P["A"] * u / (P["KH"] + u)

    def Wmax(u):
        return np.sqrt(np.clip((Cl(u) - P["Ccrit"]) / P["k"], 0, None))

    def Wreal(u):
        return np.minimum(drive(u), Wmax(u))

    def Ocore(u, W):
        return Cl(u) - P["k"] * W ** 2

    def Oprofile(u, W, x):
        return Cl(u) - P["k"] * x * (2 * W - x)

    # Observed points come from the data, on the measured-CO scale used
    # throughout the paper, rather than being hardcoded.
    ppm, Wobs, SE = wall_group_summary(df)
    u = cohb(ppm)
    labs = ["air", "low", "moderate", "high"]
    if abs(P["W0"] - Wobs[0]) > 1.0:
        print(f"  note: calibrated W0 = {P['W0']:.0f} µm differs from the "
              f"air-group mean {Wobs[0]:.1f} µm by more than 1 µm")
    print(f"[diffusion] max sustainable thickness at zero CO "
          f"{Wmax(0.0):.0f} µm; core O2 at the highest exposure "
          f"{Ocore(u[-1], Wreal(u[-1])):.2f} (threshold {P['Ccrit']:.2f})")

    vir = mpl.colormaps["viridis"]
    dcol = [vir(x) for x in (0.08, 0.38, 0.62, 0.86)]
    dmark = ["o", "s", "^", "D"]

    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 3.9))
    pg = np.linspace(0, 20, 400); ug = cohb(pg)
    ax[0].plot(pg, drive(ug), color=OI["blue"], ls=(0, (5, 2)), lw=1.8,
               label="hypertrophic drive")
    ax[0].plot(pg, Wmax(ug), color=OI["orange"], ls=(0, (1, 1)), lw=1.8,
               label="diffusion limit $W_{max}$")
    ax[0].plot(pg, Wreal(ug), color=OI["black"], lw=2.6,
               label="realised = min(drive, limit)")
    ax[0].errorbar(ppm, Wobs, yerr=SE, fmt="o", color=OI["black"], ms=6,
                   capsize=3, zorder=6, markerfacecolor="white",
                   label="observed")
    ax[0].set_xlabel("CO (ppm)")
    ax[0].set_ylabel("Ventricular wall thickness (µm)")
    ax[0].set_title("Growth–diffusion crossover")
    ax[0].set_xlim(0, 20); ax[0].set_ylim(380, 660)
    ax[0].legend(loc="lower right", framealpha=.9, handlelength=2.4)

    for i, l in enumerate(labs):
        W = Wreal(u[i]); xs = np.linspace(0, W, 120)
        ax[1].plot(xs, Oprofile(u[i], W, xs), color=dcol[i], lw=2.0,
                   label=f"{l} ({ppm[i]:.1f} ppm)")
        ax[1].plot(W, Ocore(u[i], W), dmark[i], color=dcol[i], ms=6,
                   markeredgecolor="white", markeredgewidth=.5)
    ax[1].axhline(P["Ccrit"], color="#666666", ls=(0, (4, 2)), lw=1.3)
    ax[1].text(0.98, P["Ccrit"] + 0.03, "viability threshold", fontsize=9,
               color="#555555", ha="right",
               transform=ax[1].get_yaxis_transform())
    ax[1].set_xlabel("Depth from endocardium (µm)")
    ax[1].set_ylabel("Relative O₂ (lumen = 1)")
    ax[1].set_title("Transmural O₂ gradient"); ax[1].set_ylim(0, 1.02)
    # lower left is the only region clear of all four profiles
    ax[1].legend(loc="lower left", framealpha=.9, fontsize=8)
    finish(fig, "figure5_diffusion", 3.9, outdir, axes=ax, letters=["A", "B"])


# ===========================================================================
# Figure S1 — sensitivity of the internal-dose translation to M and pO2
# ===========================================================================
BMD_WALL = 4.0          # ventricular-wall model-averaged BMD(1SD), ppm


def figS1_internal_dose(outdir, df=None, **_):
    ppm = np.linspace(0, 25, 300)
    Mg = np.linspace(M_LO, M_HI, 40)
    Pg = np.linspace(PO2_LO, PO2_HI, 40)
    grid = np.array([[cohb(ppm, m, p) for m in Mg] for p in Pg])
    lo = grid.min(axis=(0, 1)); hi = grid.max(axis=(0, 1))

    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 3.7))
    ax[0].fill_between(ppm, lo, hi, color=OI["blue"], alpha=.16, lw=0,
                       label="sensitivity band\n(M 135–250, pO₂ 45–90)")
    ax[0].plot(ppm, cohb(ppm), color=OI["black"], lw=2.4,
               label="central (M = 220, pO₂ = 60)")
    ax[0].plot(ppm, cohb(ppm, pO2=PO2_AD), color=OI["grey"], lw=1.8,
               ls=(0, (5, 2)), label="adult tension (pO₂ = 95)")
    cb_lo = cohb(BMD_WALL, M_HI, PO2_LO)
    cb_hi = cohb(BMD_WALL, M_LO, PO2_HI)
    cb_c = cohb(BMD_WALL)
    ax[0].axvline(BMD_WALL, color=OI["verm"], lw=1.3, ls=(0, (1, 1)))
    ax[0].plot(BMD_WALL, cb_c, "o", color=OI["verm"], ms=6, zorder=6,
               markeredgecolor="white")
    ax[0].annotate(f"wall BMD\n{cb_hi:.2f}–{cb_lo:.2f} pp", xy=(BMD_WALL, cb_c),
                   xytext=(7.5, 0.75), fontsize=8.5, color=OI["verm"],
                   arrowprops=dict(arrowstyle="->", color=OI["verm"], lw=1.0))
    ax[0].set_xlabel("Ambient CO (ppm)")
    ax[0].set_ylabel("Steady-state COHb (%)")
    ax[0].set_title("Exposure-to-COHb mapping")
    ax[0].set_xlim(0, 25); ax[0].set_ylim(0, 6)
    ax[0].legend(loc="upper left", framealpha=.9, handlelength=2.0, fontsize=8)

    Mline = np.linspace(M_LO, M_HI, 200)
    for p, c, ls in [(45, OI["orange"], "-"), (60, OI["black"], (0, (4, 1))),
                     (75, OI["green"], (0, (3, 1, 1, 1))),
                     (90, OI["blue"], (0, (1, 1)))]:
        ax[1].plot(Mline, cohb(BMD_WALL, Mline, p), color=c, ls=ls, lw=1.8,
                   label=f"pO₂ = {p}")
    ax[1].axvline(M_HALD, color=OI["grey"], lw=1.1, ls=(0, (1, 1)))
    ax[1].text(M_HALD + 3, 0.30, "human M = 220", fontsize=8,
               color=OI["grey"], rotation=90, va="bottom")
    ax[1].set_xlabel("Haldane constant M")
    ax[1].set_ylabel("COHb at wall BMD (pp)")
    ax[1].set_title("Point-of-departure COHb vs M")
    ax[1].set_xlim(M_LO, M_HI); ax[1].set_ylim(0, 2)
    ax[1].legend(loc="upper left", framealpha=.9, handlelength=2.2,
                 title="arterialised", fontsize=8, title_fontsize=8)
    finish(fig, "figureS1_internal_dose", 3.7, outdir, axes=ax,
           letters=["A", "B"])

    print(f"[internal dose] wall BMD {BMD_WALL} ppm -> COHb central "
          f"{cb_c:.2f} pp, band {cb_hi:.2f}-{cb_lo:.2f} pp "
          f"(total with endogenous baseline: {cb_c + COHB_ENDOGENOUS:.2f}%)")


# ===========================================================================
# Tables
# ===========================================================================
def table_s1(outdir, df, **_):
    """Table S1: heart-weight model-averaging weights on the absolute and
    body-size-normalised scales, with the posterior probability of a convex
    interior minimum on each."""
    C, Y, binv, K = heart_arrays(df)
    _, W_abs, _, p_abs, _ = _heart_weights(C, Y, binv, K, 400)

    d = df.dropna(subset=["heart_mg", "embryo_wt"]).copy()
    Cn = d["CO"].to_numpy(float)
    Yn = (d["heart_mg"] / d["embryo_wt"]).to_numpy(float)
    _, bn = np.unique(d["batch"].to_numpy(), return_inverse=True)
    _, W_rel, _, p_rel, _ = _heart_weights(Cn, Yn, bn, int(bn.max() + 1), 500)

    rows = [{"Model": m,
             "Absolute heart weight": round(W_abs[m], 2),
             "Heart weight / embryo weight": round(W_rel[m], 2)}
            for m in HEART_MODELS]
    out = pd.DataFrame(rows)
    path = os.path.join(outdir, "table_s1.csv")
    out.to_csv(path, index=False)
    print(out.to_string(index=False))
    print(f"  P(convex interior minimum): {p_abs:.2f} (absolute), "
          f"{p_rel:.2f} (normalised)")

    # Group-mean embryo weight, quoted in the Table S1 caption
    edges = [(Cn == 0), (Cn > 0) & (Cn < 6), (Cn >= 6) & (Cn < 12), (Cn >= 12)]
    ew = d["embryo_wt"].to_numpy(float) * 1000.0
    means = [ew[g].mean() for g in edges]
    print("  group-mean embryo weight (mg): "
          + ", ".join(f"{m:.0f}" for m in means)
          + f"  ({100 * (1 - min(means) / means[0]):.0f}% maximum reduction)")
    print(f"  wrote table_s1.csv")


def table_parameters(outdir, df, **_):
    """Table 1: the front-end, effect-side and diffusion-limited-growth
    parameters, with the derived quantities computed here rather than quoted."""
    Vb, Hb, kappa = 0.5, 7.0, 1.34           # ml, g/dL, ml/g
    G_CO = 14.0                              # ml/day/Torr
    Cstore = Vb * (Hb / 100.0) * kappa * M_HALD / PO2_EMB    # ml/Torr
    tau_P = Cstore / G_CO                                    # days
    Wmax0 = np.sqrt((DIFF["Cl0"] - DIFF["Ccrit"]) / DIFF["k"])
    rows = [
        ("G_CO", "Eggshell CO conductance", f"{G_CO:g} ml day^-1 Torr^-1",
         "eggshell physics"),
        ("m_egg", "Egg mass assumed for the conductance", "60 g", "design"),
        ("V_b", "Embryonic + extraembryonic blood volume (D9)",
         f"{Vb:g} ml (0.2-1.0)", "literature"),
        ("[Hb]", "Haemoglobin concentration (D9)", f"{Hb:g} g dL^-1 (5-9)",
         "literature"),
        ("kappa", "Hufner constant (CO/O2 binding)", f"{kappa:g} ml g^-1",
         "constant"),
        ("M", "Haldane affinity constant", f"{M_HALD:g} (135-250)", "human"),
        ("P_O2", "Arterialised oxygen tension (embryo / adult)",
         f"{PO2_EMB:g} (45-90) / {PO2_AD:g} mmHg", "literature"),
        ("P_total", "Total pressure", f"{PTOT:g} mmHg", "constant"),
        ("C", "Hb-bound CO store per unit CO partial pressure",
         f"{Cstore:.2f} ml Torr^-1", "derived"),
        ("u_0", "Endogenous COHb", f"{COHB_ENDOGENOUS:g} pp", "literature"),
        ("tau_P", "Uptake time constant", f"{tau_P * 24 * 60:.0f} min (5-46)",
         "derived"),
        ("K", "Internal-dose EC50 (half-max HIF)",
         f"calibrated ({DIFF['KH']:g} pp)", "fit to endpoints"),
        ("A", "Maximal wall thickening", f"calibrated ({DIFF['A']:g} um)",
         "fit to endpoints"),
        ("W_0", "Baseline wall thickness", f"calibrated ({DIFF['W0']:g} um)",
         "fit to endpoints"),
        ("tau_H", "Signalling lag", "1.5 d (illustrative)", "assumed"),
        ("T", "Incubation duration modelled", "9 d", "design"),
        ("C_l", "Luminal oxygen at the endocardium, control value",
         f"{DIFF['Cl0']:g} (relative units)", "illustrative"),
        ("C_crit", "Core-oxygen viability threshold",
         f"{DIFF['Ccrit']:g} (relative units)", "illustrative"),
        ("k", "Lumped Krogh coefficient, V/(2D)",
         f"{DIFF['k']:.3g} um^-2", "illustrative"),
        ("beta", "Fall in luminal oxygen per percentage point of COHb",
         f"{100 * DIFF['beta']:g}% pp^-1", "illustrative"),
        ("W_max", "Maximum sustainable wall thickness",
         f"{Wmax0:.0f} um at zero CO", "derived"),
    ]
    out = pd.DataFrame(rows, columns=["Symbol", "Meaning", "Value / prior",
                                      "Source"])
    out.to_csv(os.path.join(outdir, "table_1_parameters.csv"), index=False)
    print(f"  derived: C = {Cstore:.3f} ml/Torr, tau_P = {tau_P * 24 * 60:.1f} min, "
          f"W_max(0) = {Wmax0:.0f} um")
    print("  wrote table_1_parameters.csv")


# ===========================================================================
# Self-check against the values reported in the manuscript
# ===========================================================================
# Each entry is (label, published value, tolerance). Run --selfcheck after any
# change of environment, PyMC version or sampler setting, and before archiving
# a release: MCMC output is only reproducible to within Monte Carlo error, and
# model-averaged benchmark doses have heavy upper tails.
PUBLISHED = {
    "wall weight log-linear":      (0.55, 0.05),
    "wall weight Hill":            (0.21, 0.05),
    "wall weight Emax":            (0.17, 0.05),
    "wall weight linear":          (0.07, 0.05),
    "wall BMD(1SD) ppm":           (4.0, 0.5),
    "wall BMDL(1SD) ppm":          (0.74, 0.3),
    "wall BMDU(1SD) ppm":          (19.0, 5.0),
    "septum BMD(1SD) ppm":         (7.5, 0.8),
    "septum BMDL(1SD) ppm":        (2.5, 0.8),
    "septum BMD(10%) ppm":         (1.0, 0.3),
    "atrial dElpd(quad-null)":     (0.1, 0.2),
    "atrial P(concave peak)":      (0.20, 0.08),
    "heart weight quadratic":      (0.48, 0.06),
    "heart weight competing":      (0.29, 0.06),
    "heart P(convex min)":         (0.97, 0.03),
    "heart minimising dose ppm":   (4.6, 0.8),
    "COHb at wall BMD (pp)":       (1.1, 0.1),
    "tau_P (min)":                 (18.0, 2.0),
    "W_max at zero CO (um)":       (645.0, 10.0),
}


def selfcheck(outdir, df, **_):
    """Recompute the headline numbers and compare them with the manuscript."""
    import arviz as az
    got = {}
    rng = np.random.default_rng(11)

    C, Y, binv, K = wall_arrays(df)
    res, idat = {}, {}
    for i, nm in enumerate(SHAPE):
        ch, idata, _, _ = fit_hier(nm, C, Y, binv, K, 400.0, 120.0, 80.0,
                                   60.0, seed=100 + i)
        res[nm], idat[nm] = ch, idata
    W, _ = loo_weights(idat)
    for nm in SHAPE:
        got[f"wall weight {nm}"] = W[nm]
    a = np.percentile(model_average(res, W, RHO_SD, rng), [5, 50, 95])
    got["wall BMD(1SD) ppm"] = a[1]
    got["wall BMDL(1SD) ppm"] = a[0]
    got["wall BMDU(1SD) ppm"] = a[2]

    Cs, Ys = grouped_arrays(df, "septum")
    cm, cs = Ys[Cs == 0].mean(), Ys[Cs == 0].std(ddof=1)
    sres, sidat = {}, {}
    for i, nm in enumerate(SHAPE):
        ch, idata, _, _ = fit_flat(nm, Cs, Ys, cm, seed=300 + i)
        sres[nm], sidat[nm] = ch, idata
    SW, _ = loo_weights(sidat)
    sa = summ(model_average(sres, SW, cs, rng))
    got["septum BMD(1SD) ppm"] = sa[1]
    got["septum BMDL(1SD) ppm"] = sa[0]
    got["septum BMD(10%) ppm"] = summ(model_average(sres, SW, 0.10 * cm,
                                                    rng))[1]

    Ca, Ya = grouped_arrays(df, "awall")
    ac = Ya[Ca == 0].mean()
    _, idn, _, _ = fit_flat("null", Ca, Ya, ac, seed=330)
    chq, idq, _, _ = fit_flat("quad", Ca, Ya, ac, seed=331)
    got["atrial dElpd(quad-null)"] = (
        float(_loo_field(az.loo(idq), "elpd", "elpd_loo"))
        - float(_loo_field(az.loo(idn), "elpd", "elpd_loo")))
    xs = -chq[:, 1] / (2 * chq[:, 2])
    got["atrial P(concave peak)"] = float(
        ((chq[:, 2] < 0) & (xs > 0) & (xs < np.log1p(Ca.max()))).mean())

    Ch, Yh, bh, Kh = heart_arrays(df)
    _, HW, _, pconv, dmin = _heart_weights(Ch, Yh, bh, Kh, 400)
    got["heart weight quadratic"] = HW["quadratic"]
    got["heart weight competing"] = HW["competing-process"]
    got["heart P(convex min)"] = pconv
    got["heart minimising dose ppm"] = float(np.median(dmin))

    got["COHb at wall BMD (pp)"] = float(cohb(BMD_WALL))
    Cstore = 0.5 * (7.0 / 100.0) * 1.34 * M_HALD / PO2_EMB
    got["tau_P (min)"] = Cstore / 14.0 * 24 * 60
    got["W_max at zero CO (um)"] = float(
        np.sqrt((DIFF["Cl0"] - DIFF["Ccrit"]) / DIFF["k"]))

    print(f"{'quantity':<28}{'published':>11}{'this run':>11}  status")
    rows, bad = [], 0
    for k, (ref, tol) in PUBLISHED.items():
        v = got[k]
        ok = abs(v - ref) <= tol
        bad += (not ok)
        print(f"{k:<28}{ref:>11.2f}{v:>11.2f}  {'ok' if ok else 'DIFFERS'}")
        rows.append({"quantity": k, "published": ref, "this_run": round(v, 4),
                     "tolerance": tol, "status": "ok" if ok else "differs"})
    pd.DataFrame(rows).to_csv(os.path.join(outdir, "selfcheck.csv"),
                              index=False)
    print(f"  wrote selfcheck.csv ({bad} of {len(PUBLISHED)} outside tolerance)")
    if bad:
        print("  Differences of this size are usually sampler or library "
              "version drift.\n  Record the versions used for the run of "
              "record before archiving a release.")
    return bad


# ===========================================================================
# Command line
# ===========================================================================
FIGURES = {"1": fig1_schematic, "2": fig2_wall, "3": fig3_septum_atrial,
           "4": fig4_heart, "5": fig5_diffusion, "S1": figS1_internal_dose}
NEEDS_FIT = {"2", "3", "4"}


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Reproduce the figures and tables of the CO cardiac "
                    "re-analysis manuscript.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--data", default="data/matias_2024_individual_embryo.xlsx",
                    help="individual-embryo workbook")
    ap.add_argument("--outdir", default="outputs", help="output directory")
    ap.add_argument("--figure", nargs="+", metavar="N",
                    help="figures to build: 1 2 3 4 5 S1")
    ap.add_argument("--table", action="store_true",
                    help="write Table 1 (parameters) and Table S1")
    ap.add_argument("--all", action="store_true",
                    help="every figure and table")
    ap.add_argument("--selfcheck", action="store_true",
                    help="compare the headline numbers with the manuscript")
    ap.add_argument("--refit", action="store_true",
                    help="ignore the posterior cache and resample")
    ap.add_argument("--draws", type=int, default=DRAWS)
    ap.add_argument("--tune", type=int, default=TUNE)
    ap.add_argument("--chains", type=int, default=CHAINS)
    ap.add_argument("--cores", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0,
                    help="offset added to every per-model seed")
    args = ap.parse_args(argv)

    if not (args.all or args.figure or args.table or args.selfcheck):
        ap.print_help()
        return 0

    os.makedirs(args.outdir, exist_ok=True)
    _OPTS.update(draws=args.draws, tune=args.tune, chains=args.chains,
                 cores=args.cores, no_cache=args.refit,
                 cache_dir=os.path.join(args.outdir, "_cache"))

    if not os.path.exists(args.data):
        sys.exit(f"data workbook not found: {args.data}")
    df = load_data(args.data)
    C, Y, _, K = wall_arrays(df)
    print(f"Loaded {args.data}: {len(df)} rows, "
          f"ventricular wall n={len(Y)} over {K} batches, "
          f"heart weight n={df['heart_mg'].notna().sum()}, "
          f"septum n={df['septum'].notna().sum()}, "
          f"atrial wall n={df['awall'].notna().sum()}")

    which = list(FIGURES) if args.all else (args.figure or [])
    which = [w.upper() if w.lower().startswith("s") else w for w in which]
    for w in which:
        if w not in FIGURES:
            sys.exit(f"unknown figure {w!r}; choose from {', '.join(FIGURES)}")

    for w in which:
        print(f"Figure {w}:")
        FIGURES[w](outdir=args.outdir, df=df)

    if args.all or args.table:
        print("Table 1:")
        table_parameters(args.outdir, df)
        print("Table S1:")
        table_s1(args.outdir, df)

    if args.selfcheck:
        print("Self-check against the manuscript:")
        selfcheck(args.outdir, df)

    print(f"Done. Outputs in {args.outdir}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
