"""Estimate the distribution of the time RMS of Earth-bound axion Rabi frequencies.

Run from the scenarios directory
    python simulate_Rabi.py --list
    python simulate_Rabi.py --case 2p_equal_reference_Mainz_boost1
    python simulate_Rabi.py --all

Edit SETTINGS for shared defaults. To add a single case, copy CUSTOM, give it
a unique name and append it to CASES before running. To sweep a new population
over all masses, stations and boosts, add it to POPULATIONS before the loop
that builds CASES. See cases.md for the benchmark definitions.

Each realization draws independent uniform phases for the occupied modes.
The same draw evolves through all windows, including the gaps between them.
For radial bias, the reported frequency in mHz is the norm of the complex
theta and phi Rabi components divided by 2 pi. This convention does not
isolate a circular polarization or simulate the detector's Bloch response.

Open outputs/<UTC timestamp>/summary.md first. In windows.csv, each row
summarizes the distribution of one window's time RMS across phase draws.
In summary.csv, each draw first combines windows with equal weight in power.
Only aggregate statistics and histograms are saved. An INCOMPLETE marker
means the run did not finish writing all results.
"""
import argparse
import csv
from datetime import datetime, timezone
from functools import lru_cache
from itertools import product
import json
import os
from pathlib import Path
import sys
from time import perf_counter

# Limit thread overhead in small matrix products unless the caller chose a value.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import numpy as np
from astropy import constants as const
from astropy import units as unit
from astropy.time import Time
from astropy.utils import iers
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicSpline
from scipy.special import sph_harm_y

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from axionbloch.EarthBoundAxionHalo import EarthBoundAxionHalo
from axionbloch.Station import Baltimore, Mainz

# User settings. A case's optional "settings" dictionary overrides individual
# keys. Keep physical inputs as Astropy quantities until the numerical kernels.
SETTINGS = {
    # Compton frequency and magnitude of the axion-proton coupling.
    "frequency": 1.348575 * unit.MHz,
    "coupling": 1e-9 / unit.GeV,
    # Phase epoch and approximate offsets of the eight acquisitions. The last
    # window starts at +8 h and ends at +9 h. Use [0] * unit.s for one window.
    "start_UTC": "2022-12-14T12:01:00",
    "starts": np.linspace(0, 8, 8) * unit.hour,
    # Sample the complex envelope. One hour at 0.1 Hz gives 360 intervals
    # and 361 endpoints. duration * rate must also be integral at the two
    # validation rates (0.05 and 1 Hz), so use multiples of 20 seconds.
    "duration": 1 * unit.hour,
    "rate": 0.1 * unit.Hz,
    # Independent phase draws per population. batch_size limits temporary
    # matrix sizes. The RMS samples occupy 8 bytes per window per draw.
    "realizations": 100_000,
    "batch_size": 1000,
    "seed": 10,
    "bins": 100,
}

STATIONS = {"Mainz": Mainz, "Baltimore": Baltimore}
# Both named masses describe the entire halo. SHELL_LIMIT independently
# constrains the mass between two geocentric radii (LAGEOS and Moon).
MASSES = {"reference": 4e-9 * unit.M_earth, "sweep": 1e-10 * unit.M_earth}
SHELL = np.array([12270, 384400]) * unit.km
SHELL_LIMIT = 4e-9 * unit.M_earth
# Relative weights from coherence_time-study/rabi_distributions.py.
EXAMPLE = {
    "1s": 3.8e-3, "2p": 3.1e-4, "2s": 7e-6, "3d": 1.2e-5,
    "3p": 4.2e-7, "4f": 6.9e-7, "3s": 4.5e-8, "4d": 5e-8,
    "4p": 1.2e-8, "5g": 6.5e-8, "5f": 1.2e-8,
}

# Level fractions sum to one. Each m_populations entry is conditional on
# its level and also sums to one. A missing level split means equal shares.
# Within an explicit split, omitted m values have zero occupation.
POPULATIONS = {
    "1s": {"state_populations": {"1s": 1.0}},
    "2p_equal": {"state_populations": {"2p": 1.0}},
    "example_11": {"state_populations": {k: v / sum(EXAMPLE.values()) for k, v in EXAMPLE.items()}},
}
for label, split in {
    "minus1": {-1: 1.0}, "zero": {0: 1.0}, "plus1": {1: 1.0},
    "unequal": {-1: 0.67, 0: 0.22, 1: 0.11},
}.items():
    POPULATIONS["2p_" + label] = {
        "state_populations": {"2p": 1.0}, "m_populations": {"2p": split},
    }
for count, weighting in product((7, 10, 21, 40), ("mode", "level")):
    POPULATIONS[f"lowest_{count}_equal_{weighting}"] = {
        "lowest_levels": count, "equal_per": weighting,
    }

# Default sweep: 15 populations x 3 mass choices x 2 boost settings x 2 sites.
# "upper_bound" is computed for each mixture in resolve(). A custom mass
# quantity can replace a named mass. The boost adds the laboratory velocity
# term. The station still moves through the mode pattern with boost disabled.
CASES = []
for label, mass, boost, site in product(POPULATIONS, (*MASSES, "upper_bound"), (True, False), STATIONS):
    CASES.append({
        "name": f"{label}_{mass}_{site}_boost{int(boost)}",
        "population": POPULATIONS[label],
        "mass": mass,
        "station": site,
        "include_lorentz_boost": boost,
    })

# Append a dictionary to CASES, or replace CASES with [CUSTOM] to run only this one.
CUSTOM = {
    "name": "my_2p_split",
    "population": {"state_populations": {"2p": 1.0},
                   "m_populations": {"2p": {-1: 0.6, 0: 0.3, 1: 0.1}}},
    "mass": 3.1e-4 * unit.M_earth,
    "station": "Mainz",
    "include_lorentz_boost": True,
    "settings": {"rate": 0.1 * unit.Hz},
}
# CASES.append(CUSTOM)


def encode(value):
    """Convert quantities and NumPy scalars for JSON, preserving physical units."""
    if isinstance(value, unit.Quantity):
        return {"value": value.value.tolist(), "unit": str(value.unit)}
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(str(value))


def fractions(weights):
    """Raise ValueError unless the mapping represents normalized mass fractions."""
    values = np.asarray(list(weights.values()), dtype=float)
    if not np.isfinite(values).all() or np.any(values < 0) or not np.isclose(values.sum(), 1, rtol=1e-10):
        raise ValueError("Fractions must be nonnegative and sum to one")


@lru_cache(maxsize=2)
def solve(frequency_Hz):
    """Return coarse and fine PREM solutions for a Compton frequency in Hz.

    The solver orders levels by bound-state energy. Increasing the radial
    resolution, angular range and radial state count checks membership of
    the requested low-energy set. Only the fine grid supplies the fields.
    Treat both cached halo objects as read-only.
    """
    grids = []
    for points, channels, radial in [(16384, 9, 10), (32768, 10, 12)]:
        halo = EarthBoundAxionHalo(nu_a=frequency_Hz * unit.Hz, N=points, extent=128 * unit.R_earth)
        halo.solve_TISE_3D(l_vals=range(channels), max_n_r=radial)
        grids.append(halo)
    return grids


def resolve(case):
    """Validate a case and expand it into the physical inputs saved in cases.json.

    Supply either explicit state_populations or lowest_levels (1 to 40)
    with equal_per set to "mode" or "level". Equal weighting per mode
    assigns a level a share proportional to its degeneracy, 2 ell + 1.
    Explicit magnetic fractions can override the default uniform split.

    The returned modes are (level, m, fraction of total halo mass) triples.
    Their order determines which random phase belongs to which mode.
    offsets_mHz contains signed E/h shifts relative to the Compton carrier.
    upper_limit_source records which constraint would set the upper bound,
    even when the case specifies a different total mass.
    """
    cfg = SETTINGS | case.get("settings", {})
    if cfg.keys() != SETTINGS.keys() or case.keys() - {
        "name", "population", "mass", "station", "include_lorentz_boost", "settings"
    }:
        raise ValueError("Unknown configuration key")
    if case["station"] not in STATIONS or type(case["include_lorentz_boost"]) is not bool:
        raise ValueError("Check station and boost")
    for key in ("realizations", "batch_size", "bins", "seed"):
        if type(cfg[key]) is not int or cfg[key] < (0 if key == "seed" else 1):
            raise ValueError(key)
    if cfg["realizations"] < 2:
        raise ValueError("Need at least two draws")
    for key, units in [("frequency", unit.Hz), ("duration", unit.s), ("rate", unit.Hz),
                       ("coupling", 1 / unit.GeV)]:
        value = cfg[key].to_value(units)
        if not np.isscalar(value) or not np.isfinite(value) or value <= 0:
            raise ValueError(key)
    starts = cfg["starts"].to_value(unit.s)
    if starts.ndim != 1 or not starts.size or not np.isfinite(starts).all():
        raise ValueError("Invalid window starts")
    Time(cfg["start_UTC"], scale="utc")
    coarse, halo = solve(cfg["frequency"].to_value(unit.Hz))
    pop = case["population"]
    if pop.keys() - {"lowest_levels", "equal_per", "state_populations", "m_populations"}:
        raise ValueError("Unknown population key")
    if "lowest_levels" in pop:
        size = pop["lowest_levels"]
        if "state_populations" in pop or pop["equal_per"] not in ("mode", "level") or not 1 <= size <= 40:
            raise ValueError("Choose 1–40 lowest levels and one weighting")
        labels = list(halo.states)[:size]
        if set(labels) != set(list(coarse.states)[:size]):
            raise ValueError("Level selection changed on grid refinement")
        weights = {k: 2 * halo.states[k]["l"] + 1 if pop["equal_per"] == "mode" else 1 for k in labels}
        levels = {k: w / sum(weights.values()) for k, w in weights.items()}
    else:
        if "equal_per" in pop:
            raise ValueError("equal_per requires lowest_levels")
        levels = pop["state_populations"]
    fractions(levels)
    splits = pop.get("m_populations", {})
    if splits.keys() - levels.keys():
        raise ValueError("Unexpected magnetic population")
    modes, offsets = {}, {}
    density = np.zeros(len(halo.r))
    for k, weight in levels.items():
        state = halo.states[k]
        ell = state["l"]
        allowed = range(-ell, ell + 1)
        split = splits.get(k, {m: 1 / len(allowed) for m in allowed})
        fractions(split)
        if set(split) - set(allowed) or state["eigenE"] >= 0:
            raise ValueError(f"Invalid mode for {k}")
        offsets[k] = (state["eigenE"] / const.h).to_value(unit.mHz)
        # u = r R already includes the radial Jacobian after squaring.
        # Each normalized spherical harmonic integrates to one, so only
        # the total level weight enters the mass inside a spherical shell.
        density += weight * abs(state["u_r"].value)**2
        for m, f in split.items():
            if weight * f > 0:
                modes[k, m] = weight * f
    fractions(modes)
    r = halo.r.to_value(unit.km)
    cumulative = cumulative_trapezoid(density, r, initial=0)
    cumulative /= cumulative[-1]
    R90 = np.interp(0.9, cumulative, r) * unit.km
    shell_fraction = np.diff(np.interp(SHELL.to_value(unit.km), r, cumulative))[0]
    # Adopt R* = R90 for the manuscript's radius cap. Apply both limits
    # to the mixture once. A vanishing shell fraction leaves only the cap.
    cap = 0.01 * unit.M_earth * (R90 / const.R_earth).to_value(unit.one)**3
    shell_bound = SHELL_LIMIT / shell_fraction if shell_fraction > 0 else np.inf * unit.M_earth
    mass = case["mass"]
    if isinstance(mass, str):
        mass = (MASSES | {"upper_bound": min(cap, shell_bound)})[mass]
    mass = mass.to(unit.M_earth)
    if not mass.isscalar or not np.isfinite(mass.value) or mass.value <= 0:
        raise ValueError("Invalid total mass")
    # Squaring the mode sum produces differences of offsets. This Nyquist
    # check covers intrinsic beating. simulate() also tests time integration.
    span = np.ptp(list(offsets.values()))
    if cfg["rate"].to_value(unit.mHz) <= 2 * span:
        raise ValueError("Sampling rate too low for the beat frequencies")
    return dict(case, settings=cfg, total_mass=mass, R90=R90, shell_fraction=shell_fraction,
                upper_limit_source="shell" if shell_bound < cap else "radius cap",
                offsets_mHz=offsets, span_mHz=span, level_fractions=levels,
                modes=[(k, m, w) for (k, m), w in modes.items()])


@lru_cache(maxsize=4)
def geometry(site, start_UTC, first, last):
    """Return a station spline for elapsed seconds from start_UTC.

    Evaluate Astropy's geocentric position and rotational velocity at most
    120 s apart, then project both into the instantaneous solar-Z basis.
    The six output columns are x, y, z in metres and vx, vy, vz in m/s.
    Interpolating Cartesian coordinates avoids discontinuities at phi = ±pi.
    """
    station = STATIONS[site]
    knots = np.linspace(first, last, int(np.ceil((last - first) / 120)) + 1)
    times = Time(start_UTC, scale="utc") + knots * unit.s
    pos, vel = station.location.get_gcrs_posvel(times)
    basis = np.array([station._solarZ_basis(t) for t in times])
    xyz = np.einsum("tij,it->tj", basis, pos.xyz.to_value(unit.m))
    speed = np.einsum("tij,it->tj", basis, vel.xyz.to_value(unit.m / unit.s))
    return CubicSpline(knots, np.column_stack((xyz, speed)))


def radial_value(halo, k, station):
    """Interpolate the normalized R_nl at the station radius, in m^(-3/2)."""
    return np.interp(station.R.to_value(unit.m), halo.r.to_value(unit.m),
                     halo.states[k]["R_r"].to_value(unit.m**-1.5))


@lru_cache(maxsize=4)
def basis_fields(frequency_Hz, site, start_UTC, starts, duration_s, rate_Hz, labels):
    """Build complex transverse Rabi envelopes for all requested levels.

    starts is a tuple of offsets in seconds from start_UTC. Return a mapping
    (level, m) -> (intrinsic, boost). Each array has shape (2, windows,
    samples), ordered theta then phi, in mHz. Each mode initially carries
    the full reference mass at SETTINGS["coupling"] with zero initial phase.
    design() applies occupation weights and main() rescales the total mass
    and coupling. Treat the cached arrays as read-only.

    For each normalized spatial mode psi = R Y, the two terms are proportional
    to the transverse gradient of psi and to -i omega v_perp psi / c^2.
    The common Rabi prefactor is c g sqrt(N hbar^3 c / (2 m_a)), where
    N = M / m_a. Divide by 2 pi to convert angular to cyclic frequency.
    """
    intervals = round(duration_s * rate_Hz)
    if intervals < 1 or not np.isclose(intervals, duration_s * rate_Hz):
        raise ValueError("duration times rate must be a positive integer")
    times = np.asarray(starts)[:, None] + np.linspace(0, duration_s, intervals + 1)
    coords = geometry(site, start_UTC, times.min(), times.max())(times.ravel())
    x, y, z, vx, vy, vz = coords.T
    theta, phi = np.arctan2(np.hypot(x, y), z), np.arctan2(y, x)
    east = -vx * np.sin(phi) + vy * np.cos(phi)
    south = (vx * np.cos(phi) + vy * np.sin(phi)) * np.cos(theta) - vz * np.sin(theta)
    # Local directions of increasing theta and phi in the solar-Z frame.
    velocity = np.array([south, east])
    halo = solve(frequency_Hz)[1]
    station = STATIONS[site]
    number = MASSES["reference"] / halo.m_a
    factor = const.c * SETTINGS["coupling"] * np.sqrt(number * const.hbar**3 * const.c / (2 * halo.m_a))
    scale = (factor * unit.m**-2.5).to_value(unit.mHz, equivalencies=unit.dimensionless_angles()) / (2 * np.pi)
    radius = station.R.to_value(unit.m)
    fields = {}
    for k in labels:
        state = halo.states[k]
        ell = state["l"]
        offset = (state["eigenE"] / const.h).to_value(unit.Hz)
        # Removing the common carrier preserves the norm of the mode sum.
        # Keep the full frequency in the boost because the time derivative
        # acts on the physical field before the carrier is removed.
        evolution = scale * radial_value(halo, k, station) * np.exp(-2j * np.pi * offset * times.ravel())
        boost = -2j * np.pi * (frequency_Hz + offset) * velocity / const.c.value**2
        for m in range(-ell, ell + 1):
            Y, derivatives = sph_harm_y(ell, m, theta, phi, diff_n=1)
            angular = derivatives.T.copy() / radius
            angular[1] /= np.sin(theta)
            fields[k, m] = ((angular * evolution).reshape(2, *times.shape),
                            (boost * Y * evolution).reshape(2, *times.shape))
    return fields


def design(case, rate, labels, first_only=False):
    """Prepare a weighted matrix A for each window at the given sampling rate.

    labels covers all cases sharing the field cache. Take only the occupied
    modes in case order. Amplitudes scale as the square root of mass fraction.
    The output shape is (windows, modes, 2 * samples), with both transverse
    components flattened into the last axis. first_only selects window 1
    for the sampling-rate comparison.
    """
    cfg = case["settings"]
    starts = tuple(cfg["starts"].to_value(unit.s))
    fields = basis_fields(cfg["frequency"].to_value(unit.Hz), case["station"], cfg["start_UTC"],
                          starts[:1] if first_only else starts, cfg["duration"].to_value(unit.s),
                          rate.to_value(unit.Hz), labels)
    rows = []
    for k, m, weight in case["modes"]:
        angular, boost = fields[k, m]
        values = angular + boost if case["include_lorentz_boost"] else angular
        rows.append(values * np.sqrt(weight))
    # For L intervals, time-averaged power has weights 1/L in the interior
    # and 1/(2L) at the endpoints. Apply their square roots before squaring.
    matrix = np.stack(rows, axis=2).transpose(1, 2, 0, 3).copy()
    matrix /= np.sqrt(matrix.shape[-1] - 1)
    matrix[..., [0, -1]] /= np.sqrt(2)
    return matrix.reshape(*matrix.shape[:2], -1)


def direct(phases, matrix):
    """Return time RMS in mHz with shape (windows, draws).

    Each row of phases holds exp(i phase) for one draw across all modes.
    Sum complex amplitudes before taking the norm to retain interference.
    The matrix already contains the time-average weights.
    """
    return np.array([np.linalg.norm(phases @ window, axis=1) for window in matrix])


def quadratic(phases, grams):
    """Evaluate the same time RMS using one mode Gram matrix per window.

    With a row of phasors p and weighted matrix A, ||p A||² = p G p†
    for G = A A†. Contract each row with its own conjugate to avoid forming
    a draws-by-draws matrix. The exact power is real and nonnegative.
    Discard imaginary roundoff and clip negative roundoff before sqrt.
    """
    return np.array([np.sqrt(np.maximum(0, np.einsum(
        "ij,ij->i", phases @ gram, phases.conj()).real)) for gram in grams])


def relative_error(a, b):
    """Return max absolute discrepancy divided by peak |b|, or absolute error if b is zero."""
    scale = np.max(np.abs(b))
    return np.max(np.abs(a - b)) / scale if scale else np.max(np.abs(a))


def simulate(case, labels):
    """Validate both estimators and sample a population at reference scale.

    Return (values, check). Each column of values is one phase realization
    in mHz. Rows follow the configured windows. The last row combines that
    draw's window powers with equal weights, excluding gaps. Overlapping
    times would contribute to every window containing them.

    check contains probe timings in seconds and discrepancies for
    validation.csv. Abort on method disagreement above 1e-10, configured
    rate error above 0.001, or failure of the ensemble power check.
    The 0.05 Hz comparison is diagnostic only.
    """
    cfg = case["settings"]
    matrix = design(case, cfg["rate"], labels)
    n = cfg["realizations"]
    size = matrix.shape[1]
    rng = np.random.default_rng(cfg["seed"])
    probe = np.exp(2j * np.pi * rng.random((min(n, 256), size)))
    start = perf_counter()
    expected = direct(probe, matrix)
    direct_s = perf_counter() - start
    start = perf_counter()
    grams = matrix @ matrix.conj().transpose(0, 2, 1)
    setup_s = perf_counter() - start
    start = perf_counter()
    actual = quadratic(probe, grams)
    quadratic_s = perf_counter() - start
    check = dict(method_error=relative_error(actual, expected), direct_s=direct_s,
                 setup_s=setup_s, quadratic_s=quadratic_s, probe_draws=len(probe))
    # Same phases, first observation window. Compare to the fine grid.
    fine = direct(probe[:32], design(case, 1 * unit.Hz, labels, True))
    low = direct(probe[:32], design(case, 0.05 * unit.Hz, labels, True))
    check.update(rate_error=relative_error(expected[:1, :32], fine),
                 low_rate_error=relative_error(low, fine))
    if check["method_error"] > 1e-10 or check["rate_error"] > 0.001:
        raise ArithmeticError(check)
    # Gram construction is paid once. Extrapolate only the per-draw costs.
    use_gram = setup_s + quadratic_s * n / len(probe) < direct_s * n / len(probe)
    check["production"] = "quadratic" if use_gram else "direct"
    # Restart the stream so validation never advances the production draws.
    # Each row has independent phases but is reused across every window.
    rng = np.random.default_rng(cfg["seed"])
    results = np.empty((len(matrix), n))
    if size == 1:
        # A single random phase cancels in the norm, even with a boost.
        results[:] = expected[:, :1]
        check["production"] = "constant"
    else:
        for i in range(0, n, cfg["batch_size"]):
            batch = min(n - i, cfg["batch_size"])
            phases = np.exp(2j * np.pi * rng.random((batch, size)))
            results[:, i:i+batch] = quadratic(phases, grams) if use_gram else direct(phases, matrix)
    # Independent uniform phases give E[p_j conj(p_k)] = delta_jk.
    # Hence E[power] = trace(G) separately in each window. Allow six
    # standard errors of mean power plus roundoff for constant signals.
    analytic = np.trace(grams, axis1=1, axis2=2).real
    power = results**2
    delta = abs(power.mean(axis=1) - analytic)
    tolerance = 6 * power.std(axis=1, ddof=1) / np.sqrt(n) + 1e-12 * analytic
    check["power_error"] = relative_error(power.mean(axis=1), analytic)
    check["power_check"] = bool(np.all(delta <= tolerance))
    if not check["power_check"]:
        raise ArithmeticError(check)
    return np.vstack((results, np.sqrt(power.mean(axis=0)))), check


def statistics(values, bins):
    """Summarize one interval's time RMS samples x in mHz.

    mean and SD are the arithmetic mean and sample standard deviation of x.
    RMS is sqrt(mean(x²)). RMS_SE estimates its Monte Carlo standard error
    by propagating the sampling error of mean(x²) through the square root.
    It excludes systematic uncertainty in the assumed halo and detector.
    p05 and p95 enclose the central 90% of draws.

    Return the statistics dictionary, integer bin counts and edges in mHz.
    Equal edges represent a point mass. Each interval has its own bin edges.
    """
    # Keep one scalar per draw in memory for exact quantiles, then discard it.
    median, p05, p95 = np.percentile(values, [50, 5, 95])
    RMS = np.sqrt(np.mean(values**2))
    SD = values.std(ddof=1)
    SE = (values**2).std(ddof=1) / (2 * RMS * np.sqrt(len(values))) if RMS else 0
    if np.ptp(values) == 0:
        SD = SE = 0.0
        counts, edges = np.array([len(values)]), np.array([median, median])
    else:
        counts, edges = np.histogram(values, bins=bins)
    if counts.sum() != len(values):
        raise ArithmeticError("Missing histogram samples")
    return dict(mean=values.mean(), SD=SD, RMS=RMS, RMS_SE=SE, median=median,
                p05=p05, p95=p95), counts, edges


def write_table(path, rows):
    """Rewrite a CSV checkpoint using the first row's keys as column names."""
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def report(folder, resolved, summaries, checks, seconds, windows):
    """Write summary.md from resolved settings, timing checks and CSV rows.

    The first table shows mean ± SD by window. The combined table uses the
    distribution obtained after combining powers within each realization.
    """
    lines = [
        "# Earth-bound halo Monte Carlo results", "",
        f"{len(summaries)} cases completed in {seconds:.1f} s. All frequencies below are in mHz.",
        "Each draw uses independent uniform mode phases maintained across the observation windows. "
        "The full-run amplitude for a draw is the square root of the mean of its window powers. "
        "See windows.csv for the individual window distributions.",
        "", "## Settings", "",
        "The quantization axis points from Earth toward the Sun (AxionBloch solar-Z frame). "
        "The bias is radial. Frequencies use the norm of the complex transverse components divided by 2π. "
        "This is the Rabi example convention, without a separate circular polarization projection.",
        "The PREM grid has 32,768 points out to 128 Earth radii. "
        "The upper mass uses the mixture fraction between 12,270 and 384,400 km, "
        "a shell limit of 4e-9 Earth masses, and the proposed radius cap with R* = R90.",
        "Window times approximate the scan. See cases.json for resolved mode weights and offsets.",
    ]
    for cfg in {json.dumps(c["settings"], default=encode) for c in resolved}:
        lines.extend(["", "~~~json", json.dumps(json.loads(cfg), indent=2), "~~~"])
    lines += ["", "## Validation", "",
              "Each row of validation.csv compares both methods on shared draws. Errors are maximum "
              "absolute differences divided by the largest reference amplitude in the comparison. "
              "The rate tests use up to 32 draws in the first window against 1 Hz. "
              "The power check uses six Monte Carlo standard errors and a rounding allowance.",
              f"Maximum method discrepancy {max(c['method_error'] for c in checks):.3g}. "
              f"Maximum configured rate discrepancy {max(c['rate_error'] for c in checks):.3g}. "
              f"Maximum 0.05 Hz discrepancy {max(c['low_rate_error'] for c in checks):.3g}. "
              f"Maximum frequency span {max(c['span_mHz'] for c in resolved):.6g} mHz.",
              "", "## One-hour results", "",
              "Each cell gives the **mean ± sample SD** of the time RMS across phase draws, in mHz. "
              "The interval length and start offsets are configurable. See windows.csv for UTC times, "
              "ensemble RMS, SE and percentiles. The eight default windows share the same phase draws.",
              ""]
    grouped = {}
    for row in windows:
        grouped.setdefault(row["case"], []).append(row)
    width = max(map(len, grouped.values()))
    lines += ["| Case | " + " | ".join(f"W{i+1:02d}" for i in range(width)) + " |",
              "|---|" + "---:|" * width]
    for name, rows in grouped.items():
        cells = [f"{row['mean']:.5g} ± {row['SD']:.3g}" for row in rows]
        lines.append("| " + name + " | " + " | ".join(cells + [""] * (width-len(rows))) + " |")
    lines += ["", "## Combined windows by case", "",
              "Mean and sample SD describe the distribution of time RMS values. RMS is the square root "
              "of ensemble mean power. SE is its Monte Carlo standard error from the variance of power "
              "using first-order propagation. P05 and P95 bound the central 90%.",
              "", "| Case | Mass (Earth masses) | Mean | SD | RMS | SE | Median | P05 | P95 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in summaries:
        lines.append("| " + row["case"] + " | " + " | ".join(
            f"{row[k]:.6g}" for k in ("mass_Earth", "mean", "SD", "RMS", "RMS_SE", "median", "p05", "p95")) + " |")
    lines += ["", "Histogram keys use the case name followed by __W01, __W02, … or __all, "
              "then __counts or __edges_mHz. A repeated pair of edges denotes a point mass."]
    (folder / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    """Select cases, reuse common simulations and write a dated run directory.

    Cases differing only in total mass share a reference run. shared_run
    identifies the corresponding timing measurements in validation.csv.
    The CSV tables are checkpointed after each group. Histograms and the
    Markdown report are written only after all groups finish.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--list", action="store_true", help="Print settings and cases without solving or sampling.")
    group.add_argument("--all", action="store_true", help="Run every dictionary in CASES.")
    group.add_argument("--case", action="append", metavar="NAME", help="Run a named case. Repeat to select several.")
    args = parser.parse_args()
    names = {case["name"] for case in CASES}
    if len(names) != len(CASES) or not names:
        parser.error("Provide unique case names")
    if args.list:
        print(json.dumps(SETTINGS, default=encode))
        for case in CASES:
            print(json.dumps(case, default=encode))
        return
    if args.case and set(args.case) - names:
        parser.error("Unknown case. Use --list")
    start = perf_counter()
    groups = {}
    resolved = []
    for case in CASES:
        if args.case and case["name"] not in args.case:
            continue
        try:
            item = resolve(case)
        except Exception as exc:
            raise ValueError(f"{case['name']}: {exc}") from exc
        resolved.append(item)
        key = json.dumps([item["station"], item["settings"], item["include_lorentz_boost"],
                          item["modes"]], default=encode)
        groups.setdefault(key, []).append(item)
    folder = Path(__file__).parent / "outputs" / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f_UTC")
    folder.mkdir(parents=True)
    print(folder, flush=True)
    marker = folder / "INCOMPLETE"
    marker.touch()
    (folder / "cases.json").write_text(json.dumps(resolved, default=encode, indent=2), encoding="utf-8")
    summaries, windows, checks, histograms = [], [], [], {}
    labels = tuple(sorted({k for item in resolved for k in item["level_fractions"]}))
    for items in sorted(groups.values(), key=lambda items: items[0]["station"]):
        base = items[0]
        print(f"{perf_counter()-start:.1f}s {len(summaries)}/{len(resolved)} {base['name']}", flush=True)
        values, check = simulate(base, labels)
        for item in items:
            cfg = item["settings"]
            # At fixed mode fractions the amplitude scales as |g| sqrt(M).
            # Scale each RMS draw before calculating statistics and bin edges.
            scale = (np.sqrt(item["total_mass"] / MASSES["reference"]) *
                     cfg["coupling"] / SETTINGS["coupling"]).to_value(unit.one)
            name = item["name"]
            checks.append(dict(case=name, shared_run=base["name"], **check))
            for j, samples in enumerate(values):
                full = j == len(values)-1
                interval = "all" if full else f"W{j+1:02d}"
                stats, counts, edges = statistics(samples * scale, cfg["bins"])
                row = dict(case=name, mass_Earth=item["total_mass"].value, **stats)
                if full:
                    summaries.append(row)
                else:
                    stamp = Time(cfg["start_UTC"]) + cfg["starts"][j]
                    windows.append(dict(row, window=interval, start_UTC=stamp.utc.isot))
                prefix = f"{name}__{interval}"
                histograms[prefix + "__counts"] = counts
                histograms[prefix + "__edges_mHz"] = edges
        write_table(folder / "summary.csv", summaries)
        write_table(folder / "windows.csv", windows)
        write_table(folder / "validation.csv", checks)
    np.savez_compressed(folder / "histograms.npz", **histograms)
    report(folder, resolved, summaries, checks, perf_counter() - start, windows)
    marker.unlink()
    print(f"Completed {len(summaries)} cases in {perf_counter()-start:.1f}s")


if __name__ == "__main__":
    with iers.conf.set_temp("auto_download", False):
        main()
