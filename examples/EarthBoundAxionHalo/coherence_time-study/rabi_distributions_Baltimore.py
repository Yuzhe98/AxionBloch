"""Compare Rabi-frequency components for Earth-bound halo mixtures.

Each state mass is the total over its m substates. The three configurations
are independent halo hypotheses.
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import pickle
import sys

import matplotlib.pyplot as plt
import numpy as np
from astropy import constants as const
from astropy import units as unit
from astropy.time import Time
from astropy.utils import iers

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from axionbloch.EarthBoundAxionHalo import EarthBoundAxionHalo
from axionbloch.Station import Baltimore

# Enter physical masses in Earth masses for each configuration.
MASS_2P_EQUAL = 3.1e-4
MASS_2P_UNEQUAL = 3.1e-4
MASS_PER_STATE = {
    "1s": 3.8e-3, "2p": 3.1e-4, "2s": 7.0e-6, "3d": 1.2e-5,
    "3p": 4.2e-7, "4f": 6.9e-7, "3s": 4.5e-8, "4d": 5.0e-8,
    "4p": 1.2e-8, "5g": 6.5e-8, "5f": 1.2e-8,
}

# Random phases are independent per mode. Choose "zero" or "custom" if desired.
phase_setting = "random"
phase_seed = 10
custom_phases = {}  # Maps (state, m) to phase in radians.

nu_a = 1.348585 * unit.MHz
g_aNN = 1e-9 / unit.GeV
station = Baltimore
start = Time(datetime(2022, 12, 14, 13, 1, tzinfo=timezone(timedelta(hours=1))))
window_starts = np.linspace(0, 8, 8) * unit.hour
window_offsets = np.linspace(0, 60, 12) * unit.minute
grid_points = 2**12
grid_extent = 128 * unit.R_earth

if __name__ == "__main__":
    configurations = {
        "2p equal m": ({"2p": MASS_2P_EQUAL}, {"2p": {-1: 1/3, 0: 1/3, 1: 1/3}}),
        "2p 67/22/11": ({"2p": MASS_2P_UNEQUAL}, {"2p": {-1: 0.67, 0: 0.22, 1: 0.11}}),
        "1s–5f mixture": (MASS_PER_STATE, {}),
    }
    for label, (masses, _) in configurations.items():
        if any(mass is None for mass in masses.values()):
            raise ValueError(f"Set all state masses in Earth masses before running: {label}")
        if any(not np.isfinite(mass) or mass < 0 for mass in masses.values()) or sum(masses.values()) <= 0:
            raise ValueError(f"State masses for {label} must be finite, nonnegative, and have a positive sum.")
    if phase_setting not in {"random", "zero", "custom"}:
        raise ValueError("phase_setting must be 'random', 'zero', or 'custom'.")

    times = (start + window_starts[:, None] + window_offsets[None, :]).reshape(-1)
    elapsed_s = (times - start).to_value(unit.s)
    halo = EarthBoundAxionHalo(
        nu_a=nu_a, N=grid_points, extent=grid_extent,
        g_aNN=g_aNN, maxTotalDMmass=1 * unit.M_earth,
    )
    halo.solve_TISE_3D(l_vals=[0, 1, 2, 3, 4], max_n_r=5)

    # Compute each mode's complex gradient once and reuse it across mixtures.
    modes = [
        (name, m)
        for name in MASS_PER_STATE
        for m in range(-halo.states[name]["l"], halo.states[name]["l"] + 1)
    ]
    gradients = {}
    with iers.conf.set_temp("auto_download", False), iers.conf.set_temp("auto_max_age", None):
        for mode in modes:
            result = halo.findGradientsOverTime(
                stateCoefficients={mode: 1}, station=station, meas_times=times,
                truncRadius=3 * unit.R_earth, include_lorentz_boost=True,
            )
            gradients[mode] = (result["grad_r"], result["grad_theta"], result["grad_phi"])

    rng = np.random.default_rng(phase_seed)
    results = {}
    fig, axes = plt.subplots(
        3, 1, figsize=(5.5, 5.0), dpi=300, sharex=True, sharey=True,
    )
    colors = ["tab:blue", "tab:green", "tab:purple"]
    linestyles = [":", "-", "-."]
    components = [r"\Omega_a^r", r"\Omega_a^\theta", r"\Omega_a^\varphi"]
    for zorder, ((label, (masses, distributions)), color, linestyle) in enumerate(
        zip(configurations.items(), colors, linestyles), start=2,
    ):
        total_mass = sum(masses.values()) * unit.M_earth
        halo.N_a = total_mass / halo.m_a
        factor = const.c * g_aNN * np.sqrt(halo.N_a * const.hbar**3 * const.c / (2 * halo.m_a))
        combined = None
        chosen_phases = {}
        for mode in modes:
            name, m = mode
            mass = masses.get(name, 0)
            if mass == 0:
                continue
            l = halo.states[name]["l"]
            fraction = distributions.get(name, {}).get(m, 1 / (2 * l + 1))
            if phase_setting == "random":
                phase = rng.uniform(0, 2 * np.pi)
            elif phase_setting == "zero":
                phase = 0.0
            else:
                phase = custom_phases[mode]
            chosen_phases[mode] = phase
            coefficient = np.sqrt(mass * fraction / total_mass.to_value(unit.M_earth))
            offset_Hz = (halo.states[name]["eigenE"] / const.h).to_value(unit.Hz)
            evolution = coefficient * np.exp(1j * phase - 2j * np.pi * offset_Hz * elapsed_s)
            mode_components = unit.Quantity([gradient * evolution for gradient in gradients[mode]])
            combined = mode_components if combined is None else combined + mode_components
        Omega_components = (factor * np.abs(combined)).to_value(
            unit.mHz, equivalencies=unit.dimensionless_angles()
        )
        Omega_transverse = np.sqrt(np.sum(Omega_components[1:]**2, axis=0)) / (2 * np.pi)
        RMS = np.sqrt(np.mean(Omega_transverse.reshape(8, 12)**2, axis=1))
        results[label] = {
            "mass_M_earth": masses, "phases_rad": chosen_phases,
            "Omega_components_mHz": Omega_components, "RMS_transverse_over_2pi_mHz": RMS,
        }
        for ax, values in zip(axes, Omega_components):
            ax.plot(elapsed_s / 3600, values, color=color, linestyle=linestyle,
                    label=label, zorder=zorder)

    for ax, Omega_label in zip(axes, components):
        ax.set_ylabel(f"${Omega_label}$\n$\\left(\\mathrm{{mHz}}\\right)$")
    axes[0].legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2,
        frameon=False, fontsize=7,
    )
    axes[-1].set_xlabel("Time (hour) from 2022-12-14 13:01 CET")
    fig.suptitle("Baltimore", y=1.05)
    fig.tight_layout()
    output_dir = Path(__file__).parent / "outputs"
    output_dir.mkdir(exist_ok=True)
    fig.savefig(output_dir / "rabi_distributions_Baltimore.pdf", bbox_inches="tight")
    with (output_dir / "rabi_distributions_Baltimore.pkl").open("wb") as file:
        pickle.dump({"results": results, "times": times, "phase_setting": phase_setting,
                     "phase_seed": phase_seed, "nu_a": nu_a, "g_aNN": g_aNN,
                     "station": station.name}, file, protocol=pickle.HIGHEST_PROTOCOL)
    plt.show()
