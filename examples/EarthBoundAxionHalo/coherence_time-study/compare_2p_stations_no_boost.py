"""Compare Mainz and Baltimore for the same equal-population 2p field."""

from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import numpy as np
from astropy import constants as const
from astropy import units as unit
from astropy.utils import iers

from rabi_distributions import (
    EarthBoundAxionHalo, MASS_2P_EQUAL, g_aNN, grid_extent, grid_points,
    nu_a, phase_seed, start, window_offsets, window_starts,
)
from axionbloch.Station import Baltimore, Mainz

if __name__ == "__main__":
    times = (start + window_starts[:, None] + window_offsets[None, :]).reshape(-1)
    elapsed_s = (times - start).to_value(unit.s)
    mass = MASS_2P_EQUAL * unit.M_earth
    halo = EarthBoundAxionHalo(
        nu_a=nu_a, N=grid_points, extent=grid_extent,
        g_aNN=g_aNN, maxTotalDMmass=mass,
    )
    halo.solve_TISE_3D(l_vals=[1], max_n_r=5)

    rng = np.random.default_rng(phase_seed)
    phases = {("2p", m): rng.uniform(0, 2 * np.pi) for m in (-1, 0, 1)}
    offset_Hz = (halo.states["2p"]["eigenE"] / const.h).to_value(unit.Hz)
    evolution = np.exp(-2j * np.pi * offset_Hz * elapsed_s)
    Omega_factor = const.c * g_aNN * np.sqrt(
        halo.N_a * const.hbar**3 * const.c / (2 * halo.m_a)
    )
    gradient_keys = ("grad_r", "grad_theta", "grad_phi")
    results = {}
    with iers.conf.set_temp("auto_download", False), iers.conf.set_temp("auto_max_age", None):
        for station in (Mainz, Baltimore):
            combined = None
            for mode, phase in phases.items():
                gradients = halo.findGradientsOverTime(
                    stateCoefficients={mode: 1}, station=station, meas_times=times,
                    truncRadius=3 * unit.R_earth, include_lorentz_boost=False,
                )
                mode_gradient = unit.Quantity([gradients[key] for key in gradient_keys])
                mode_gradient *= np.exp(1j * phase) * evolution / np.sqrt(3)
                combined = mode_gradient if combined is None else combined + mode_gradient
            results[station.name] = (Omega_factor * np.abs(combined)).to_value(
                unit.mHz, equivalencies=unit.dimensionless_angles()
            )

    fig, axes = plt.subplots(3, 1, figsize=(5.5, 5.0), dpi=300, sharex=True, sharey=True)
    for (name, values), color, linestyle in zip(
        results.items(), ("tab:blue", "tab:green"), ("-", "--")
    ):
        for ax, component in zip(axes, values):
            ax.plot(elapsed_s / 3600, component, color=color, linestyle=linestyle, label=name)
    for ax, label in zip(axes, (r"\Omega_a^r", r"\Omega_a^\theta", r"\Omega_a^\varphi")):
        ax.set_ylabel(f"${label}$\n$\\left(\\mathrm{{mHz}}\\right)$")
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2,
                   frameon=False, fontsize=8)
    axes[-1].set_xlabel("Time (hour) from 2022-12-14 13:01 CET")
    fig.suptitle("Equal-population 2p, without Lorentz boost", y=1.04)
    fig.tight_layout()
    output_dir = Path(__file__).parent / "outputs"
    output_dir.mkdir(exist_ok=True)
    fig.savefig(output_dir / "rabi_2p_equal_Mainz_Baltimore_no_boost.pdf", bbox_inches="tight")
    with (output_dir / "rabi_2p_equal_Mainz_Baltimore_no_boost.pkl").open("wb") as file:
        pickle.dump(
            {"results_mHz": results, "times": times, "phases_rad": phases,
             "mass": mass, "nu_a": nu_a, "g_aNN": g_aNN,
             "include_lorentz_boost": False},
            file, protocol=pickle.HIGHEST_PROTOCOL,
        )
    print(f"Saved results to {output_dir}")
    plt.show()
