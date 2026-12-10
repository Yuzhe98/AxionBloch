"""Phase-ensemble RMS Rabi components for equal-population 2p substates."""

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

num_realizations = 100_000

if __name__ == "__main__":
    times = (start + window_starts[:, None] + window_offsets[None, :]).reshape(-1)
    elapsed_hours = (times - start).to_value(unit.hour)
    mass = MASS_2P_EQUAL * unit.M_earth
    halo = EarthBoundAxionHalo(
        nu_a=nu_a, N=grid_points, extent=grid_extent,
        g_aNN=g_aNN, maxTotalDMmass=mass,
    )
    halo.solve_TISE_3D(l_vals=[1], max_n_r=5)
    Omega_factor = const.c * g_aNN * np.sqrt(
        halo.N_a * const.hbar**3 * const.c / (2 * halo.m_a)
    )

    # One phase draw is shared by the two stations for each realization.
    rng = np.random.default_rng(phase_seed)
    coefficients = np.exp(1j * rng.uniform(0, 2 * np.pi, (num_realizations, 3))) / np.sqrt(3)
    covariance = coefficients.T @ coefficients.conj() / num_realizations
    gradient_keys = ("grad_r", "grad_theta", "grad_phi")
    results = {}
    with iers.conf.set_temp("auto_download", False), iers.conf.set_temp("auto_max_age", None):
        for station in (Mainz, Baltimore):
            mode_Omega = []
            for m in (-1, 0, 1):
                gradients = halo.findGradientsOverTime(
                    stateCoefficients={("2p", m): 1}, station=station, meas_times=times,
                    truncRadius=3 * unit.R_earth, include_lorentz_boost=False,
                )
                mode_gradient = unit.Quantity([gradients[key] for key in gradient_keys])
                mode_Omega.append(
                    (Omega_factor * mode_gradient).to_value(
                        unit.mHz, equivalencies=unit.dimensionless_angles()
                    )
                )
            mode_Omega = np.asarray(mode_Omega)
            mean_power = np.einsum("mn,mct,nct->ct", covariance, mode_Omega, mode_Omega.conj()).real
            analytic_power = np.mean(np.abs(mode_Omega)**2, axis=0)
            amplitude_sum = np.zeros_like(mean_power)
            for first in range(0, num_realizations, 1000):
                amplitudes = np.abs(
                    coefficients[first:first + 1000] @ mode_Omega.reshape(3, -1)
                )
                amplitude_sum += amplitudes.sum(axis=0).reshape(mean_power.shape)
            mean_amplitude = amplitude_sum / num_realizations
            amplitude_std = np.sqrt(np.maximum(mean_power - mean_amplitude**2, 0))
            results[station.name] = {
                "RMS_mHz": np.sqrt(np.maximum(mean_power, 0)),
                "analytic_RMS_mHz": np.sqrt(analytic_power),
                "mean_amplitude_mHz": mean_amplitude,
                "amplitude_std_mHz": amplitude_std,
            }

    fig, axes = plt.subplots(3, 2, figsize=(8.0, 5.0), dpi=300, sharex=True, sharey=True)
    for column, (name, result) in enumerate(results.items()):
        axes[0, column].set_title(name)
        for row, (values, std) in enumerate(zip(result["RMS_mHz"], result["amplitude_std_mHz"])):
            ax = axes[row, column]
            ax.plot(elapsed_hours, values, color="tab:blue", label="RMS")
            ax.fill_between(elapsed_hours, values - std, values + std,
                            color="tab:blue", alpha=0.2, label=r"RMS $\pm$ std($|\Omega|$)")
    for ax, label in zip(axes[:, 0], (r"\Omega_a^r", r"\Omega_a^\theta", r"\Omega_a^\varphi")):
        ax.set_ylabel(f"RMS ${label}$\n$\\left(\\mathrm{{mHz}}\\right)$")
    axes[0, 0].legend(loc="lower center", bbox_to_anchor=(1.03, 1.25), ncol=2,
                      frameon=False, fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Time (hour) from 2022-12-14 13:01 CET")
    fig.suptitle(f"Equal 2p populations, {num_realizations:,} phases, no boost", y=1.06)
    fig.tight_layout()
    output_dir = Path(__file__).parent / "outputs"
    output_dir.mkdir(exist_ok=True)
    fig.savefig(output_dir / "mc_2p_RMS_Mainz_Baltimore.pdf", bbox_inches="tight")
    with (output_dir / "mc_2p_RMS_Mainz_Baltimore.pkl").open("wb") as file:
        pickle.dump(
            {"results": results, "times": times, "num_realizations": num_realizations,
             "phase_seed": phase_seed, "mass": mass, "nu_a": nu_a, "g_aNN": g_aNN,
             "include_lorentz_boost": False},
            file, protocol=pickle.HIGHEST_PROTOCOL,
        )
    for name, result in results.items():
        scale = np.max(result["analytic_RMS_mHz"])
        error = np.max(np.abs(result["RMS_mHz"] - result["analytic_RMS_mHz"])) / scale
        print(f"{name}: max Monte Carlo deviation / peak analytic RMS = {error:.3%}")
    plt.show()
