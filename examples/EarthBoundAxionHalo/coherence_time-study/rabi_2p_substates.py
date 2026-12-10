"""Compare the Rabi-frequency components of the three pure 2p substates."""

from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import numpy as np
from astropy import units as unit
from astropy.utils import iers

from rabi_distributions import (
    EarthBoundAxionHalo,
    MASS_2P_EQUAL,
    g_aNN,
    grid_extent,
    grid_points,
    nu_a,
    start,
    station,
    window_offsets,
    window_starts,
)

# Each configuration puts this same total mass into one 2p substate.
halo_mass = MASS_2P_EQUAL * unit.M_earth

if __name__ == "__main__":
    times = (start + window_starts[:, None] + window_offsets[None, :]).reshape(-1)
    elapsed_hours = (times - start).to_value(unit.hour)
    halo = EarthBoundAxionHalo(
        nu_a=nu_a, N=grid_points, extent=grid_extent,
        g_aNN=g_aNN, maxTotalDMmass=halo_mass,
    )
    halo.solve_TISE_3D(l_vals=[1], max_n_r=1)

    fig, axes = plt.subplots(
        3, 1, figsize=(5.5, 5.0), dpi=300, sharex=True, sharey=True,
    )
    components = [
        ("Omega_a_r", r"\Omega_a^r"),
        ("Omega_a_theta", r"\Omega_a^\theta"),
        ("Omega_a_phi", r"\Omega_a^\varphi"),
    ]
    results = {}
    with iers.conf.set_temp("auto_download", False), iers.conf.set_temp("auto_max_age", None):
        for zorder, (m, color, linestyle) in enumerate(
            zip((-1, 0, 1), ("tab:blue", "tab:green", "tab:purple"), (":", "-", "-.")),
            start=2,
        ):
            result = halo.findOmega_aOverTime(
                stateCoefficients={("2p", m): 1.0},
                station=station, meas_times=times, truncRadius=3 * unit.R_earth,
                g_aNN=g_aNN, include_lorentz_boost=True,
            )
            results[m] = {key: result[key] for key, _ in components}
            for ax, (key, _) in zip(axes, components):
                ax.plot(elapsed_hours, result[key].to_value(unit.mHz),
                        label=f"$2p$, $m={m}$", color=color,
                        linestyle=linestyle, zorder=zorder)

    for ax, (_, label) in zip(axes, components):
        ax.set_ylabel(f"${label}$\n$\\left(\\mathrm{{mHz}}\\right)$")
    axes[0].legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3,
        frameon=False, fontsize=7,
    )
    axes[-1].set_xlabel("Time (hour) from 2022-12-14 13:01 CET")
    fig.tight_layout()
    output_dir = Path(__file__).parent / "outputs"
    output_dir.mkdir(exist_ok=True)
    fig.savefig(output_dir / "rabi_2p_substates.pdf", bbox_inches="tight")
    with (output_dir / "rabi_2p_substates.pkl").open("wb") as file:
        pickle.dump(
            {"results": results, "times": times, "halo_mass": halo_mass,
             "nu_a": nu_a, "g_aNN": g_aNN, "station": station.name,
             "grid_points": grid_points, "grid_extent": grid_extent},
            file, protocol=pickle.HIGHEST_PROTOCOL,
        )
    print(f"Saved results to {output_dir}")
    plt.show()
