"""Compare saved equal-population 2p Rabi frequencies at two stations."""

from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import numpy as np
from astropy import units as unit

output_dir = Path(__file__).parent / "outputs"
input_files = [
    output_dir / "rabi_distributions.pkl",
    output_dir / "rabi_distributions_Baltimore.pkl",
]

if __name__ == "__main__":
    data = []
    for path in input_files:
        with path.open("rb") as file:
            data.append(pickle.load(file))

    reference = data[0]
    reference_result = reference["results"]["2p equal m"]
    for item in data[1:]:
        result = item["results"]["2p equal m"]
        if not np.allclose((item["times"] - reference["times"]).to_value(unit.s), 0):
            raise ValueError("The station results have different observation times.")
        if result["phases_rad"] != reference_result["phases_rad"]:
            raise ValueError("The station results have different initial phases.")
        if result["mass_M_earth"] != reference_result["mass_M_earth"]:
            raise ValueError("The station results have different state masses.")
        if item["nu_a"] != reference["nu_a"] or item["g_aNN"] != reference["g_aNN"]:
            raise ValueError("The station results have different axion parameters.")

    elapsed_hours = (reference["times"] - reference["times"][0]).to_value(unit.hour)
    fig, axes = plt.subplots(
        3, 1, figsize=(5.5, 5.0), dpi=300, sharex=True, sharey=True,
    )
    labels = [r"\Omega_a^r", r"\Omega_a^\theta", r"\Omega_a^\varphi"]
    for item, color, linestyle in zip(data, ("tab:blue", "tab:green"), ("-", "--")):
        values = item["results"]["2p equal m"]["Omega_components_mHz"]
        for ax, component in zip(axes, values):
            ax.plot(elapsed_hours, component, color=color, linestyle=linestyle,
                    label=item["station"])

    for ax, label in zip(axes, labels):
        ax.set_ylabel(f"${label}$\n$\\left(\\mathrm{{mHz}}\\right)$")
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2,
                   frameon=False, fontsize=8)
    axes[-1].set_xlabel("Time (hour) from 2022-12-14 13:01 CET")
    fig.tight_layout()
    output = output_dir / "rabi_2p_equal_Mainz_Baltimore.pdf"
    fig.savefig(output, bbox_inches="tight")
    print(f"Saved {output}")
    plt.show()
