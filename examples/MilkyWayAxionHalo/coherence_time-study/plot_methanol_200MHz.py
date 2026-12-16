"""Plot the first one and five linewidth-based coherence times."""

import pickle
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from astropy import units as unit

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

input_path = Path(__file__).parent / "outputs" / "methanol_200MHz_grad_perp.pkl"

if __name__ == "__main__":
    plt.rcParams.update({
        "font.size": 22.5,
        "axes.titlesize": 27,
        "axes.labelsize": 22.5,
        "xtick.labelsize": 22.5,
        "ytick.labelsize": 22.5,
        "legend.fontsize": 22.5,
    })
    with input_path.open("rb") as file:
        data = pickle.load(file)
    simu = data["simulation"]
    timeStamp = data["time_s"]
    tau_a = data["tau_a_s"]
    nu_a_MHz = simu.axion.nu_a.to_value(unit.MHz)
    FWHM_ppm = data["axion_FWHM_Hz"] / simu.axion.nu_a.to_value(unit.Hz) * 1e6
    end_time = 5 * tau_a
    if timeStamp[-1] < end_time:
        raise ValueError("The saved simulation does not cover five coherence times.")
    for num_tau in (1, 5):
        selected = timeStamp <= num_tau * tau_a
        fig, ax00 = plt.subplots(figsize=(16, 9), layout="constrained")
        mean = simu.Mxy_mrs[selected]
        std = simu.Mxy_srs[selected]
        ax00.plot(timeStamp[selected] / tau_a, mean, color="tab:blue", label="Mean")
        ax00.fill_between(
            timeStamp[selected] / tau_a, mean - std, mean + std,
            color="tab:blue", alpha=0.16, label="Mean ± standard deviation",
        )
        ax00.set_xlabel(r"Time / $\tau_a$")
        ax00.set_ylabel(r"$|M_{xy}| / M_{\mathrm{eqb}}$")
        ax00.set_title(
            f"{data['station']} at {data['utc']} UTC\n"
            + rf"$\nu_a={nu_a_MHz:g}$ MHz, FWHM$_a={FWHM_ppm:.4g}$ ppm"
            "\n"
            + rf"$\tau_a=1/(\pi\,\mathrm{{FWHM}}_a\,\nu_a)={tau_a * 1e3:.4g}$ ms"
            + f"\n{data['num_runs']} realizations"
        )
        ax00.set_xlim(0, num_tau)
        ax00.grid(alpha=0.25)
        ax00.legend()
        output = input_path.with_name(f"methanol_200MHz_first_{num_tau}_tau.png")
        fig.savefig(output, dpi=200)
        print(f"tau_a = {tau_a:.6g} s; saved {output}")
    plt.show()
