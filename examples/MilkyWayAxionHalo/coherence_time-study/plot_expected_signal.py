"""Compare saved methanol simulations with the expected linear response."""

import pickle
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from astropy import units as unit
from astropy.time import Time
from astropy.utils import iers

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from axionbloch.Station import Mainz


if __name__ == "__main__":
    plt.rcParams.update({
        "font.size": 22.5,
        "axes.titlesize": 27,
        "axes.labelsize": 22.5,
        "xtick.labelsize": 22.5,
        "ytick.labelsize": 22.5,
        "legend.fontsize": 22.5,
    })
    output_dir = Path(__file__).parent / "outputs"
    with (output_dir / "methanol_200MHz_grad_perp.pkl").open("rb") as file:
        data = pickle.load(file)

    simu = data["simulation"]
    time_s = data["time_s"]
    tau_a = data["tau_a_s"]
    nu_a = simu.axion.nu_a
    gamma = simu.sample.gamma.to_value(unit.rad / unit.s / unit.T)
    sample_FWHM_Hz = (nu_a * simu.magnet.FWHM).to_value(unit.Hz)
    decay_rate = 1 / simu.sample.T2.to_value(unit.s) + np.pi * sample_FWHM_Hz
    T2star = 1 / decay_rate

    # Reconstruct the same discrete, normalized spectrum used in the simulation.
    with iers.conf.set_temp("auto_download", False), iers.conf.set_temp("auto_max_age", None):
        line = simu.axion.findLineshape(
            Mainz, Time(data["utc"], scale="utc"), case="grad_perp",
            projection_axis=data["axis"],
        )
    dt = time_s[1] - time_s[0]
    offsets_Hz = np.fft.fftfreq(len(time_s), d=dt)
    power = np.interp(
        offsets_Hz, (line["frequencies"] - nu_a).to_value(unit.Hz),
        line["lineshape"].to_value(1 / unit.Hz), left=0, right=0,
    )
    power /= power.sum()

    # Each frequency bin responds as (exp(i*omega*t)-exp(-t/T2*))/
    # (1/T2*+i*omega). Independent complex Gaussian bins add in variance.
    denominator = decay_rate + 2j * np.pi * offsets_Hz
    mean_response = np.empty_like(time_s)
    for start in range(0, len(time_s), 200):
        t = time_s[start:start + 200, None]
        response = (np.exp(2j * np.pi * t * offsets_Hz) - np.exp(-decay_rate * t)) / denominator
        rms = gamma * data["B_rms_T"] * np.sqrt(np.sum(power * np.abs(response)**2, axis=1))
        mean_response[start:start + 200] = np.sqrt(np.pi) / 2 * rms

    coherent = (np.sqrt(np.pi) / 2 * gamma * data["B_rms_T"] * T2star
                * (1 - np.exp(-time_s / T2star)))
    mean = simu.Mxy_mrs
    std = simu.Mxy_srs
    for name, end_time, xlabel, scale in (
        ("first_1_tau", tau_a, r"Time / $\tau_a$", tau_a),
        ("first_5_tau", 5 * tau_a, r"Time / $\tau_a$", tau_a),
        ("full_duration", time_s[-1], "Time (ms)", 1e-3),
    ):
        selected = time_s <= end_time
        fig, ax = plt.subplots(figsize=(16, 9), layout="constrained")
        ax.fill_between(time_s[selected] / scale, (mean - std)[selected] * 1e12,
                        (mean + std)[selected] * 1e12, color="tab:blue", alpha=0.16,
                        label="Simulation: mean ± 1 standard deviation")
        ax.plot(time_s[selected] / scale, mean[selected] * 1e12, color="tab:blue", label="Simulation: mean", linewidth=4)
        ax.plot(time_s[selected] / scale, mean_response[selected] * 1e12, color="tab:red",
                linestyle="--", linewidth=4, label="Expected: full lineshape")
        ax.plot(
            time_s[selected] / scale,
            coherent[selected] * 1e12,
            color="tab:orange",
            linestyle=":",
            linewidth=4,
            label=r"Expected: Approximate",
        )
        if name == "full_duration":
            ax.axvline(tau_a / scale, color="0.45", linestyle="--", linewidth=4, label=r"$\tau_a$")
        ax.set(xlabel=xlabel, ylabel=r"Mean $|M_{xy}|/M_{\rm eqb}$ ($10^{-12}$)",
               title=rf"MW axion response at 200 MHz: $\tau_a={tau_a * 1e3:.3f}$ ms, "
                     + rf"$T_2^*={T2star * 1e3:.3f}$ ms")
        ax.set_xlim(0, end_time / scale)
        ax.set_ylim(bottom=0)
        time_axis = ax.secondary_xaxis(
            "top", functions=(lambda value: value * scale, lambda value: value / scale)
        )
        time_axis.set_xlabel("Time (s)")
        ax.grid(alpha=0.25)
        ax.legend(loc="lower right")
        output = output_dir / f"methanol_200MHz_expected_{name}.png"
        fig.savefig(output, dpi=200)
        plt.close(fig)
        print(f"Saved {output}")
    print(f"T2* = {T2star:.6g} s; expected final mean = {mean_response[-1]:.6g}")
