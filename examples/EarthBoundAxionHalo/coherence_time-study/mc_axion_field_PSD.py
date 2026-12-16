"""Monte Carlo PSD of the local scalar axion field for bound-state mixtures.

The complex envelope omits the common Compton carrier. Its FFT uses the
negative-frequency field convention, so its horizontal axis is nu - nu_a.
"""

import argparse
from pathlib import Path
import pickle

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from astropy import constants as const
from astropy import units as unit
from astropy.utils import iers
from scipy.special import sph_harm_y

from rabi_distributions import EarthBoundAxionHalo, MASS_PER_STATE, nu_a, start, station

# Masses are in Earth masses and split equally over each state's m substates.
state_masses = MASS_PER_STATE.copy()
num_realizations = 1000
phase_seed = 10
duration_s = 3600.0
rate_Hz = 1.0
station_update_s = 60.0
grid_points = 2**15
grid_extent = 128 * unit.R_earth

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration-hours", type=float, default=duration_s / 3600,
                        help="Simulation duration in hours.")
    args = parser.parse_args()
    duration_s = args.duration_hours * 3600
    if any(not np.isfinite(mass) or mass < 0 for mass in state_masses.values()):
        raise ValueError("Masses must be finite and nonnegative.")
    total_mass = sum(state_masses.values())
    if total_mass <= 0 or num_realizations < 1:
        raise ValueError("Total mass and number of realizations must be positive.")
    num_samples = round(duration_s * rate_Hz)
    if num_samples < 2 or not np.isclose(num_samples, duration_s * rate_Hz):
        raise ValueError("duration_s * rate_Hz must be an integer of at least two.")
    if station_update_s <= 0:
        raise ValueError("station_update_s must be positive.")
    timeStamp = np.arange(num_samples) / rate_Hz

    halo = EarthBoundAxionHalo(nu_a=nu_a, N=grid_points, extent=grid_extent)
    orbital_labels = {label: l for l, label in enumerate(halo.orbitalLabels)}
    angular_momenta = sorted({orbital_labels[name[-1]] for name in state_masses})
    max_n_r = max(int(name[:-1]) - orbital_labels[name[-1]] for name in state_masses)
    halo.solve_TISE_3D(l_vals=angular_momenta, max_n_r=max_n_r)

    # Evaluate the station position in the halo frame at coarse time intervals,
    # then interpolate the smooth spherical-harmonic phasors to the FFT grid.
    update_times = np.arange(0, timeStamp[-1], station_update_s)
    update_times = np.append(update_times, timeStamp[-1])
    theta, phi = [], []
    with iers.conf.set_temp("auto_download", False):
        for elapsed in update_times:
            _, theta_i, phi_i = station.in_solarZ_frame(start + elapsed * unit.s)
            theta.append(theta_i.to_value(unit.rad))
            phi.append(phi_i.to_value(unit.rad))
    theta = np.asarray(theta)
    phi = np.asarray(phi)

    modes = []
    offsets_Hz = []
    mode_amplitudes = []
    radial_grid = halo.r.to_value(unit.R_earth)
    if not radial_grid[0] <= station.R.to_value(unit.R_earth) <= radial_grid[-1]:
        raise ValueError("Station radius lies outside the solved grid.")
    for name, mass in state_masses.items():
        if mass == 0:
            continue
        state = halo.states[name]
        l = state["l"]
        radial = np.interp(
            station.R.to_value(unit.R_earth), radial_grid,
            state["R_r"].to_value(unit.R_earth**(-1.5)),
        )
        offset_Hz = (state["eigenE"] / const.h).to_value(unit.Hz)
        if abs(offset_Hz) >= rate_Hz / 2:
            raise ValueError(f"{name} lies outside the sampled frequency range.")
        for m in range(-l, l + 1):
            angular = sph_harm_y(l, m, theta, phi)
            interpolated = np.interp(timeStamp, update_times, angular.real) + 1j * np.interp(
                timeStamp, update_times, angular.imag
            )
            weight = np.sqrt(mass / total_mass / (2 * l + 1))
            modes.append((name, m))
            offsets_Hz.append(offset_Hz)
            mode_amplitudes.append(weight * radial * interpolated * np.exp(-2j * np.pi * offset_Hz * timeStamp))
    mode_amplitudes = np.asarray(mode_amplitudes)
    offsets_Hz = np.asarray(offsets_Hz)

    rng = np.random.default_rng(phase_seed)
    PSD_mean = np.zeros(num_samples)
    PSD_M2 = np.zeros(num_samples)
    mean_power_sum = 0.0
    for realization in range(num_realizations):
        phases = np.exp(1j * rng.uniform(0, 2 * np.pi, len(modes)))
        field = phases @ mode_amplitudes
        spectrum = np.fft.ifft(field) * num_samples
        PSD = np.abs(spectrum)**2 / (rate_Hz * num_samples)
        delta = PSD - PSD_mean
        PSD_mean += delta / (realization + 1)
        PSD_M2 += delta * (PSD - PSD_mean)
        mean_power_sum += np.mean(np.abs(field)**2)
    mean_PSD = np.fft.fftshift(PSD_mean)
    std_PSD = np.fft.fftshift(np.sqrt(PSD_M2 / num_realizations))
    mean_power = mean_power_sum / num_realizations
    if mean_power <= 0:
        raise ValueError("The chosen modes produce zero local field power.")
    # Normalize by the ensemble mean local field power for a unit-area PSD.
    normalized_PSD = mean_PSD / mean_power
    normalized_PSD_std = std_PSD / mean_power
    frequency_offset_Hz = np.fft.fftshift(np.fft.fftfreq(num_samples, 1 / rate_Hz))

    fig = plt.figure(figsize=(6.0, 4.0), dpi=150)
    gs = gridspec.GridSpec(nrows=1, ncols=1)
    ax00 = fig.add_subplot(gs[0, 0])
    ax00.plot(frequency_offset_Hz * 1e3, normalized_PSD / 1e3, color="tab:blue", label="Mean")
    ax00.fill_between(
        frequency_offset_Hz * 1e3, (normalized_PSD - normalized_PSD_std) / 1e3,
        (normalized_PSD + normalized_PSD_std) / 1e3, color="tab:blue", alpha=0.2,
        label="Mean ± standard deviation",
    )
    ax00.set_xlabel(r"Frequency offset $\nu-\nu_a$ (mHz)")
    ax00.set_ylabel(r"Normalized mean PSD (mHz$^{-1}$)")
    ax00.set_xlim(offsets_Hz.min() * 1e3 - 2, offsets_Hz.max() * 1e3 + 2)
    ax00.set_ylim(bottom=0)
    ax00.set_title(
        f"{station.name} at {start.utc.isot} UTC\n"
        + rf"$\nu_a={nu_a.to_value(unit.MHz):.6f}$ MHz, "
        + f"{num_realizations} realizations, {duration_s / 3600:g} hour"
    )
    ax00.grid()
    ax00.legend()
    plt.tight_layout()
    output_dir = Path(__file__).parent / "outputs"
    output_dir.mkdir(exist_ok=True)
    duration_label = f"{args.duration_hours:g}h"
    fig.savefig(output_dir / f"mc_axion_field_PSD_{duration_label}.png", dpi=150)
    with (output_dir / f"mc_axion_field_PSD_{duration_label}.pkl").open("wb") as file:
        pickle.dump(
            {"frequency_offset_Hz": frequency_offset_Hz, "mean_PSD": mean_PSD,
             "std_PSD": std_PSD, "normalized_PSD_per_Hz": normalized_PSD,
             "normalized_PSD_std_per_Hz": normalized_PSD_std, "mean_power": mean_power,
             "mode_amplitude_unit": "earthRad**(-3/2)", "modes": modes,
             "mode_offsets_Hz": offsets_Hz, "state_masses_M_earth": state_masses,
             "station": station.name, "start_time": start, "nu_a": nu_a,
             "duration_s": duration_s, "rate_Hz": rate_Hz,
             "station_update_s": station_update_s, "num_realizations": num_realizations,
             "phase_seed": phase_seed, "grid_points": grid_points, "grid_extent": grid_extent},
            file, protocol=pickle.HIGHEST_PROTOCOL,
        )
    print(f"Frequency resolution = {1 / duration_s * 1e3:.6g} mHz")
    print(f"Integrated normalized PSD = {normalized_PSD.sum() * rate_Hz / num_samples:.8f}")
    print(f"Saved results to {output_dir}")
    plt.show()
