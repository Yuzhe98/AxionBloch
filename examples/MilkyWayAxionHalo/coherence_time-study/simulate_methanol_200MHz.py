"""Generate independent axion drives and transverse proton magnetization traces.

Run directly with Python. Each row of the output arrays is one realization.
"""

from pathlib import Path
import sys
import pickle

import numpy as np
from astropy import units as unit
from astropy.time import Time
from astropy.utils import iers

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from axionbloch.Apparatus import Magnet
from axionbloch.constants import gamma_p, mu_p
from axionbloch.dependency import ppm
from axionbloch.MilkyWayAxionHalo import MilkyWayAxionHalo
from axionbloch.Sample import Sample
from axionbloch.SimuTools import MagField, Simulation
from axionbloch.Station import Mainz

# Experiment settings. Tune the proton resonance and rotating frame to nu_a.
station = Mainz
observation = Time("2027-12-14T00:00:00", scale="utc")
axis = "zenith"
nu_a = 200 * unit.MHz
inhomogeneity = 10 * ppm
coupling = 1e-9 / unit.GeV
num_runs = 1000
seed = 10
rate_hz = 20_000
duration_s = 0.1

if __name__ == "__main__":
    # Methanol parameters from the cluster example, with thermal polarization.
    sample = Sample(
        name="H-1 methanol", gamma=gamma_p, mu=mu_p, temp=300 * unit.K,
        massDensity=0.792 * unit.g / unit.cm**3, molarMass=32.04 * unit.g / unit.mol,
        numOfSpinsPerMolecule=4 * unit.one, vol=1 * unit.cm**3, T1=5 * unit.s, T2=1 * unit.s,
    )
    gamma = gamma_p.to_value(unit.rad / unit.s / unit.T)
    magnet = Magnet(B0=2 * np.pi * nu_a.to_value(unit.Hz) / gamma * unit.T, FWHM=inhomogeneity)
    M0 = sample.getM0eqb(magnet.B0).to_value(unit.A / unit.m)
    sample_width_hz = (nu_a * magnet.FWHM).to_value(unit.Hz)
    decay_rate = 1 / sample.T2.to_value(unit.s) + np.pi * sample_width_hz

    # Evaluate the perpendicular-gradient spectrum for the fixed station and time.
    halo = MilkyWayAxionHalo(nu_a=nu_a, g_aNN=coupling)
    with iers.conf.set_temp("auto_download", False), iers.conf.set_temp("auto_max_age", None):
        line = halo.findLineshape(station, observation, case="grad_perp", projection_axis=axis)
    B_rms = (halo.getRabiFreq(case="grad_perp") / sample.gamma).to_value(unit.T)
    n = round(rate_hz * duration_s)
    time_s = np.arange(n) / rate_hz
    offset_hz = np.fft.fftfreq(n, d=1 / rate_hz)
    df = rate_hz / n
    psd = np.interp(
        offset_hz, (line["frequencies"] - nu_a).to_value(unit.Hz),
        line["lineshape"].to_value(1 / unit.Hz), left=0, right=0,
    )
    bin_power = psd * df
    if not np.isclose(bin_power.sum(), 1, atol=0.01):
        raise ValueError("Frequency grid misses axion power. Check the duration and sample rate.")
    bin_power /= bin_power.sum()

    # Linearized Bloch equation for Mx+iMy with Mz fixed at its thermal value.
    # A continuous Lorentzian spread adds pi*FWHM to the transverse decay rate.
    response = 1j * gamma * M0 / (decay_rate + 2j * np.pi * offset_hz)
    transient = np.exp(-decay_rate * time_s)
    drive = np.empty((num_runs, n), dtype=np.complex128)
    signal = np.empty_like(drive)
    for run, child_seed in enumerate(np.random.SeedSequence(seed).spawn(num_runs)):
        rng = np.random.default_rng(child_seed)
        gaussian = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)
        spectrum = n * B_rms * np.sqrt(bin_power) * gaussian
        drive[run] = np.fft.ifft(spectrum)
        steady = np.fft.ifft(response * spectrum)
        signal[run] = steady - steady[0] * transient  # Mxy(0) = 0

    # displayTrjries expects the same normalized ensemble summaries produced by
    # Simulation.keepMeanStd. Mz stays at equilibrium in this linearized model.
    excField = MagField()
    excField.B_vec_mean = np.column_stack(
        (drive.real.mean(axis=0), drive.imag.mean(axis=0), np.zeros(n))
    ) * unit.T
    excField.B_vec_std = np.column_stack(
        (drive.real.std(axis=0), drive.imag.std(axis=0), np.zeros(n))
    ) * unit.T
    simu = Simulation(
        axion=halo, sample=sample, magnet=magnet, excField=excField,
        RCF_freq=nu_a, rate=rate_hz * unit.Hz, duration=duration_s * unit.s,
    )
    normalized_signal = signal / M0
    simu.M_mean = np.column_stack(
        (normalized_signal.real.mean(axis=0), normalized_signal.imag.mean(axis=0), np.ones(n))
    )
    simu.M_std = np.column_stack(
        (normalized_signal.real.std(axis=0), normalized_signal.imag.std(axis=0), np.zeros(n))
    )
    simu.Mxy_mrs = np.abs(normalized_signal).mean(axis=0)
    simu.Mxy_srs = np.abs(normalized_signal).std(axis=0)

    # Store ensemble summaries and the measured linewidth for later plotting.
    output = Path(__file__).parent / "outputs" / "methanol_200MHz_grad_perp.pkl"
    output.parent.mkdir(exist_ok=True)
    data = {
        "simulation": simu,
        "time_s": time_s,
        "tau_a_s": line["tau_a"].to_value(unit.s),
        "axion_FWHM_Hz": line["FWHM_freq"].to_value(unit.Hz),
        "num_runs": num_runs,
        "master_seed": seed,
        "station": station.name,
        "utc": observation.isot,
        "axis": axis,
        "coupling_per_GeV": coupling.to_value(1 / unit.GeV),
        "B_rms_T": B_rms,
    }
    with output.open("wb") as file:
        pickle.dump(data, file, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved summaries of {num_runs} realizations to {output}")
    print(f"Axion FWHM = {data['axion_FWHM_Hz']:.6g} Hz, tau_a = {data['tau_a_s']:.6g} s")
