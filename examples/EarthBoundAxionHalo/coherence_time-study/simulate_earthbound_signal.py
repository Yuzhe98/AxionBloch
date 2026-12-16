"""Simulate proton magnetization driven by a configurable Earth-bound halo."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

from astropy import units as unit
from astropy.time import Time
from astropy.utils import iers

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from axionbloch.Apparatus import Magnet
from axionbloch.constants import gamma_p, mu_p
from axionbloch.dependency import PI, ppm
from axionbloch.EarthBoundAxionHalo import EarthBoundAxionHalo
from axionbloch.Sample import Sample
from axionbloch.SimuTools import MagField, Simulations

from axionbloch.Station import Mainz

# Masses are total masses per nl state. Fractions split them among m modes.
state_masses = {"2p": 3.1e-4 * unit.M_earth}
m_populations = {"2p": {-1: 1 / 3, 0: 1 / 3, 1: 1 / 3}}
phase_mode = "random"  # random, zero, or custom
phases = {}  # For custom: {("2p", -1): phase_in_radians, ...}
numFields = 100
rand_seed = 10
nu_a = 1.348585 * unit.MHz
g_aNN = 1e-9 / unit.GeV
start_time = Time(datetime(2022, 12, 14, 13, 1, tzinfo=timezone(timedelta(hours=1))))
rate = 5000 * unit.Hz
duration = 0.2 * unit.s

if __name__ == "__main__":
    halo = EarthBoundAxionHalo(nu_a=nu_a, N=2**12, extent=128 * unit.R_earth, g_aNN=g_aNN)
    orbital_labels = {label: l for l, label in enumerate(halo.orbitalLabels)}
    angular_momenta = sorted({orbital_labels[name[-1]] for name in state_masses})
    max_n_r = max(int(name[:-1]) - orbital_labels[name[-1]] for name in state_masses)
    halo.solve_TISE_3D(l_vals=angular_momenta, max_n_r=max_n_r)
    sample = Sample(
        name="H-1 methanol", gamma=gamma_p, mu=mu_p, temp=300 * unit.K,
        massDensity=0.792 * unit.g / unit.cm**3, molarMass=32.04 * unit.g / unit.mol,
        numOfSpinsPerMolecule=4 * unit.one, vol=1 * unit.cm**3,
        T1=5 * unit.s, T2=1 * unit.s,
    )
    magnet = Magnet(B0=nu_a / (sample.gamma / (2 * PI)), FWHM=10 * ppm)
    params = {
        "key_info": {"nu_a": nu_a}, "axion": halo, "sample": sample,
        "magnet": magnet, "excField": MagField(), "B_a_rms": None,
        "model_options": {
            "station": Mainz, "start_time": start_time,
            "state_masses": state_masses, "m_populations": m_populations,
            "phase_mode": phase_mode, "phases": phases,
            "include_lorentz_boost": False,
            "gradient_update_interval": None,
        },
        "numFields": numFields, "rand_seed": rand_seed,
        "init_M": None, "init_M_theta": 0 * unit.rad, "init_M_phi": 0 * unit.rad,
        "rate": rate, "duration": duration,
    }
    simulations = Simulations(name="Earth-bound axion signal", all_params=[params])
    with iers.conf.set_temp("auto_download", False):
        simulations.run(verbose=True)
    output_dir = Path(__file__).parent / "outputs"
    simulations.saveToPkl(dir=str(output_dir), verbose=True)
