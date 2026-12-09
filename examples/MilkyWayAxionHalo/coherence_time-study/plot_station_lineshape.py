"""Plot the perpendicular-gradient MW axion lineshape and its half-maximum width."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
from astropy import units as u
from astropy.time import Time
from astropy.utils import iers

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from axionbloch.MilkyWayAxionHalo import MilkyWayAxionHalo
from axionbloch.Station import Mainz

# Choose a station preset, observation time, and axion Compton frequency.
station = Mainz
observation = Time("2027-12-14T00:00:00", scale="utc")
nu_a = 1 * u.MHz
axis = "zenith"

if __name__ == "__main__":
    halo = MilkyWayAxionHalo(nu_a=nu_a)
    fig, ax = plt.subplots(layout="constrained")
    # Allow approximate Earth orientation for dates beyond the bundled IERS table.
    with iers.conf.set_temp("auto_download", False), iers.conf.set_temp("auto_max_age", None):
        result = halo.findLineshape(station, observation, case="grad_perp", projection_axis=axis)

    # findLineshape includes the interpolated crossings from measureLineshapeFWHM.
    lower = result["lower_half_max_frequency"]
    upper = result["upper_half_max_frequency"]
    half_max = result["half_max"].to_value(1 / u.Hz)
    width_hz = result["FWHM_freq"].to_value(u.Hz)
    offsets = (u.Quantity([lower, upper]) - nu_a).to_value(u.Hz)

    offset_hz = (result["frequencies"] - nu_a).to_value(u.Hz)
    ax.plot(offset_hz, result["lineshape"].to_value(1 / u.Hz), label="Perpendicular gradient")
    ax.plot(offsets, [half_max, half_max], "o--", label=f"FWHM = {width_hz:.6f} Hz")
    print(f"Half-maximum points (offset in Hz, lineshape in 1/Hz): "
          f"({offsets[0]:.6f}, {half_max:.6f}) and ({offsets[1]:.6f}, {half_max:.6f})")
    print(f"FWHM = {width_hz:.6f} Hz")

    ax.set(
        title=f"{station.name} at {observation.utc.isot} UTC\n"
              f"Compton frequency {nu_a}, projection axis {axis}",
        xlabel=r"Frequency offset $\nu-\nu_a$ (Hz)",
        ylabel=r"Normalized lineshape $\lambda(\nu)$ (Hz$^{-1}$)",
        xlim=(0, None), ylim=(0, None),
    )
    ax.legend()
    output = Path(__file__).parent / "outputs" / (
        f"{station.name}_{observation.utc.strftime('%Y%m%dT%H%M%SZ')}_{axis}_grad_perp_lineshape.png"
    )
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=180)
    print(f"Saved {output}")
    plt.show()
