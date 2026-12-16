"""Plot mean and standard deviation of a saved Earth-bound signal simulation."""

import argparse
from pathlib import Path
import sys

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from astropy import units as unit

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from axionbloch.SimuTools import Simulations

output_dir = Path(__file__).parent / "outputs"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, help="Simulation pickle file")
    args = parser.parse_args()
    if args.input is None:
        candidates = list(output_dir.glob("Earth-bound axion signal_*.pkl"))
        if not candidates:
            parser.error("No saved simulation found; provide a pickle path.")
        input_path = max(candidates, key=lambda path: path.stat().st_mtime)
    else:
        input_path = args.input

    simulations = Simulations.loadFromPkl(str(input_path))
    entry = simulations.pool[0]
    simu = entry.simu
    params = entry.params
    model_options = {**params, **params.get("model_options", {})}
    timeStamp = np.arange(len(simu.Mxy_mrs)) * simu.timeStep.to_value(unit.s)
    mean = np.asarray(simu.Mxy_mrs)
    std = np.asarray(simu.Mxy_srs)

    fig = plt.figure(figsize=(6.0, 4.0), dpi=150)
    gs = gridspec.GridSpec(nrows=1, ncols=1)
    ax00 = fig.add_subplot(gs[0, 0])
    ax00.plot(timeStamp, mean, color="tab:blue", label="Mean")
    ax00.fill_between(timeStamp, mean - std, mean + std, color="tab:blue",
                      alpha=0.2, label="Mean ± standard deviation")
    ax00.set_xlabel("Time (s)")
    ax00.set_ylabel(r"$|M_{xy}| / M_{\mathrm{eqb}}$")
    ax00.set_title(
        f"{model_options['station'].name} at {model_options['start_time'].utc.isot} UTC\n"
        + rf"$\nu_a={params['axion'].nu_a.to_value(unit.MHz):g}$ MHz"
        + f", {params['numFields']} realizations"
    )
    ax00.set_xlim(left=0)
    ax00.grid()
    ax00.legend()
    plt.tight_layout()
    output = input_path.with_name(input_path.stem + "_mean_std.png")
    fig.savefig(output, dpi=150)
    print(f"Loaded {input_path}")
    print(f"Saved {output}")
    plt.show()
