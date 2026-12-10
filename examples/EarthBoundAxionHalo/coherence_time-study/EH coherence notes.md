# Earth-bound axion coherence study

## Study questions

1. How do the Rabi frequencies vary with the distribution of axion mass over eigenstates?
2. What linewidths do the induced signals have for those distributions?

## Configuration

Specify the mass in each occupied eigenstate and its distribution among magnetic
substates. The total halo mass is the sum of the configured state masses.
These inputs are used directly without applying a maximum dark-matter mass
constraint. The masses in [eigenstates.md](eigenstates.md) record the supplied
single-state limits and are separate from the simulation inputs.

Use reproducible random initial phases by default, with settings to select
zero or explicitly supplied phases. State populations give coefficient
magnitudes proportional to the square root of the corresponding mode mass.

## Measurement period

The initial reference period follows `DM20221214-Omega_a.py` at Mainz,
starting 2022-12-14 13:01 Europe/Berlin, with eight one-hour measurement
windows and 12 samples per window.
