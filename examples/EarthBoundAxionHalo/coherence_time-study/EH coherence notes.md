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

## 2026-12-10

### Key findings

The simulated local axion-field spectrum depends on the assumed eigenstate
populations and random phases. A five-hour record resolves more structure than
a one-hour record, while the finite frequency resolution still blends several
states. For equal 2p substate populations and no Lorentz boost, the
phase-ensemble RMS Rabi components agree between Mainz and Baltimore, although
one coherent phase realization can differ between locations. The state-mass
distribution and a quantitative coherence-time definition remain open.

### Work and discussion

- **Eigenstates and Rabi frequencies.** The presented single-state estimates
  used $g_{aNN}=10^{-9}\,\mathrm{GeV}^{-1}$ and the maximum halo mass for
  each state separately. The [eigenstate table](eigenstates.md) records the
  corresponding frequency offsets, masses, and approximate transverse RMS
  Rabi frequencies. A state's spatial gradient at Earth's surface also affects
  its Rabi frequency.
- **Finite-time field spectra.** The illustrative mixture assigned each of
  the 11 states its listed single-state maximum mass and divided that mass
  equally among its $m$ substates. The local scalar-field PSD was averaged
  over 1,000 random-phase realizations. The
  [one-hour spectrum](outputs/mc_axion_field_PSD_1h.png) has a bin spacing of
  0.278 mHz and a broad, poorly resolved feature. The
  [five-hour spectrum](outputs/mc_axion_field_PSD_5h.png) has a spacing of
  0.0556 mHz and shows more structure. Lines connecting discrete Fourier bins
  should not be read as a resolved continuous lineshape. The bands show the
  standard deviation of individual PSDs across phase realizations.
- **Interpretation of the spectra.** The idealized bound-state model has
  discrete eigenfrequencies. Finite observation time and station motion
  affect the measured spectrum. The plots concern the scalar axion field,
  while a spin measurement responds to its gradient and the sample response.
  The meeting discussed an Earth-bound coherence time of order one hour as a
  working estimate, with its definition and distribution dependence to be
  checked.
- **Station comparison.** Equal populations in the three 2p $m$ substates
  do not eliminate interference in a single coherent random-phase
  realization, so its gradients can differ at Mainz and Baltimore. With the
  Lorentz boost disabled, averaging squared Rabi amplitudes over random phases
  gives matching RMS components in the
  [station comparison](outputs/mc_2p_RMS_Mainz_Baltimore.pdf). The meeting
  left the time dependence of the realization-to-realization spread as an
  open question. A boost can introduce additional location dependence.
- **Signal analysis.** The discussion noted that an individual one-hour
  spectrum may differ substantially from the ensemble mean because of mode
  interference. The group discussed using an average as a benchmark, looking
  at strong frequency bins, and investigating filters for multiple possible
  lineshapes. A mismatched filter may reduce sensitivity or enhance a noise
  feature; the performance and statistical treatment of any filter remain to
  be evaluated.
- **Mass-distribution assumptions.** The mixture combining all single-state
  maxima was an illustrative choice. The meeting identified that it needs a
  combined mass-constraint check. Alternatives discussed included equal mass
  per state and a benchmark based on captured dark matter in the theory
  discussion. Vivian suggested that the Earth's long relaxation time could
  leave several levels occupied; this is a physical assumption to examine
  when choosing benchmark distributions.

Meeting source: [2026-12-10 transcript](outputs/20261210-meeting_transcript.txt).
