# Earth-bound axion halo scenarios for Monte Carlo Rabi frequencies

## Running the Monte Carlo study

Use [simulate_Rabi.py](simulate_Rabi.py) for the full study or any selection of case dictionaries. Each simulation invocation creates a timestamped folder under `scenarios/outputs/`. Start with `summary.md` for the one-hour results. Each cell gives the mean and standard deviation of the transverse time RMS in mHz across independent phase realizations.

### Which cases will run?

| Population family | Variants | Count |
|---|---|---:|
| Ground state | All mass in $1s$ | 1 |
| Pure $2p$ | Equal $m$ fractions, each of $m=-1,0,+1$ alone, and the example split 67/22/11% in that order | 5 |
| Lowest PREM levels | 7, 10, 21, or 40 levels, each with equal mass per mode and equal mass per level | 8 |
| Existing example mixture | Eleven levels through $5f$, preserving the relative masses in the distributions example | 1 |

Cross all 15 populations with the three mass choices below, laboratory boost on/off, and Mainz/Baltimore. That gives **180 cases** at one frequency and coupling. Keep all results even if only a subset appears in the paper. The scope is discrete bound modes with fixed occupations and random phases. The smooth virialized comparison would require a separate velocity model.

For $L$ levels let $d_i=2\ell_i+1$ and $K=\sum_i d_i$. Equal per mode gives level $i$ a fraction $d_i/K$. Equal per level gives it $1/L$. Divide each level equally among its magnetic substates unless a dictionary overrides that split. Select the lowest distinct bound levels by computed energy, including complete multiplets. Save their names, energies, fractions and quantization axis. Verify that increasing the solver range leaves the selected levels unchanged.

### How to choose or add cases

Edit SETTINGS for shared defaults or add a dictionary after CUSTOM. The following example uses the imports and CASES list already defined in the script.

~~~python
CASES.append({
    "name": "my_2p_split",
    "population": {
        "state_populations": {"2p": 1.0},
        "m_populations": {"2p": {-1: 0.6, 0: 0.3, 1: 0.1}},
    },
    "mass": 3.1e-4 * unit.M_earth,
    "include_lorentz_boost": True,
    "station": "Mainz",
    "settings": {"rate": 0.1 * unit.Hz, "duration": 1 * unit.hour},
})
~~~

For a mixture, use a population such as `{"lowest_levels": 10, "equal_per": "mode"}` or change "mode" to "level". Run these commands from the scenarios folder.

| Command | Action |
|---|---|
| `python simulate_Rabi.py --list` | Print case names and settings without running simulations |
| `python simulate_Rabi.py --case 2p_equal_reference_Mainz_boost1` | Run one named case. Repeat the flag to select more. |
| `python simulate_Rabi.py --all` | Run the complete configured list |

### What the statistics mean

Use the transverse component norm defined below. For realization $j$, let $f_j(t)=\Omega_{\perp,j}(t)/(2\pi)$ in mHz. Save results for each one-hour window and for the complete set of windows.

1. For each window, compute one amplitude per realization, $x_j=\sqrt{\langle f_j(t)^2\rangle_t}$, using trapezoidal time averaging. For the full run, average the window powers with equal weights before taking the square root. At a single time use $x_j=f_j(t)$.
2. Across $N$ realizations report $\mathrm{RMS}=\sqrt{\sum_j x_j^2/N}$, the mean $\bar x$, and **SD** $=\sqrt{\sum_j(x_j-\bar x)^2/(N-1)}$. SD describes the physical spread of amplitudes across random phases. Report it separately from the numerical uncertainty in the RMS estimate.
3. Estimate the Monte Carlo standard error of the ensemble RMS by first-order propagation, $s_{x^2}/(2\,\mathrm{RMS}\sqrt N)$, with zero for constant signals. Preserve each draw's phases across windows.
4. Save the exact median, 5th and 95th percentiles and a 100-bin histogram. A constant signal has one count bin with identical edges. Only one scalar per window per draw is retained temporarily for statistics.

### Calculation and checks

- Solve each distinct PREM setup once. Cache the complex mode gradients for each station, time and boost setting. Sum the weighted complex modes in batches. Reuse phase draws across comparable cases and scale frequencies by $|g_{ap}|\sqrt M$ when only mass or coupling changes.
- Compute the upper mass bound from the **mixture** shell fraction, the sum of each level's shell fraction times its population weight. Apply the manuscript cap once to the mixture. Record the shell radii, shell fraction, radius convention and limiting constraint. The adopted convention is $R_*=R_{90}$. The existing per-state mass limits cannot be added to obtain a mixture limit.
- Sample each one-hour envelope at 0.1 Hz (361 points including endpoints). Compare direct integration and quadratic forms on the same 256 phase draws across all windows. Compare 0.05 and 0.1 Hz against 1 Hz for the first 32 draws in the first window. Choose the faster projected method for production. A single mode has constant amplitude across phase draws.
- Check ensemble power against the analytic prediction and check histogram totals. The eight example windows use 100,000 draws, seed 10, and batches of 1,000.

### Files in each UTC run folder

| File | Contents |
|---|---|
| summary.md | Settings, validation, one-hour mean ± SD, and combined statistics |
| cases.json | Resolved dictionaries, mode weights, offsets, masses and seeds |
| summary.csv | Combined windows, one row per case |
| windows.csv | One row per case and window with UTC start |
| histograms.npz | Compressed bin edges in mHz and counts for each window and combined result |
| validation.csv | Method timings, rate discrepancies, and power checks. Rows with the same shared_run reuse the same computations. |

An INCOMPLETE marker remains if execution stops early. No raw fields or phase draws are written.

## Manuscript and parameter notes

[cases.txt](cases.txt) reproduces the three discrete benchmarks in [main.tex](main.tex) near an axion Compton frequency of **1.35 MHz** in a spherical, static PREM potential. Each case distributes the chosen halo mass $M$ among its occupied modes. Compare them at the same mass first to isolate the effect of the population.

## Benchmark populations

| Case | Occupied levels | Mass per magnetic mode | Intrinsic spectrum | Reported $R_{90}$ |
|---|---|---|---|---|
| A · Ground state | $1s$, $m=0$ | $M$ | One frequency | 4,560 km ($0.716 R_\oplus$) |
| B · Equal $2p$ substates | $2p$, $m=-1,0,+1$ | $M/3$ | One frequency shared by all three modes | 5,900 km ($0.926 R_\oplus$) |
| C · Ten lowest levels | 38 modes listed below | $M/38$ | Ten discrete frequencies | About 11,200 km (numerically checked below) |

$R_{90}$ encloses 90% of the ensemble-averaged mass. The draft says **seven** levels at line 635, but its quoted 11,200 km agrees with **ten**. Using AxionBloch at 1.35 MHz, integrating $\sum_{n\ell}(2\ell+1)|u_{n\ell}(r)|^2$ and interpolating the 90% point gives 4,561 km for A, 5,897 km for B, 8,777 km for the first seven levels (21 modes), and 11,166 km for C. The radial grid extended to $128R_\oplus$. Doubling the grid from 8,192 to 16,384 points changed each radius by less than 2 km. The computed ten-level frequency span was 0.843 mHz.

The introduction also mentions a rotating $2p,m=+1$ variant. Give that mode all the mass and specify the quantization axis if testing it separately. The truncated virialized distribution is a phenomenological comparison only. The draft favors discrete modes at this frequency.

## Mass and coupling choices

| Purpose | Normalization in main.tex |
|---|---|
| Reproduce the Results reference (line 1040) | Total $M=4\times10^{-9}M_\oplus$, proton coupling $\lvert g_{ap}\rvert=10^{-9}$ GeV$^{-1}$. The quoted typical $\Omega_a/(2\pi)\simeq0.1$ mHz is conditional on a low-lying population whose precise weights are unspecified. |
| Geometric capture estimate (line 366) | $M_{\rm sweep}\sim10^{-10}M_\oplus$, assuming complete capture and retention. |
| Optimistic population-specific bound (lines 360–364) | $M_*=\min[M_{*,\rm max},0.01M_\oplus(R_*/R_\oplus)^3]$. Confirm the definition of $R_*$ before substituting a radius. |

The observational limit of $4\times10^{-9}M_\oplus$ applies to the **shell between LAGEOS and the Moon**. Divide it by the population's mass fraction in that shell to obtain $M_{*,\rm max}$. The identical number used for the **total** reference mass is a separate choice. For fixed occupation fractions and geometry, the Rabi amplitude scales as $\lvert g_{ap}\rvert\sqrt M$.

With a radial bias field, the transverse directions are $\theta$ and $\varphi$.

- **A** represents complete relaxation into the ground state. Its intrinsic gradient is radial. With the laboratory motion term disabled, the transverse Rabi frequency should vanish. Enable the term for the full laboratory signal.
- **B** isolates the lowest level with orbital angular momentum. Its angular gradient can drive transverse precession even without laboratory motion. Independent phases give different realizations despite the common mode frequency.
- **C** allows interference between levels. At 1.35 MHz the source gives $E_{5g}-E_{1s}\simeq 3.48\times10^{-18}$ eV, a span of 0.84 mHz. The inverse span is about 1,190 s (19.8 min). This is a beat timescale, not a decay time. Each mode remains monochromatic in the ideal potential.

## Case C mass allocation

Equal occupation applies to individual $(n,\ell,m)$ modes. A level contains $2\ell+1$ modes, so its share of $M$ increases with $\ell$. The rows follow the energy order in the source.

| Level | $\ell$ | Allowed $m$ | Modes | Level mass fraction |
|---|---:|---|---:|---:|
| 1s | 0 | 0 | 1 | 1/38 |
| 2p | 1 | −1 to +1 | 3 | 3/38 |
| 2s | 0 | 0 | 1 | 1/38 |
| 3d | 2 | −2 to +2 | 5 | 5/38 |
| 3p | 1 | −1 to +1 | 3 | 3/38 |
| 4f | 3 | −3 to +3 | 7 | 7/38 |
| 3s | 0 | 0 | 1 | 1/38 |
| 4d | 2 | −2 to +2 | 5 | 5/38 |
| 4p | 1 | −1 to +1 | 3 | 3/38 |
| 5g | 4 | −4 to +4 | 9 | 9/38 |
| **Total** | | | **38** | **38/38** |

For AxionBloch, supply `total_mass` and `state_populations` using the fractions above, or supply `state_masses` using each fraction times $M$. For A or B the sole level has fraction 1. Within each level, leave `m_populations` at its equal-share default. For example, each of the nine $5g$ modes receives $(9/38)(1/9)=1/38$.

## Monte Carlo prescription

Use the **fixed occupations and random phases** of the main-text benchmark equations for A–C.

1. Draw one independent phase $\vartheta_j$ uniformly on $[0,2\pi)$ per occupied mode per realization. Keep it fixed throughout the time series. For A, a global phase changes the carrier phase but leaves the Rabi amplitude unchanged.
2. Weight each complex mode gradient by $\sqrt{M_j/M}\exp(i\vartheta_j-2\pi i E_j t/h)$ after removing the common Compton carrier. Here $M_j$ is the mode mass and $E_j$ is its bound-state energy. Sum complex contributions before taking magnitudes.
3. Following [the Rabi example](../coherence_time-study/rabi_distributions.py), report the transverse frequency in Hz or mHz as $f_\perp=\sqrt{|\Omega_\theta|^2+|\Omega_\varphi|^2}/(2\pi)$. At each time, compute the phase-ensemble RMS as $\sqrt{\langle f_\perp^2\rangle_\vartheta}$. Label any additional time-window average separately.

For a numerical check at fixed time, independent phases cancel cross terms in the ensemble mean power. Compare the simulated mean square with the sum of individual mode powers weighted by $M_j/M$, evaluating each single mode at the same total mass $M$.

## Sensitivity to the number of levels

The source gives approximate ratios of surface RMS transverse laboratory gradients relative to case C. The two rows use different mass assumptions.

| Mass normalization | 10 levels | 21 levels | 40 levels |
|---|---:|---:|---:|
| Same total mass $M_{\rm sweep}$ | 1 | 0.8 | 0.6 |
| Each population at its own upper bound $M_*$ | 1 | 0.3 | 0.2 |

The source does not list the additional levels or numerical mass bounds. These ratios are reference values for a future comparison.

The component norm above follows the example script. The draft does not establish that it equals the co-rotating drive for every complex polarization.

## Measurement and example inputs

The measurement section (lines 917–935) gives **1.348575 MHz ± 24 Hz** on 14 December 2022, eight one-hour acquisitions spaced about 6 Hz apart, and a radial bias near 32 mT. The example frequency below is 10 Hz above the scan center. The ten-level span covers about three one-hour Fourier bin widths (0.278 mHz each), so check the distribution of power before assuming a single bin. The exact acquisition start times are unspecified in the active text.

The following values come from [the Rabi distributions example](../coherence_time-study/rabi_distributions.py) and [the two-station Monte Carlo example](../coherence_time-study/mc_2p_RMS_stations.py). They are possible starting points, separate from the benchmark definitions.

| Input | Existing example setting |
|---|---|
| Compton frequency and coupling | 1.348585 MHz and $g_{aNN}=10^{-9}\,\mathrm{GeV}^{-1}$ |
| Halo mass | $3.1\times10^{-4} M_\oplus$ for equal $2p$ in the example. Choose a mass normalization for comparisons across A–C. |
| Station and start | Mainz or Baltimore, 2022-12-14 12:01 UTC |
| Sampling | Eight one-hour windows starting evenly from 0 to 8 hours, 12 samples per window including endpoints |
| Radial grid | 4,096 points out to $128R_\oplus$ |
| Phase ensemble | Seed 10, 100,000 realizations in the two-station example |
| Laboratory motion | Enabled in the distributions example, disabled in the two-station check |

The distributions example includes an unequal $2p$ split and an eleven-level mixture through $5f$. Neither matches case C. Use the ten rows above for that benchmark.
