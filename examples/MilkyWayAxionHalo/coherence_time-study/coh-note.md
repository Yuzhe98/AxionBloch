
## 2025-12-22

### test 0.01 ppm homogeneity

I have found that, for T2star << tau_a, the signal strictly follows

$s(t) = (1 - e^{-t/T_2^*}) \gamma B T_2^*$. 

When $T_2^*\gg\tau_a$, the final signal amplitude $\approx \gamma B (T_2^*\tau_a)^{1/2}$. And we also found that the signal grows up with $\sim (t\tau_a)^{1/2}$ at first. So we can use

$s(t) = \left(1 - \exp{\left(\dfrac{-t}{\frac{1}{2}T_2^*}\right)}\right)^{1/2} \gamma B (T_2^*\tau_a)^{1/2}$

to describe the signal. 

Beside, for the sack of simplicity in numerical calculations, we can use this formula to approximate the signal under any circumstances

$s(t) = \left(1 - \exp{\left(\dfrac{-t}{x T_2^*}\right)}\right)^{x} \gamma B T_2^* \left(\dfrac{\tau_a}{\tau_a + T_2^*}\right)^{1/2}\,.$

Here $x$ is a fitting parameter; 
when $T_2^*\ll\tau_a$, $x=1$; 
when $T_2^*\gg\tau_a$, $x=1/2$.
But how is tau_a defined?

(notes from 2026-12-11:

$M_{xy}^{\mathrm{rms}}(t) / M_0 = (1 - e^{-t/T_2^*}) \gamma B T_2^*$

$M_{xy}^{\mathrm{rms}}(t) / M_0 =\left(1 - \exp{\left(\dfrac{-t}{\frac{1}{2}T_2^*}\right)}\right)^{1/2} \gamma B (T_2^*\tau_a)^{1/2}$

)

## 2026-12-10

We know roughly what the coherence time is, but we do not know how to define it. There are several ways to define it, like using quality factor and linewidth, and we need to stick to one good definition. This definition should not deviate from the basic idea of coherence time and existing literature. Moreover, this definition should yield a explicit formula for the coherence time, which can be used in the calculation of the signal. Hopefully, this definition would not result in a very complicated formula for the calculations. 

According to one of the old notes, the coherence time is defined as

tau_a = 1 / (pi * FWHM_a * nu_a)\,,

where FWHM_a is the full width at half maximum of the axion signal (in units of one), and nu_a is the axion frequency (in units of hertz). This definition is consistent with the basic idea of coherence time and existing literature. However, I am not sure if the FWHM_a is the best choice for the linewidth. Simulations are needed to verify this definition. 


### Key findings

The Milky Way signal provides a comparison for the Earth-bound coherence
study. In the example at 200 MHz, the simulated perpendicular-gradient
lineshape gives a linewidth-based coherence-time estimate of about 1.23 ms.
An hour-long measurement therefore spans many such intervals, whereas the
Earth-bound case discussed at the meeting may have much slower mode beating.

### Work and discussion

- At Mainz on 2027-12-14 at 00:00 UTC, with the zenith projection axis, the
  calculated perpendicular-gradient FWHM is 259.328 Hz, or approximately
  1.297 ppm at a 200 MHz Compton frequency. Applying the definition above,
  $\tau_a=1/(\pi\,\mathrm{FWHM}_{\mathrm{Hz}})$, gives 1.227 ms. The
  [one-coherence-time](outputs/methanol_200MHz_first_1_tau.png) and
  [five-coherence-time](outputs/methanol_200MHz_first_5_tau.png) plots show
  the mean and standard deviation of the simulated induced transverse
  magnetization over 1,000 realizations.
- The example uses thermally polarized proton methanol, 10 ppm field
  inhomogeneity, and a linearized Bloch response. The linewidth-derived
  $\tau_a$ is the convention being investigated; the calculation does not
  by itself establish equivalence with a correlation-based coherence time.
- In the meeting, the MW case was discussed as a measurement spanning many
  coherence intervals, for which averaging can characterize the field.
  The participants contrasted this with a one-hour Earth-bound measurement
  whose signal may vary with the particular phase configuration. The
  Earth-bound hour-scale coherence time was a working estimate.

Meeting source: [2026-12-10 transcript](../../EarthBoundAxionHalo/coherence_time-study/outputs/20261210-meeting_transcript.txt).



