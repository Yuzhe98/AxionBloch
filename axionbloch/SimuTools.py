"""NMR / Bloch-equation simulation tools.

Core classes
------------
MagField
    Build time-domain magnetic-field arrays (excitation pulses, CPMG sequences,
    axion pseudo-magnetic fields) ready to pass to the C++ Bloch solver.

Simulation
    Wrapper around the compiled ``blochsimulation`` extension that runs the
    Bloch equations and stores the resulting magnetization trajectory.

Module-level constants
----------------------
RECORD_RUNTIME : bool
    When ``True``, elapsed wall-clock times are printed after long operations.
T_SETFIELD_S, T_SIMUSTEP_S : float
    Per-step runtime estimates (seconds) used to project total run time.
"""

import os

# for saving data
import pickle
import time
import warnings

import h5py
from matplotlib.ticker import ScalarFormatter
from mpl_toolkits.mplot3d import Axes3D  # for type hinting
from scipy.fft import ifft as sp_ifft

import axionbloch.blochsimulation as bs
from axionbloch.Apparatus import Magnet
from axionbloch.dependency import *
from axionbloch.FineGrainedAxionStream import FineGrainedAxionStream
from axionbloch.MilkyWayAxionHalo import MilkyWayAxionHalo
from axionbloch.Sample import Sample
from axionbloch.SimuTypes import AxionSimulationModel, SimuEntry, SimuParams
from axionbloch.Station import Station
from axionbloch.utils import PhysicalObject, check, getDateAndTime, save_phys_quantity, _getLocationPrefix

RECORD_RUNTIME = True

# estimated run time for a single step in setField
T_SETFIELD_S = 1.2e-7
# estimated run time for a single simulation step
T_SIMUSTEP_S = 1.2e-09


def gate(x: float | np.ndarray, start: float, stop: float) -> np.ndarray:
    """
    Returns 1 if start <= x <= stop, else returns 0.

    Parameters:
    x : float or array-like
        The input value(s) where the function is evaluated.

    Returns:
    float or array-like
        1 if start <= x <= stop, else 0.
    """
    return np.where((start <= x) & (x < stop), 1.0, 0.0)


class MagField(PhysicalObject):
    """Time-domain (pseudo)magnetic field builder for Bloch-equation simulations.

    Constructs the effective magnetic-field array that is passed to the C++
    RK4 solver.  Supported field types include:

    - Continuous XY excitation pulses (CW NMR)
    - Calibrated 90° and 180° hard pulses (pulsed NMR)
    - CPMG refocusing pulse trains (spin-echo sequences)
    - Stochastic axion pseudomagnetic fields (Milky Way SHM or fine-grained streams)

    After calling one of the ``set*`` methods the field is stored in
    :attr:`B_vec`, a NumPy array of shape ``(timeLen-1, 3)`` with units of T.
    """

    def __init__(
        self,
        name="B field",
    ):
        msgPrefix = f"[{self.__class__.__name__}.{self.__init__.__name__}]"
        super().__init__()
        self.name = name

    def setXYPulse(
        self,
        timeStep: Quantity,
        timeLen: int,
        B1: Quantity,
        nu_rot: Quantity,
        init_phase: Quantity = 0.0 * unit.rad,
        verbose: bool = False,
    ):
        """Generate XY excitation pulse in the rotating frame.

        Fills the entire time window with a constant-envelope circularly-
        polarised pulse at frequency ``nu_rot`` and amplitude ``B1``.

        Parameters
        ----------
        timeStep : Quantity
            Simulation time step (e.g. ``1 * unit.ms``).
        timeLen : int
            Total number of time steps (including the final boundary point).
        B1 : Quantity
            Peak field amplitude (e.g. ``1e-11 * unit.T``).
        nu_rot : Quantity
            Carrier frequency in the rotating frame (e.g. ``2 * unit.Hz``).
        init_phase : Quantity
            Initial phase offset (e.g. ``0 * unit.rad``).
        verbose : bool
            Unused; reserved for future diagnostic output.
        """
        msgPrefix = f"[{self.__class__.__name__}.{self.setXYPulse.__name__}]"
        timeStamp = timeStep * np.arange(timeLen - 1)
        envelope = np.zeros(timeStamp.shape) * unit.T
        envelope[:] = 0.5 * B1

        Bx_envelope = envelope * np.cos(2 * PI * nu_rot * timeStamp + init_phase)
        Bx = np.outer(Bx_envelope, np.array([1, 0, 0]))

        By_envelope = envelope * np.sin(2 * PI * nu_rot * timeStamp + init_phase)
        By = np.outer(By_envelope, np.array([0, 1, 0]))

        self.B_vec = Bx + By

    def set90DegPulse(
        self,
        timeStep: Quantity,
        timeLen: int,
        gamma: Quantity,
        t90: Quantity,
        nu_rot: Quantity,
        init_phase: Quantity = 0.0 * unit.rad,
        verbose: bool = False,
    ):
        """Generate a 90° hard pulse at the beginning of the simulation.

        ``t90`` is rounded to the nearest simulation step. The amplitude is
        calibrated for that integer step count using the RK4 rotation angle,
        so the amplitude and pulse duration use the same discrete grid. This
        method is a convenience wrapper around :meth:`setXYPulse_new`.

        The calibration assumes an on-resonance spin with negligible
        relaxation. A sample with detuning, inhomogeneity, or appreciable
        relaxation during the pulse can have a different ensemble-averaged
        flip angle or magnetization magnitude.

        Parameters
        ----------
        timeStep : Quantity
            Simulation time step, such as ``1 * unit.ms``.
        timeLen : int
            Number of simulation boundary points; the field contains
            ``timeLen - 1`` steps.
        gamma : Quantity
            Gyromagnetic ratio in ``rad Hz / T``.
        t90 : Quantity
            Requested 90° pulse duration. It is snapped to an integer number
            of time steps before amplitude calibration.
        nu_rot : Quantity
            Carrier frequency used to rotate the XY field components.
        init_phase : Quantity
            Initial phase, which sets the pulse rotation axis.
        verbose : bool
            Print the snapped pulse duration and calibrated field amplitude.
        """
        pulse_steps = int(np.round(t90 / timeStep))
        self.setXYPulse_new(
            timeStep=timeStep,
            timeLen=timeLen,
            gamma=gamma,
            pulseSteps=pulse_steps,
            nu_rot=nu_rot,
            tip_angle=90 * unit.deg,
            init_phase=init_phase,
            verbose=verbose,
        )

    @staticmethod
    def _calibratedHardPulseAmplitude(
        timeStep: Quantity,
        gamma: Quantity,
        pulseSteps: int,
        tip_angle: Quantity,
    ):
        """Return the magnetic field amplitude ``B1`` that gives a target RK4 flip angle.

        This helper contains the amplitude calibration only. Pulse builders
        can reuse the returned field value while independently choosing pulse
        timing, carrier phase, or sequence structure.

        The Bloch equation for a constant transverse field has rotation
        eigenvalues ``±i*gamma*B_eff``. RK4 approximates one step with
        ``R(z)=1+z+z²/2+z³/6+z⁴/24``. For ``z=i*x``, ``angle(R(i*x))`` is
        the numerical rotation per step. This method solves for ``x`` such
        that the accumulated phase over ``pulseSteps`` equals ``tip_angle``.

        The solver's circular-XY convention uses Cartesian component
        magnitudes of ``B1/2``, so the returned value is twice the effective
        field used in the RK4 equation. The result calibrates rotation angle,
        not RK4's small magnetization norm drift. It assumes a constant
        on-resonance field direction and negligible relaxation.

        Parameters
        ----------
        timeStep : Quantity
            Simulation time step. The simulation rate is its reciprocal.
        gamma : Quantity
            Gyromagnetic ratio in ``rad Hz / T``.
        pulseSteps : int
            Number of equal-duration field updates in the pulse.
        tip_angle : Quantity
            Desired signed flip angle, such as ``90 * unit.deg``.

        Returns
        -------
        Quantity
            Calibrated peak XY field amplitude ``B1`` in tesla.

        Raises
        ------
        ValueError
            If an input is invalid or RK4 cannot produce the requested angle
            in the specified number of steps.
        """
        n = int(pulseSteps)
        if n < 1:
            raise ValueError("pulseSteps must be at least 1")
        dt = timeStep.to_value(unit.s)
        g = gamma.to_value(unit.rad * unit.Hz / unit.T)
        theta = tip_angle.to_value(unit.rad)
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("timeStep must be a finite positive duration")
        if not np.isfinite(g) or g == 0:
            raise ValueError("gamma must be finite and nonzero")
        if not np.isfinite(theta):
            raise ValueError("tip_angle must be finite")
        # A zero-angle request is a valid no-op pulse (useful when generating
        # a Rabi sweep beginning at 0 degrees).
        if theta == 0:
            return 0.0 * unit.T

        # x = gamma * (B1/2) * dt. For one RK4 step, the polynomial's phase
        # is the numerical rotation. Repeating the same step n times adds
        # those phases, even though RK4 also causes a small norm change.
        def accumulated_angle(x):
            z = 1 + 1j * x - x**2 / 2 - 1j * x**3 / 6 + x**4 / 24
            return n * np.angle(z)

        target = abs(theta)
        # Find the first crossing so the result uses the lowest-amplitude
        # branch of the RK4 phase curve, before its phase begins to wrap.
        x_grid = np.linspace(0.0, 10.0, 10001)
        phase_grid = np.array([accumulated_angle(x) for x in x_grid])
        crossings = np.flatnonzero(phase_grid >= target)
        if len(crossings) == 0:
            raise ValueError(
                f"RK4 cannot represent a {np.degrees(target):.6g} degree rotation "
                f"in {n} step(s); increase pulseSteps"
            )

        # Refine the first crossing with bisection. This solves for x rather
        # than applying the continuous-time gamma*B*t approximation.
        hi_index = crossings[0]
        lo, hi = x_grid[hi_index - 1], x_grid[hi_index]
        for _ in range(64):
            mid = (lo + hi) / 2
            if accumulated_angle(mid) < target:
                lo = mid
            else:
                hi = mid

        # Convert the effective field back to the peak B1 under the existing
        # convention that each XY Cartesian component carries half the peak.
        return 2 * hi * np.sign(theta) / (g * dt) * unit.T

    @classmethod
    def _makeCalibratedXYHardPulse(
        cls,
        timeStep: Quantity,
        gamma: Quantity,
        pulseSteps: int,
        tip_angle: Quantity,
        nu_rot: Quantity,
        init_phase: Quantity = 0.0 * unit.rad,
    ):
        """Build the sampled rectangular XY waveform for one calibrated pulse.

        The amplitude comes from :meth:`_calibratedHardPulseAmplitude`; this
        method adds the local carrier phase and assembles the x/y/z components.
        The carrier phase starts at zero time for each pulse, so ``init_phase``
        sets the rotation axis at that pulse's start.

        Returns an array with shape ``(pulseSteps, 3)`` in tesla.
        """
        n = int(pulseSteps)
        B1 = cls._calibratedHardPulseAmplitude(timeStep, gamma, n, tip_angle)
        local_time = timeStep * np.arange(n)
        phase = 2 * PI * nu_rot * local_time + init_phase
        envelope = 0.5 * B1
        return np.column_stack(
            (
                envelope * np.cos(phase),
                envelope * np.sin(phase),
                np.zeros(n) * unit.T,
            )
        )

    def setXYPulse_new(
        self,
        timeStep: Quantity,
        timeLen: int,
        gamma: Quantity,
        pulseSteps: int,
        nu_rot: Quantity,
        tip_angle: Quantity = 90 * unit.deg,
        init_phase: Quantity = 0.0 * unit.rad,
        verbose: bool = False,
    ):
        """Set one RK4-calibrated rectangular XY pulse at simulation start.

        The pulse has constant amplitude for exactly ``pulseSteps`` samples
        and is zero afterward. Its peak amplitude is solved from the RK4
        discrete rotation, rather than estimated from the continuous-time
        ``gamma * B * duration`` area. This accounts for the actual number of
        field samples and the RK4 phase error for a constant, on-resonance
        transverse field.

        The amplitude is recalculated from the requested angle, time step,
        gyromagnetic ratio, and pulse step count on every call. Do not obtain
        another angle by scaling a calibrated 90-degree amplitude: the RK4
        phase correction depends on the requested per-step rotation.

        This method builds a single pulse at the start of the field array.
        The reusable amplitude calculation is
        :meth:`_calibratedHardPulseAmplitude`; sequence methods call that
        helper while placing pulses at their own sample indices and phases.

        Calibration scope: one on-resonance spin, negligible relaxation, and
        a fixed field direction during each RK4 step. RK4 can still change
        magnetization magnitude slightly; detuning, inhomogeneity, relaxation,
        and carrier rotation within a step can also move a real simulated
        result away from the requested angle.

        Parameters
        ----------
        timeStep : Quantity
            Positive simulation time step.
        timeLen : int
            Number of simulation boundary points. The output field has
            ``timeLen - 1`` samples.
        gamma : Quantity
            Nonzero gyromagnetic ratio in ``rad Hz / T``.
        pulseSteps : int
            Number of consecutive field samples in the pulse. Must be between
            one and ``timeLen - 1``.
        nu_rot : Quantity
            Frequency used for the XY carrier phase in hertz.
        tip_angle : Quantity
            Desired signed rotation angle, for example ``90 * unit.deg`` or
            ``PI / 2``.
        init_phase : Quantity
            Initial carrier phase; zero rotates about the x axis.
        verbose : bool
            Print the snapped pulse duration and calibrated peak field.

        Raises
        ------
        ValueError
            If the duration, gyromagnetic ratio, angle, or step count is
            invalid, or if RK4 cannot represent the requested rotation in the
            requested number of steps.
        """
        n = int(pulseSteps)
        if n < 1 or n > timeLen - 1:
            raise ValueError("pulseSteps must be between 1 and timeLen - 1")
        pulse = self._makeCalibratedXYHardPulse(
            timeStep, gamma, n, tip_angle, nu_rot, init_phase
        )
        self.B_vec = np.zeros((timeLen - 1, 3)) * unit.T
        self.B_vec[:n] = pulse
        if verbose:
            peak_field = np.linalg.norm(pulse[0, :2]).to_value(unit.T) * 2
            print(
                f"pulseSteps={n}, duration={n*timeStep.to_value(unit.s):.6g} s, "
                f"B1={peak_field:.6g} T"
            )

    def setCPMGPulseTrain(
        self,
        timeStep: Quantity,
        timeLen: int,
        gamma: Quantity,
        t90: Quantity,
        tau: Quantity,
        numEcho: int,
        nu_rot: Quantity,
        init_phase: Quantity = 0.0 * unit.rad,
        verbose: bool = False,
    ):
        """Generate a CPMG (Carr-Purcell-Meiboom-Gill) pulse train in the rotating frame.

        Produces a calibrated π/2 pulse followed by ``numEcho`` calibrated
        refocusing π pulses separated by free-precession intervals of length
        ``tau``. Both pulse amplitudes use
        :meth:`_calibratedHardPulseAmplitude`, after snapping their common
        duration to an integer number of samples. Calibration assumes an
        on-resonance spin with negligible relaxation; detuning and ensemble
        effects can change the observed result. The envelope schematic uses the pulse-timing
        notation from the original CPMG paper:
          90deg pulse       180deg pulse                     180deg pulse
                             ┌───────┐                       ┌───────┐
            ┌───┐            |       |                       |       |
            ┘   └────────────┘       └───────────────────────┘       └──────
            ↑   ↑            ↑       ↑                       ↑       ↑
            0  t90          tau   tau+t180                  3tau   3tau+t180

        Parameters
        ----------
        timeStep : Quantity
            Simulation time step (e.g. ``1 * unit.ms``).
        timeLen : int
            Total number of time steps.
        gamma : Quantity
            Gyromagnetic ratio (e.g. ``gamma_p`` in ``unit.rad * unit.Hz / unit.T``).
        t90 : Quantity
            Requested 90° pulse duration; 180° pulses use the same snapped
            duration, with separate amplitude calibrations for 90° and 180°.
        tau : Quantity
            Half-echo spacing: free precession time between π/2 and first π pulse.
        numEcho : int
            Number of spin echoes (= number of π pulses).
        nu_rot : Quantity
            Carrier frequency offset in the rotating frame (e.g. ``2 * unit.Hz``).
        init_phase : Quantity
            Initial phase offset for all pulses (e.g. ``0 * unit.rad``).
        verbose : bool
            Print diagnostic information (e.g. ``t90Len``).
        """
        msgPrefix = f"[{self.__class__.__name__}.{self.setCPMGPulseTrain.__name__}]"
        timeStamp = timeStep * np.arange(timeLen - 1)
        t90Len = int(np.round(t90 / timeStep))
        if verbose:
            print(f"t90Len = {t90Len} time steps")
        if t90Len < 2:
            warnings.warn(f"t90Len = {t90Len} < 3.", UserWarning, stacklevel=2)
        t180Len = t90Len

        tauLen = int(np.round(tau / timeStep))
        if tauLen < 10 * t180Len:
            warnings.warn(
                msgPrefix
                + f" tauLen = {tauLen} < 10 * t180Len = {10 * t180Len}. Too short!",
                UserWarning,
                stacklevel=2,
            )
        numSteps = len(timeStamp)
        B_vec = np.zeros((1, numSteps, 3)) * unit.T
        pulse90 = self._makeCalibratedXYHardPulse(
            timeStep, gamma, t90Len, 90 * unit.deg, nu_rot, init_phase
        )
        pulse180 = self._makeCalibratedXYHardPulse(
            timeStep, gamma, t180Len, 180 * unit.deg, nu_rot, init_phase
        )
        B_vec[0, :t90Len] = pulse90

        for i in range(numEcho):
            if (1 + i * 2) * tauLen + t180Len >= len(timeStamp):
                break
            start = (1 + i * 2) * tauLen
            B_vec[0, start : start + t180Len] = pulse180

        self.B_vec = B_vec

    def setNPulsesArbDelay(
        self,
        timeStep: Quantity,
        timeLen: int,
        gamma: Quantity[unit.rad * unit.Hz / unit.T],
        pulseDur: Quantity,
        tip_angles: list[Quantity[unit.rad]],
        delays: list[Quantity[unit.s]],
        nu_rot: Quantity[unit.Hz],
        phases: list[Quantity] | None = None,
        verbose: bool = False,
    ):
        """Generate N hard pulses at arbitrary times in the rotating frame.

        All pulses share the same duration (snapped to an integer number of
        samples), but each has an independently chosen flip angle and phase.
        Each waveform uses :meth:`_calibratedHardPulseAmplitude`, rather than
        a continuous-time area estimate.
        Calibration assumes an on-resonance spin with negligible relaxation.

        In the current placement convention pulse 0 starts at sample zero;
        after each pulse the corresponding delay is added before the next
        pulse. Thus ``delays[i]`` is the free-precession interval following
        pulse *i* (and the final entry is a trailing interval).

        Parameters
        ----------
        timeStep : Quantity
            Simulation time step (s).
        timeLen : int
            Total number of time steps (including the final boundary point).
        gamma : Quantity[unit.rad * unit.Hz / unit.T]
            Gyromagnetic ratio in rad·Hz/T (sign is used to set pulse sense).
        pulseDur : Quantity
            Requested common pulse duration, rounded to the nearest step.
        tip_angles : list of Quantity
            Signed flip angle of each pulse (e.g. ``[90, 180, 180] * unit.deg``).
        delays : list of Quantity
            Free-precession intervals following each pulse (s). Must satisfy
            ``len(delays) == len(tip_angles)``.
        nu_rot : Quantity
            Carrier frequency in the rotating frame (Hz).
        phases : list of Quantity or None
            Phase offset of each pulse (rad), setting the rotation axis.
            ``None`` defaults to all-zero phases (all pulses along x).
        verbose : bool
            Print per-pulse diagnostics.
        """
        msgPrefix = f"[{self.__class__.__name__}.{self.setNPulsesArbDelay.__name__}]"

        N = len(tip_angles)
        if len(delays) != N:
            raise ValueError(
                f"{_getLocationPrefix()} {msgPrefix} delay and tip_angles must have the same length"
            )
        if phases is None:
            phases = [0.0 * unit.rad] * N
        if len(phases) != N:
            raise ValueError(
                f"{_getLocationPrefix()} {msgPrefix} phases and tip_angles must have the same length"
            )

        pulseLen = int(np.round(pulseDur / timeStep))
        if pulseLen < 2:
            print(f"{_getLocationPrefix()} {msgPrefix} WARNING: pulseLen = {pulseLen} < 2")
        pulseDur = pulseLen * timeStep  # snap to grid
        if verbose:
            print(f"{_getLocationPrefix()} {msgPrefix} pulseLen = {pulseLen}, pulseDur = {pulseDur:.4e} s")

        numSteps = timeLen - 1
        B_vec = np.zeros((1, numSteps, 3)) * unit.T

        # Each generated pulse uses a local time origin, so the carrier phase
        # resets at its start and its axis is set by phases[i].
        current_idx = 0
        for i in range(N):
            phase_i = phases[i]
            pulse = self._makeCalibratedXYHardPulse(
                timeStep,
                gamma,
                pulseLen,
                tip_angles[i],
                nu_rot,
                phase_i,
            )

            end_idx = min(current_idx + pulseLen, numSteps)
            actual_len = end_idx - current_idx
            if actual_len <= 0:
                if verbose:
                    print(
                        f"{_getLocationPrefix()} {msgPrefix} Pulse {i}: starts beyond simulation end, skipping"
                    )
                break

            B_vec[0, current_idx:end_idx] += pulse[:actual_len]

            if verbose:
                t_start = current_idx * timeStep
                print(
                    msgPrefix,
                    f"Pulse {i}: {tip_angles[i]:.1f}° at t={t_start:.4f} s, "
                    f"phase={np.degrees(phase_i):.1f}°, "
                    f"B_i={2*np.linalg.norm(pulse[0, :2]).to_value(unit.T):.4e} T",
                )

            current_idx += int(np.round(delays[i] / timeStep))
            current_idx += pulseLen

        self.B_vec = B_vec

    def setAxionFields(
        self,
        # method: str,  # 'inverse-FFT'
        axion: MilkyWayAxionHalo | FineGrainedAxionStream,
        timeStep_s: float,  # TODO use Quantity here
        timeLen: int,
        simuRate: Quantity,
        duration: Quantity,
        use_stoch: bool,
        RCF_freq: Quantity[unit.Hz],
        numFields: int,
        B_a_rms: Quantity[unit.T],
        rand_seed: int = None,
        makePlot: bool = False,
        verbose: bool = False,
    ):
        """
        generate a pseudo-magnetic field (ALP field gradient)
        """
        msgPrefix = f"[{self.__class__.__name__}.{self.setAxionFields.__name__}]"
        self.numFields = numFields
        numSteps = timeLen - 1

        # set axion fields by time interference
        def setByTimeIntf():
            pass  # to be completed

        # set axion fields by inverse fourier transform
        def setByInvFFT():
            """
            generate Bx, By, dBxdt, dBydt
            """
            frequencies = np.linspace(
                -0.5 / timeStep_s, 0.5 / timeStep_s, num=numSteps, endpoint=True
            )

            ampSpectra = axion.getAmpSpectra(
                frequencies=frequencies + RCF_freq,
                case="grad_perp",
                numSpectra=numFields,
                use_stoch=use_stoch,
                rand_seed=rand_seed,
                verbose=verbose,
            )
            # amplitue spectra of axion fieds
            ax_AS: np.ndarray = B_a_rms * simuRate * np.sqrt(duration) * ampSpectra

            freq = np.fft.fftfreq(numSteps, timeStep_s)  # shape = (numSteps)

            if makePlot:
                fig = plt.figure(figsize=(6.0, 4.0), dpi=150)  # initialize a figure
                gs = gridspec.GridSpec(nrows=1, ncols=1)
                axPSD = fig.add_subplot(gs[0, 0])

                axPSD.scatter(
                    frequencies,
                    np.abs(ampSpectra) ** 2,
                    # label="Average ALP-field gradient PSD",
                    # linestyle="--",zorder=3,
                )
                if use_stoch:
                    rand_lineshapes = np.abs(ampSpectra) ** 2
                    axPSD.errorbar(
                        x=frequencies,
                        y=rand_lineshapes.mean(axis=0),
                        yerr=rand_lineshapes.std(axis=0),
                        label="Stochastic ALP-field gradient PSD",
                        linestyle="-",
                    )
                else:
                    axPSD.plot(
                        frequencies,
                        np.abs(ampSpectra) ** 2,
                        label="Average ALP-field gradient PSD",
                        color="tab:orange",
                        linestyle="--",
                        zorder=3,
                    )
                axPSD.set_xlabel(f"Frequency - {RCF_freq.to_value(unit.Hz):g} (Hz)")
                axPSD.set_ylabel("")
                axPSD.legend()
                plt.tight_layout()
                plt.show()

            # ifft_runtimes = []
            if verbose:
                tic = time.perf_counter()

            ax_AS_pos_neg: np.ndarray = np.fft.fftshift(ax_AS, axes=1)

            B_t = (
                np.asarray(sp_ifft(ax_AS_pos_neg.value, axis=1)) * ax_AS_pos_neg.unit
            )  # batch IFFT along time axis

            dBdt_FD: np.ndarray = 1j * 2 * np.pi * freq * ax_AS_pos_neg

            dBdt: np.ndarray = np.asarray(sp_ifft(dBdt_FD.value, axis=1)) * dBdt_FD.unit
            # check(ax_AS_pos_neg.unit)
            # check(B_t.unit)
            # check(dBdt.unit)
            if verbose:
                toc = time.perf_counter()
                timeConsumption = toc - tic
                print(
                    f"{_getLocationPrefix()} {msgPrefix} ifft total time consumption = {timeConsumption:.3e} s"
                )

            if verbose:
                tic = time.perf_counter()

            self.B_vec = np.zeros((numFields, numSteps, 3)) * B_t.unit

            self.B_vec[:, :, 0] = B_t.real
            self.B_vec[:, :, 1] = B_t.imag

            if verbose:
                toc = time.perf_counter()
                timeConsumption = toc - tic
                print(
                    msgPrefix,
                    f"array-asignment time consumption = {timeConsumption:.3e} s",
                )

        setByInvFFT()

    def setEarthBoundAxionFields(
        self, axion, sample, station, start_time, state_masses, m_populations,
        timeStep, timeLen, RCF_freq, numFields, rand_seed=None,
        phase_mode="random", phases=None, include_lorentz_boost=True,
        gradient_update_interval=None, sample_axes=None,
    ):
        """Generate rotating-frame fields for a mixture of bound eigenstates.

        Masses are Quantities keyed by state label. Each m population mapping
        gives fractions summing to one; omitted states have equal m fractions.
        Sample axes are right-handed Cartesian unit vectors in the local
        (radial, theta, phi) basis, ordered x, y, z. The default has z radial.
        Gradient phasors are frozen at start_time unless a positive update
        interval is supplied, in which case they are linearly interpolated.
        """
        if not isinstance(numFields, (int, np.integer)) or numFields < 1:
            raise ValueError("numFields must be a positive integer")
        if phase_mode not in ("random", "zero", "custom"):
            raise ValueError("phase_mode must be random, zero, or custom")
        if not state_masses:
            raise ValueError("state_masses must contain occupied states")
        m_populations = {} if m_populations is None else m_populations
        if set(m_populations) - set(state_masses):
            raise ValueError("m_populations contains a state absent from state_masses")
        modes = []
        masses = []
        for name, mass in state_masses.items():
            if name not in axion.states:
                raise ValueError(f"State {name!r} is not solved")
            mass_value = mass.to_value(unit.kg)
            if not np.isscalar(mass_value) or not np.isfinite(mass_value) or mass_value < 0:
                raise ValueError("State masses must be finite nonnegative scalars")
            l = axion.states[name]["l"]
            allowed = list(range(-l, l + 1))
            fractions = m_populations.get(name, {m: 1 / len(allowed) for m in allowed})
            if set(fractions) - set(allowed):
                raise ValueError(f"Invalid magnetic quantum number for {name}")
            values = np.asarray(list(fractions.values()), dtype=float)
            if not np.all(np.isfinite(values)) or np.any(values < 0) or not np.isclose(values.sum(), 1):
                raise ValueError(f"Substate fractions for {name} must be nonnegative and sum to one")
            for m, fraction in fractions.items():
                if mass_value * fraction > 0:
                    modes.append((name, m))
                    masses.append(mass_value * fraction)
        total_mass = sum(masses)
        if total_mass <= 0:
            raise ValueError("Total state mass must be positive")

        if sample_axes is None:
            sample_axes = [[0, 1, 0], [0, 0, 1], [1, 0, 0]]
        sample_axes = np.asarray(sample_axes, dtype=float)
        if (sample_axes.shape != (3, 3) or
                not np.allclose(sample_axes @ sample_axes.T, np.eye(3)) or
                not np.isclose(np.linalg.det(sample_axes), 1)):
            raise ValueError("sample_axes must be a right-handed orthonormal 3 by 3 matrix")
        if not isinstance(start_time, Time) or not start_time.isscalar:
            raise ValueError("start_time must be a scalar astropy Time")
        dt = timeStep.to_value(unit.s)
        if not np.isfinite(dt) or dt <= 0 or timeLen < 2:
            raise ValueError("timeStep and timeLen must define a positive time grid")
        time_s = np.arange(timeLen - 1) * dt
        if gradient_update_interval is None:
            gradient_times_s = np.array([0.0])
        else:
            interval_s = gradient_update_interval.to_value(unit.s)
            if not np.isfinite(interval_s) or interval_s <= 0:
                raise ValueError("gradient_update_interval must be positive")
            gradient_times_s = np.arange(0, time_s[-1], interval_s)
            gradient_times_s = np.append(gradient_times_s, time_s[-1])

        rng = np.random.default_rng(rand_seed)
        if phase_mode == "random":
            initial_phases = rng.uniform(0, 2 * np.pi, (numFields, len(modes)))
        elif phase_mode == "zero":
            initial_phases = np.zeros((numFields, len(modes)))
        else:
            if phases is None or any(mode not in phases for mode in modes):
                raise ValueError("custom phases must provide every occupied (state, m) mode")
            initial_phases = np.broadcast_to(
                np.asarray([phases[mode] for mode in modes], dtype=float),
                (numFields, len(modes)),
            )
            if not np.isfinite(initial_phases).all():
                raise ValueError("custom phases must be finite")

        # A real laboratory field Re[g exp(-i omega t)] has the rotating
        # component (g_x + i g_y)/2 in the positive-gamma solver convention.
        factor = const.c * axion.g_aNN * np.sqrt(
            (total_mass * unit.kg / axion.m_a) * const.hbar**3 * const.c / (2 * axion.m_a)
        )
        gamma = sample.gamma.to_value(unit.rad * unit.Hz / unit.T)
        if gamma == 0:
            raise ValueError("sample gamma must be nonzero")
        if gamma < 0:
            raise ValueError("Earth-bound rotating-frame fields currently require positive gamma")
        self.numFields = numFields
        field = np.zeros((numFields, len(time_s)), dtype=complex)
        for index, (name, m) in enumerate(modes):
            samples = []
            for delay in gradient_times_s:
                _, _, radii, grad_r, grad_theta, grad_phi = axion.findGradientsAlongDirection(
                    stateCoefficients={(name, m): 1}, station=station,
                    meas_time=start_time + delay * unit.s, truncRadius=station.R,
                    include_lorentz_boost=include_lorentz_boost,
                )
                point = np.argmin(np.abs(radii - station.R))
                local = unit.Quantity([grad_r[point], grad_theta[point], grad_phi[point]])
                projected = sample_axes @ local
                samples.append((factor * (projected[0] + 1j * projected[1])).to_value(
                    unit.Hz, equivalencies=unit.dimensionless_angles()
                ) / (2 * gamma))
            samples = np.asarray(samples)
            if len(samples) == 1:
                phasor = np.full(len(time_s), samples[0], dtype=complex)
            else:
                phasor = np.interp(time_s, gradient_times_s, samples.real) + 1j * np.interp(
                    time_s, gradient_times_s, samples.imag
                )
            offset = ((axion.nu_a - RCF_freq) + axion.states[name]["eigenE"] / const.h).to_value(unit.Hz)
            if abs(offset) >= 0.5 / dt:
                raise ValueError(f"Mode {name} exceeds the rotating-frame Nyquist frequency")
            field += (np.sqrt(masses[index] / total_mass)
                      * np.exp(1j * initial_phases[:, index, None])
                      * phasor[None, :] * np.exp(-2j * np.pi * offset * time_s)[None, :])
        self.B_vec = np.zeros((numFields, len(time_s), 3)) * unit.T
        self.B_vec[:, :, 0] = field.real * unit.T
        self.B_vec[:, :, 1] = field.imag * unit.T

    def setAxionFieldByDiscreteFreqs(
        self,
        frequencies: np.ndarray | list,
        amplitudes: np.ndarray | list,
        timeStep_s: float,
        timeLen: int,
        phases: np.ndarray | list | None = None,
        verbose: bool = False,
    ):
        """Generate axion field by interference of discrete frequency components.

        Creates an axion pseudomagnetic field by coherent superposition of
        sinusoidal waves at specified discrete frequencies. Each frequency
        component can have independent amplitude and phase.

        Parameters
        ----------
        frequencies : np.ndarray or list
            Array of frequencies for each component (Hz). Shape: (numFreqs,)
        amplitudes : np.ndarray or list
            Amplitude for each frequency component (T). Shape: (numFreqs,)
        timeStep_s : float
            Simulation time step (s).
        timeLen : int
            Total number of time steps (including the final boundary point).
        phases : np.ndarray, list, or None
            Initial phase offset for each frequency component (rad).
            If None, defaults to zero phases. Shape: (numFreqs,)
        verbose : bool
            Print diagnostic information.
        """
        msgPrefix = (
            f"[{self.__class__.__name__}.{self.setAxionFieldByDiscreteFreqs.__name__}]"
        )

        frequencies = np.asarray(frequencies)
        amplitudes = np.asarray(amplitudes)

        if phases is None:
            phases = np.zeros(len(frequencies))
        else:
            phases = np.asarray(phases)

        assert len(frequencies) == len(amplitudes), (
            f"{_getLocationPrefix()} {msgPrefix} frequencies and amplitudes must have the same length"
        )
        assert len(frequencies) == len(phases), (
            f"{_getLocationPrefix()} {msgPrefix} frequencies and phases must have the same length"
        )

        numSteps = timeLen - 1
        timeStamp = timeStep_s * np.arange(numSteps)

        Bx = np.zeros(numSteps)
        By = np.zeros(numSteps)

        for freq, amp, phase in zip(frequencies, amplitudes, phases):
            phi_t = 2 * np.pi * freq * timeStamp + phase
            Bx += amp * np.cos(phi_t)
            By += amp * np.sin(phi_t)

        self.B_vec = np.zeros((1, numSteps, 3))
        self.B_vec[0, :, 0] = Bx
        self.B_vec[0, :, 1] = By
        self.B_vec[0, :, 2] = 0.0

        if verbose:
            print(
                msgPrefix,
                f"Generated field with {len(frequencies)} frequency components",
            )
            for i, (f, a, p) in enumerate(zip(frequencies, amplitudes, phases)):
                print(
                    msgPrefix,
                    f"  Component {i}: freq={f:.6g} Hz, amp={a:.6e} T, phase={p:.6g} rad",
                )

    # def plotField(self, demodfreq, samprate, showplt_opt):
    #     msgPrefix = f"[{self.__class__.__name__}.{self.plotField.__name__}]"
    #     specxaxis, spectrum, specxunit, specyunit = self.showTSandPSD(
    #         dataX=self.B_vec[:, 0],
    #         dataY=self.B_vec[:, 1],
    #         demodfreq=demodfreq,
    #         samprate=samprate,
    #         showplt_opt=showplt_opt,
    #     )
    #     return specxaxis, spectrum, specxunit, specyunit


class Simulations:
    """Collection manager for one or more Bloch-equation simulation runs.

    Accepts a list of :class:`~axionbloch.SimuTypes.SimuParams` dictionaries,
    instantiates a :class:`Simulation` for each, and executes them
    sequentially.  Results are stored in :attr:`pool` as a list of
    :class:`~axionbloch.SimuTypes.SimuEntry` objects.

    Attributes
    ----------
    pool : list of SimuEntry
        Completed simulation entries (populated after :meth:`run`).
    all_params : list of SimuParams
        Parameter dictionaries passed at construction.

    Examples
    --------
    >>> simulations = Simulations(all_params=[params])
    >>> simulations.run(verbose=True)
    >>> simulations.saveToPkl(dir="results/")
    """

    def __init__(
        self,
        name: str = "NMR simulationS",
        all_params: list = None,
        verbose=True,
    ):
        """ """
        msgPrefix = f"[{self.__class__.__name__}.{self.__init__.__name__}]"
        # TODO use inspect to include links to lines in log messages
        self.name = name
        self.pool: list[SimuEntry] = []
        self.all_params: list[SimuParams] = all_params

    def setup(self, verbose: bool = False):
        msgPrefix = f"[{self.__class__.__name__}.{self.setup.__name__}]"
        est_runtime = 0.0
        est_setFields_s = 0.0
        est_trjry_s = 0.0
        self.pool.clear()
        # initialization
        for params in self.all_params:
            #
            sample = params["sample"]  # set the sample
            axion = params["axion"]
            magnet = params["magnet"]
            excField = params["excField"]  # initailize excitation field
            numFields = params["numFields"]
            init_M = params["init_M"]
            init_M_theta = params["init_M_theta"]
            init_M_phi = params["init_M_phi"]
            rate = params["rate"]
            duration = params["duration"]

            RCF_freq = params.get("RCF_freq")

            # initialize simulation
            simu = Simulation(
                name="simulation",
                axion=axion,
                sample=sample,
                magnet=magnet,
                excField=excField,
                init_M=init_M,
                init_M_theta=init_M_theta,
                init_M_phi=init_M_phi,
                RCF_freq=RCF_freq,
                rate=rate,
                duration=duration,
                verbose=verbose,
            )
            self.pool.append(SimuEntry(simu=simu, params=params))

            if verbose:
                print("", flush=True)
                for key, pq in params["key_info"].items():
                    print(key, "=", pq, flush=True)
                print(
                    msgPrefix,
                    "simu.magnet.numPt =",
                    simu.magnet.numPt,
                    flush=True,
                )
                # print("simuRate =", simuRate, flush=True)
                print(f"Number of fields = {numFields}", flush=True)

            # estimate setting fields time
            t_setFields_s = T_SETFIELD_S * numFields * (simu.numSteps + 1)
            # estimate simulation time
            t_trjry_s = T_SIMUSTEP_S * simu.numSteps * simu.magnet.numPt * numFields
            est_setFields_s += t_setFields_s
            est_trjry_s += t_trjry_s
            est_runtime += t_setFields_s + t_trjry_s
            if verbose:
                print(
                    msgPrefix,
                    "Estimated step runtime = "
                    + f"{(t_setFields_s + t_trjry_s) / 60:.2g} min",
                    flush=True,
                )
        return est_runtime, est_setFields_s, est_trjry_s

    def run(self, autoStart: bool = True, verbose: bool = False):
        msgPrefix = f"[{self.__class__.__name__}.{self.run.__name__}]"

        actu_runtime = 0.0
        actu_setFields_s = 0.0
        actu_trjry_s = 0.0
        # initialization
        est_runtime, est_setFields_s, est_trjry_s = self.setup(verbose=verbose)

        if not autoStart:
            print(
                "# ---------------------------------------------------- #", flush=True
            )
            print(
                msgPrefix,
                f"Estimated setFields time = {est_setFields_s / 60.0:.3g} min",
                flush=True,
            )
            print(
                msgPrefix,
                f"Estimated trjry time = {est_trjry_s / 60.0:.3g} min",
                msgPrefix,
                f"Estimated trjry time = {est_trjry_s / 60.0:.3g} min",
                flush=True,
            )
            print(
                msgPrefix,
                f"Estimated total runtime = {est_runtime / 60.0:.3g} min",
                msgPrefix,
                f"Estimated total runtime = {est_runtime / 60.0:.3g} min",
                flush=True,
            )
            answer = input("Continue? (y/n): ").strip().lower()
            if answer == "y" or answer == "Y":
                print("Proceeding...", flush=True)
                print(
                    "# ---------------------------------------------------- #",
                    flush=True,
                )
            else:
                print("Stopped.", flush=True)
                print(
                    "# ---------------------------------------------------- #",
                    flush=True,
                )
                exit()

        # run simulations
        for entry in self.pool:
            simu = entry.simu
            params = entry.params
            # set fields
            tic = time.perf_counter()
            # Flat model-specific keys remain supported for existing callers.
            options = dict(params)
            options.update(params.get("model_options", {}))
            params["axion"].setAxionFields(
                field=simu.excField, simulation=simu, options=options,
                numFields=params["numFields"], rand_seed=params["rand_seed"],
                verbose=verbose,
            )
            toc = time.perf_counter()
            timeConsumption = toc - tic
            actu_setFields_s += timeConsumption
            if verbose:
                print("", flush=True)
                # for key, pq in params["key_info"].items():
                #     print(key, "=", pq, flush=True)
                print(
                    msgPrefix,
                    f"time consumption = {timeConsumption:.6f} s = {timeConsumption/60:.1g} min",
                    flush=True,
                )
                print(
                    msgPrefix,
                    f"individual step time consumption = {timeConsumption/(simu.numSteps+1)/simu.excField.numFields:.3e} s",
                    flush=True,
                )
                print(msgPrefix, "simu.numSteps =", simu.numSteps, flush=True)
                print(
                    msgPrefix,
                    "simu.excField.B_vec.shape =",
                    (simu.excField.B_vec.shape),
                    flush=True,
                )

            # ------------------------------------
            tic = time.perf_counter()
            simu.generateTrajectories(cleanup=False, verbose=verbose)
            toc = time.perf_counter()
            timeConsumption = toc - tic
            actu_trjry_s += timeConsumption
            if verbose:
                print(
                    msgPrefix,
                    f"{simu.__class__.__name__}.{simu.generateTrajectories.__name__} time consumption = {timeConsumption:.2g} s = {timeConsumption/60:.1g} min",
                    flush=True,
                )
                print(
                    msgPrefix,
                    f"{simu.__class__.__name__}.{simu.generateTrajectories.__name__} individual step time consumption = {timeConsumption/simu.numSteps/simu.magnet.numPt/simu.excField.numFields:.2e} s",
                    flush=True,
                )
            # ------------------------------------
            if verbose:
                print("", flush=True)
                print(
                    msgPrefix,
                    "simu.excField.B_vec.shape =",
                    (simu.excField.B_vec.shape),
                    flush=True,
                )
            simu.keepMeanStd()

        if verbose:
            actu_runtime = actu_setFields_s + actu_trjry_s
            print(
                "# ---------------------------------------------------- #", flush=True
            )
            print(f"Total runtime = {actu_runtime / 60.0:.3g} min", flush=True)
            print(
                "# ---------------------------------------------------- #", flush=True
            )

    def saveToH5(self, dir: str = None, verbose: bool = False):
        """Export each pool entry to an indexed HDF5 file in the given directory."""
        msgPrefix = f"[{self.__class__.__name__}.{self.saveToH5.__name__}]"

        if dir is None:
            raise ValueError("dir must not be None")
        os.makedirs(dir, exist_ok=True)
        ymd_hms = getDateAndTime()

        for index, entry in enumerate(self.pool):
            filename = f"{ymd_hms}-simulation-{index}"
            for key, value in (entry.params.get("key_info") or {}).items():
                label = f"{key}={value:g}".replace("/", "_").replace("\\", "_")
                filename += f"-{label}"
            entry.simu.saveToH5(path=os.path.join(dir, filename + ".h5"), verbose=verbose)

    def loadFromH5(self, paths: list[str] = None, verbose: bool = False):
        """
        In progress
        Docstring for loadFromH5

        :param self: Description
        :param paths: Description
        :type paths: list[str]
        :param verbose: Description
        :type verbose: bool
        """
        msgPrefix = f"[{self.__class__.__name__}.{self.loadFromH5.__name__}]"
        for i, path in enumerate(paths):
            newSimu = Simulation()
            newSimu.loadFromH5(path=path)
            # self.pool.append(newSimu)
            name = f"simu_{i:d}"
            self.pool[name] = newSimu

    def saveToPkl(
        self,
        dir: str,
        fname: str | None = None,
        overwrite: bool = False,
        verbose: bool = False,
    ):
        """
        Save this instance to a pickle file.
        """
        msgPrefix = f"[{self.__class__.__name__}.{self.saveToPkl.__name__}]"
        if dir is None:
            raise ValueError("dir must not be None")

        if fname is None:
            if self.name is not None:
                fname = self.name + "_" + getDateAndTime()
            else:
                fname = "simulations_" + getDateAndTime()

        os.makedirs(dir, exist_ok=True)
        path = os.path.join(dir, f"{fname}.pkl")

        while os.path.exists(path) and not overwrite:
            print(f"File already exists: {path}")
            new = input(
                "Enter a new filename (without .pkl) or press Enter to overwrite: "
            ).strip()
            if new == "":
                break
            fname = new
            path = os.path.join(dir, f"{fname}.pkl")

        with open(path, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

        if verbose:
            print(f"Saved object to {path}")

        # for time_str, pool_item in self.pool.items():
        #     data_file_name = dir + ymd_hms
        #     data_file_name += "-simulation"
        #     for key, pq in pool_item["params"]["key_info"].items():
        #         data_file_name += "-"
        #         data_file_name += key
        #         data_file_name += f"={pq.value:g}" + pq.unit
        #     pool_item.simu.saveToH5(path=data_file_name)

    @classmethod
    def loadFromPkl(cls, path: str, verbose: bool = False):
        """
        Load an instance of this class from a pickle file.
        """
        msgPrefix = f"[{cls.__name__}.{cls.loadFromPkl.__name__}]"
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Pickle file not found: {path}")

        with open(path, "rb") as f:
            obj = pickle.load(f)

        if not isinstance(obj, cls):
            raise TypeError(f"Pickle contains {type(obj)}, expected {cls}")

        if verbose:
            print(f"Loaded object from {path}")

        return obj

    def sortByAttrs(self, *attrs, reverse: bool = False, verbose=False):
        if not attrs:
            raise ValueError("At least one attribute must be specified")

        # check if attrs are valid
        for attr in attrs:
            for entry in self.pool:
                if not hasattr(entry.simu, attr):
                    raise AttributeError(f"Simulation has no attribute '{attr}'")
        self.pool.sort(
            key=lambda entry: tuple(getattr(entry.simu, attr) for attr in attrs),
            reverse=reverse,
        )

        if verbose:
            for entry in self.pool:
                print("")
                print(entry.simu.axion.nu_a)
                print(entry.simu.magnet.FWHM)


class Simulation(PhysicalObject):
    """Single Bloch-equation simulation run in the rotating coordinate frame (RCF).

    Wraps the C++ ``blochsimulation`` extension.  Generates stochastic axion
    pseudomagnetic fields via :meth:`~axionbloch.SimuTools.MagField.setAxionFields`,
    loops over ``numFields`` field realizations and ``Magnet.numPt`` spin
    packets, integrates the Bloch equations with RK4, and stores the
    resulting magnetization trajectories in :attr:`trjries`.

    Key attributes
    --------------
    rate : Quantity [Hz]
        Simulation (output) sampling rate.
    duration : Quantity [s]
        Total simulation duration.
    numSteps : int
        Number of RK4 integration steps (= rate × duration).
    trjries : ndarray, shape (numFields, numSteps, 3)
        Magnetisation trajectories for each field realization.
    """

    def __init__(
        self,
        name: str | None = "NMR simulation",
        axion: AxionSimulationModel | None = None,
        sample: Sample | None = None,
        magnet: Magnet | None = None,
        excField: MagField | None = None,
        station: Station | None = None,
        init_M: Quantity | None = None,  # initial magnetization vector amplitude
        init_M_theta: Quantity | None = 0 * unit.rad,
        init_M_phi: Quantity | None = 0 * unit.rad,
        RCF_freq: Quantity[unit.Hz] | None = None,
        rate: Quantity | None = None,  # simulation rate
        duration: Quantity | None = None,  # simulation duration
        verbose: bool = False,
    ):
        # TODO: separate init and setup
        """
        initialize NMR simulation
        The simulation uses rotating coordinate frame (RCF).

        # List of rates / frequencies in the simulation

        ## Fixed parameters
            1 / (T1, T2, T2star or Tdelta) : Relaxation rates
            1 / tau_a : decoherence rate
            nuL : Larmor frequency
            FWHM of Larmor frequencies

        ## Tunable parameters
            rate : simulation rate
            RCF_Freq : rotating frequency of RCF
            1 / duration : inverse of the simulation duration / resolution bandwidth (RBW)
            numPt in Magnet : the number of spin packets

        ## how to choose tunable parameter values
            1. use T1 >> duration, otherwise choose simu.rate >> 1 / T1
            1. simu.rate >> 1 / (T2, T2star, Tdelta or tau_a)
            1. simu.rate >> nuL * (1 +/- FWHM)
            1. simu.rate >> 1 / duration
            1. RBW <= 2 pi * Larmor frequency step


        """
        msgPrefix = f"[{self.__class__.__name__}.{self.__init__.__name__}]"
        super().__init__()
        self.quantities = {
            "RCF_freq": "Hz",
            "rate": "Hz",
            "duration": "s",
            "init_M": "",
            "init_M_theta": "rad",
            "init_M_phi": "rad",
        }

        self.name = name

        # Instances
        self.sample = sample
        self.magnet = magnet
        self.axion = axion
        self.station = station
        self.excField = excField

        # get the equilibrium magnetization M0
        self.M0eqb = self.sample.getM0eqb(B_pol=self.magnet.B0, verbose=verbose)
        if verbose:
            print(f"{_getLocationPrefix()} {msgPrefix} self.M0eqb = {self.M0eqb}")
        # normalize the magnetization by the equilibrium magnetization M0, so that init_M is dimensionless and represents the initial polarization

        if self.sample.pol is not None:
            if init_M is not None:
                print(
                    msgPrefix,
                    "WARNING: init_M is provided, but sample polarization is set. The provided init_M will be ignored and overwritten by the value determined from the sample polarization.",
                    flush=True,
                )
            # find the M0 by polarization
            # assert self.sample.pol is not None, "sample polarization is not set, cannot determine M0"
            M0_init = self.sample.getM0(verbose=verbose)
            init_M = M0_init / self.M0eqb
        elif init_M is None:
            init_M = (
                1.0 * unit.one
            )  # default to fully polarized if neither init_M nor sample polarization is provided

        self.init_M = init_M
        self.init_M_theta = init_M_theta
        self.init_M_phi = init_M_phi

        self.init_M_amp = init_M.to_value(unit.one)
        self.init_M_theta_rad = init_M_theta.to_value(unit.rad)
        self.init_M_phi_rad = init_M_phi.to_value(unit.rad)

        # TODO：be more smart in setting rate and duration
        # Each model supplies its own timing defaults and rotating frequency.
        FWHM_freq: Quantity[unit.Hz] = np.abs(
            self.magnet.FWHM_B0 * sample.gamma / (2 * PI)
        )
        self.Tdelta = 1 / (np.pi * FWHM_freq)
        self.T2star = (1.0 / (1.0 / self.Tdelta + 1 / self.sample.T2)).si
        if self.axion is None:
            default_RCF = self.sample.gamma / (2 * PI) * self.magnet.B0
            default_duration = 2e2 * self.T2star
            axion_decoherence_rate = 0 * unit.Hz
        else:
            default_RCF, default_duration, axion_decoherence_rate = (
                self.axion.simulationDefaults(self.T2star)
            )
        if RCF_freq is None:
            RCF_freq = default_RCF
        self.RCF_freq = RCF_freq.to(unit.MHz)
        if duration is None:
            if default_duration is None:
                raise ValueError("This axion model requires an explicit simulation duration")
            duration = default_duration
        self.duration = duration
        if rate is None and axion_decoherence_rate is None:
            raise ValueError("This axion model requires an explicit simulation rate")
        self.trjry = None

        # -----------------------------set magnet--------------------------------------- #
        # estimate the necessary data points for sampling the inhomogeneity
        numPt = abs(
            (self.duration * 2 * magnet.B0_nW * sample.gamma / (2 * PI)).to_value(
                unit.one
            )
        )
        if verbose:
            print(f"{_getLocationPrefix()} {msgPrefix} numPt = {numPt}")
        # numPt = 500
        # TODO choose better numPt for magnet
        if numPt <= 1:
            numPt = 1
        else:
            numPt += 11
        #
        # set the number of data points for the inhomogeneity (could be 1)
        magnet.setHomogeneity(
            numPt=numPt,
            verbose=verbose,
        )
        # ---------------------------------------------------------------------------- #

        # ---------------------------- simulation rate ----------------------------#
        T2star_relaxation_rate = 1 / self.T2star
        if axion_decoherence_rate is None:
            axion_decoherence_rate = 0 * unit.Hz
        nu_L_spread = self.sample.gamma / (2 * PI) * magnet.B_spread - self.RCF_freq
        nu_L_abs_max = max(np.abs(nu_L_spread))
        nu_L_range = max(nu_L_spread) - min(nu_L_spread)
        if rate is None:
            rate = max(
                [
                    50.0 * nu_L_range,
                    50.0 * nu_L_abs_max,
                    100.0 * T2star_relaxation_rate,
                    100.0 * axion_decoherence_rate,
                ]
            )
        # TODO check if rate is chosen to be the max
        self.setRate(rate=rate)
        # -------------------------------------------------------------------------#

        # ----- check if parameter values are within reasonable range -----#
        assert self.numSteps >= 5, "number of steps < 5"
        # numPt >= 2 pi * Delta_nu * duration
        variation = np.abs(
            self.magnet.nFWHM
            * self.magnet.FWHM_B0
            * (self.sample.gamma)
            / (2 * PI)
            * self.duration
        )
        if self.magnet.numPt < 2 * variation.to_value(unit.one):
            warnings.warn(
                f"{_getLocationPrefix()} {msgPrefix} magnet_det.numPt may be too few.",
                UserWarning,
                stacklevel=2,
            )

        # simulation rate should be 10 times larger than maximum Larmor frequency
        # from experience, simulation rate should be 20 times greater than the max. of signal frequency in the rotating frame
        if self.rate < 20 * nu_L_abs_max:
            warnings.warn(
                f"{msgPrefix} the simulation rate ({self.rate.to(unit.Hz):g}) might be too small compared to signal frequency ({nu_L_abs_max.to(unit.Hz):g}).",
                UserWarning,
                stacklevel=2,
            )

        if self.sample.T2 > self.sample.T1:
            warnings.warn(
                f"{msgPrefix} T2 is larger than T1.", UserWarning, stacklevel=2
            )

        if self.rate <= 10 * (1.0 / self.sample.T2):
            warnings.warn(
                f"{msgPrefix} the simulation rate ({self.rate:g}) might be too small compared to T2 relaxation rate ({1.0 / self.sample.T2:g}).",
                UserWarning,
                stacklevel=2,
            )
        if self.rate <= 1 / self.duration:
            warnings.warn(
                f"{msgPrefix} the simulation rate ({self.rate:g}) might be too small so there are only {self.numSteps:d} step(s) in the duration of {self.duration:g}.",
                UserWarning,
                stacklevel=2,
            )
        # ----- ----------------------------------------------------- -----#

    def setRate(self, rate: Quantity):
        msgPrefix = f"[{self.__class__.__name__}.{self.setRate.__name__}]"
        assert rate is not None, f"{msgPrefix} rate is None"
        self.rate = rate
        self.rate_Hz = float(rate.to_value(unit.Hz))  # TODO remove?
        self.timeStep = (
            1.0 / self.rate
        )  # the key parameter in setting simulation timing
        self.timeLen: int = int(np.ceil(self.duration * self.rate).to_value(unit.one))
        self.numSteps: int = self.timeLen - 1
        if self.numSteps > 1e8:
            warnings.warn(
                f"{msgPrefix} Simulation.numSteps = {self.numSteps:.1e} > 1e8 is very large. Long simulation time consumption expected.",
                UserWarning,
                stacklevel=2,
            )

    def suggestRate(self, verbose: bool = False):
        # ----- check if parameter values are within reasonable range -----#
        msgPrefix = f"[{self.__class__.__name__}.{self.suggestRate.__name__}]"
        # compute the maximum of (absolute) Larmor frequencies
        nu_L_max = (
            self.sample.gamma / (2 * PI) * self.magnet.B_spread
        ).max() - self.RCF_freq
        nu_L_min = (
            self.sample.gamma / (2 * PI) * self.magnet.B_spread
        ).min() - self.RCF_freq
        nu_L_abs_max = max([abs(nu_L_max), abs(nu_L_min)])

        # compute T2 relaxation rate
        T2Rate = 1.0 / self.sample.T2

        # resolution bandwidth (RBW)
        RBW = (1 / self.duration).to(unit.Hz)

        if verbose:
            print(f"{_getLocationPrefix()} {msgPrefix} Larmor frequency range = [{nu_L_min:g}, {nu_L_max:g}]")
            print(
                msgPrefix,
                f"the maximum of (absolute) Larmor frequencies  = {nu_L_abs_max:g}",
            )
            print(f"{_getLocationPrefix()} {msgPrefix} T2 relaxation rate = {nu_L_abs_max:g}")
            print(f"{_getLocationPrefix()} {msgPrefix} resolution bandwidth (RBW) = {RBW:g}")
        # from experience, simulation rate should be 20 times greater than the max. of signal frequency in the rotating frame
        rate = np.amax([21 * nu_L_abs_max, 10 * T2Rate, 10 * RBW])
        return rate

    def getTimeStamp(self):
        """Return one timestamp for each simulated magnetization sample.

        The solver advances ``timeLen - 1`` intervals, each exactly
        ``timeStep`` long. Therefore sample ``i`` is at ``i * timeStep``;
        the last sample is one step before ``timeLen * timeStep``.
        """
        msgPrefix = f"[{self.__class__.__name__}.{self.getTimeStamp.__name__}]"
        return np.arange(self.timeLen) * self.timeStep

    def estimateRuntime(self, verbose: bool = False) -> Quantity[unit.s]:
        msgPrefix = f"[{self.__class__.__name__}.{self.estimateRuntime.__name__}]"
        t_trjry = (
            T_SIMUSTEP_S
            * self.numSteps
            * self.magnet.numPt
            * self.excField.B_vec.shape[0]
        ) * unit.s
        if verbose:
            print(
                msgPrefix,
                "Estimated runtime = " + f"{t_trjry:g}",
                flush=True,
            )
        return t_trjry

    def generateTrajectories(
        self, cleanup: bool = False, integrator="RK4", verbose: bool = False
    ):
        """
        Generate trajectory of magnetization vector in Cartesian coordinate system
        based on kinetic simulation for Bloch equations.
        Parameters
        ----------
        cleanup : bool, optional
            whether to delete the intermediate variables after generating trajectories, by default False
        integrator : str, optional
            the numerical integrator to use, by default "RK4". Another option is "taylor"
        verbose : bool, optional
            whether to print time consumption, by default False
        Returns
        -------
        None
            The generated trajectories are stored in self.trjry with shape (numFields, numSteps
        """
        msgPrefix = f"[{self.__class__.__name__}.{self.generateTrajectories.__name__}]"
        M = self.init_M_amp
        theta = self.init_M_theta_rad
        phi = self.init_M_phi_rad
        [Mx0, My0, Mz0] = np.array(
            [
                M * np.sin(theta) * np.cos(phi),
                M * np.sin(theta) * np.sin(phi),
                M * np.cos(theta),
            ]
        )
        # M_init = np.array([Mx0, My0, Mz0])
        # normalized magnetization at equilibrium
        # sign of the magnetization is considered
        M0eqb_norm = self.M0eqb / np.abs(self.M0eqb)

        # self.excField.B_vec and self.excField.dBdt_vec should have shape (numFields, numTimeSteps, 3)
        # if they are 1D arrays of shape (numSteps, 3),
        # reshape them to (1, numSteps, 3) so that they can be used in the loop without error
        if self.excField.B_vec.ndim == 2 and self.excField.B_vec.shape[1] == 3:
            self.excField.B_vec = self.excField.B_vec[np.newaxis, :, :]
        elif self.excField.B_vec.ndim != 3 or self.excField.B_vec.shape[2] != 3:
            raise ValueError(
                f"excField.B_vec has invalid shape {self.excField.B_vec.shape}, expected (numFields, numSteps, 3) or (numSteps, 3)"
            )
        if verbose:
            print(f"{_getLocationPrefix()} {msgPrefix} B_vec       shape={self.excField.B_vec.shape}")
            print(
                msgPrefix,
                f"B_spread    shape={self.magnet.B_spread.shape}  range=[{self.magnet.B_spread.min():g}, {self.magnet.B_spread.max():g}]",
            )
            print(
                msgPrefix,
                f"ratios      shape={self.magnet.ratios.shape}  sum={self.magnet.ratios.sum():g}",
            )
            print(
                msgPrefix,
                f"gamma       = {(self.sample.gamma).to_value(unit.rad * unit.Hz / unit.T):.6g} rad·Hz/T",
            )
            print(f"{_getLocationPrefix()} {msgPrefix} timeStep    = {self.timeStep.to(unit.s):g}")
            print(f"{_getLocationPrefix()} {msgPrefix} T1          = {self.sample.T1.to(unit.s):g}")
            print(f"{_getLocationPrefix()} {msgPrefix} T2          = {self.sample.T2.to(unit.s):g}")
            print(f"{_getLocationPrefix()} {msgPrefix} RCF_freq    = {self.RCF_freq.to(unit.Hz):g}")
            print(f"{_getLocationPrefix()} {msgPrefix} M0          = ({Mx0:g}, {My0:g}, {Mz0:g})")
            print(f"{_getLocationPrefix()} {msgPrefix} M0eqb_norm  = {M0eqb_norm}")
            print(f"{_getLocationPrefix()} {msgPrefix} integrator  = {integrator!r}")

        # Use the kinetic simulation function from blochsimulation to generate trajectories
        self.trjry, self.dMdt, self.d2Mdt2 = bs.generateTrajectories(
            self.excField.B_vec.to_value(unit.T),
            self.magnet.B_spread.to_value(unit.T),
            self.magnet.ratios,
            (self.sample.gamma).to_value(unit.rad * unit.Hz / unit.T),
            self.timeStep.to_value(unit.s),
            self.sample.T1.to_value(unit.s),
            self.sample.T2.to_value(unit.s),
            self.RCF_freq.to_value(unit.Hz),
            Mx0,
            My0,
            Mz0,
            M0eqb_norm.to_value(unit.one),
            integrator,
        )
        if cleanup:
            del self.dMdt, self.d2Mdt2

    def cleanup(self):
        msgPrefix = f"[{self.__class__.__name__}.{self.cleanup.__name__}]"
        for attr in ["trjry", "dMdt", "d2Mdt2"]:
            if hasattr(self, attr):
                delattr(self, attr)

    def monitorTrajectories(
        self,
        plotRate: float = None,  #
        verbose: bool = False,
    ):
        warnings.warn(
            "monitorTrajectories is deprecated and will be removed in a future version.",
            DeprecationWarning,
            stacklevel=2,
        )
        msgPrefix = f"[{self.__class__.__name__}.{self.monitorTrajectories.__name__}]"
        self.rate_Hz: float = self.rate.to_value(unit.Hz)
        if plotRate is None:
            plotRate = self.rate_Hz

        if plotRate > self.rate_Hz:
            print("WARNING: samprate > self.rate. samprate will be decreased to rate")
            plotRate = self.rate_Hz
            plotIntv = 1
        else:
            plotIntv = int(1.0 * self.rate_Hz / plotRate)
        numFields, timeLen, _ = self.trjry.shape
        # self.trjry.shape = (numFields, timeLen, 3)
        # self.trjry_visual.shape = (timeLen, 3)
        # self.trjry_mean = np.mean(
        #     self.trjry, axis=0
        # )  # or
        if numFields > 1 and len(self.trjry) > 1:
            self.trjry_mean = self.trjry.mean(axis=0)
            self.Mabs_mean = np.sqrt(
                self.trjry[:, :, 0] ** 2 + self.trjry[:, :, 1] ** 2
            ).mean(axis=0)
            self.M_std = np.sqrt(
                self.trjry[:, :, 0] ** 2 + self.trjry[:, :, 1] ** 2
            ).std(axis=0)
            magfield = np.concatenate(
                (
                    self.excField.B_vec.mean(axis=0),
                    [self.excField.B_vec.mean(axis=0)[-1]],
                ),
                axis=0,
            )
        else:
            self.trjry_mean = self.trjry[0]
            self.Mabs_mean = np.sqrt(
                self.trjry[0, :, 0] ** 2 + self.trjry[0, :, 1] ** 2
            )
            self.M_std = None
            magfield = np.concatenate(
                (self.excField.B_vec[0], [self.excField.B_vec[0][-1]]),
                axis=0,
            )
        BfieldTimeStamp_s = self.timeStep * np.arange(magfield.shape[0])
        timeStamp_s = self.timeStep * np.arange(self.Mabs_mean.shape[0])

        fig = plt.figure(figsize=(15 * 0.8, 7 * 0.8), dpi=150)  #
        gs = gridspec.GridSpec(nrows=2, ncols=4)  #
        # fix the margins
        left = 0.083
        bottom = 0.1
        right = 0.985
        top = 0.924
        wspace = 0.313
        hspace = 0.271
        fig.subplots_adjust(
            left=left, top=top, right=right, bottom=bottom, wspace=wspace, hspace=hspace
        )

        Ba_ax = fig.add_subplot(gs[0, 0])
        Mabs_ax = fig.add_subplot(gs[1, 0], sharex=Ba_ax)
        Mxy_ax = fig.add_subplot(gs[0, 1], sharex=Ba_ax)
        Mz_ax = fig.add_subplot(gs[1, 1], sharex=Ba_ax)
        dMxydt_ax = fig.add_subplot(gs[0, 2], sharex=Ba_ax)
        dMzdt_ax = fig.add_subplot(gs[1, 2], sharex=Ba_ax)
        d2Mxydt_ax = fig.add_subplot(gs[0, 3], sharex=Ba_ax)
        d2Mzdt_ax = fig.add_subplot(gs[1, 3], sharex=Ba_ax)

        # if self.excType == "RandomJump":
        #     lastnum = -2
        # else:
        #     lastnum = -1
        lastIndx = -1
        # print("np.std(BALP_array_step[:, 0]) =", np.std(BALP_array_step[:, 0]))
        # print("np.std(BALP_array_step[:, 1]) =", np.std(BALP_array_step[:, 1]))

        # print("np.std(self.trjry[:, 0]) =", np.std(self.trjry[:, 0]))
        # print("np.std(self.trjry[:, 1]) =", np.std(self.trjry[:, 1]))
        Ba_ax.plot(
            BfieldTimeStamp_s[0:lastIndx:plotIntv],
            magfield[0:lastIndx:plotIntv, 0],
            label="$B_{x}$",
            color="tab:blue",
            alpha=0.7,
        )
        Ba_ax.plot(
            BfieldTimeStamp_s[0:lastIndx:plotIntv],
            magfield[0:lastIndx:plotIntv, 1],
            label="$B_{y}$",
            color="tab:orange",
            alpha=0.7,
        )
        Ba_ax.plot(
            BfieldTimeStamp_s[0:lastIndx:plotIntv],
            magfield[0:lastIndx:plotIntv, 2],
            label="$B_{z}$",
            color="tab:green",
            alpha=0.7,
        )

        Ba_ax.set_ylabel("Magnetic field (T)")  # $B_\\mathrm{exc}$
        Ba_ax.set_xlabel("time (s)")
        Ba_ax.legend(loc="upper right")

        Mabs_ax.plot(
            timeStamp_s[0:lastIndx:plotIntv],
            self.Mabs_mean[0:lastIndx:plotIntv],
            label="mean",
            color="tab:orange",
            alpha=1,
            zorder=7,
        )
        if self.M_std is not None:
            Mabs_ax.errorbar(
                x=timeStamp_s[0:lastIndx:plotIntv],
                y=self.Mabs_mean[0:lastIndx:plotIntv],
                yerr=self.M_std[0:lastIndx:plotIntv],
                label="standard deviation",
                color="tab:blue",
                alpha=1,
            )

        Mabs_ax.set_ylabel("$M_{xy}$")
        Mabs_ax.set_xlabel("time (s)")
        Mabs_ax.legend(loc="upper right")

        Mxy_ax.plot(
            timeStamp_s[0:lastIndx:plotIntv],
            self.trjry_mean[0:lastIndx:plotIntv, 0],
            label="$M_x$",
            color="tab:orange",
            alpha=1,
        )
        Mxy_ax.plot(
            timeStamp_s[0:lastIndx:plotIntv],
            self.trjry_mean[0:lastIndx:plotIntv, 1],
            label="$M_y$",
            color="tab:blue",
            alpha=1,
        )
        Mxy_ax.plot(
            timeStamp_s[0:lastIndx:plotIntv],
            self.Mabs_mean[0:lastIndx:plotIntv],
            label="$|M_\\mathrm{transverse}|$",
            color="tab:brown",
            alpha=1.0,
            linestyle="--",
        )

        Mxy_ax.legend(loc="upper right")
        # Mxy_ax.set_xlabel("time (s)")
        Mxy_ax.set_ylabel("")
        Mxy_ax.grid()

        Mz_ax.plot(
            timeStamp_s[0:lastIndx:plotIntv],
            self.trjry_mean[0:lastIndx:plotIntv, 2],
            label="$M_z$",
            color="tab:pink",
        )
        # Mz_ax.plot(
        #     timeStamp_s[0:lastIndx:plotIntv],
        #     self.trjry_mean[0:lastIndx:plotIntv, 2]-np.cos(2 * np.pi * (1/0.08) * timeStamp_s[0:lastIndx:plotIntv]),
        #     label="cosine line - ",
        #     color="k",
        # )
        Mz_ax.scatter(
            timeStamp_s[0:lastIndx:plotIntv],
            self.trjry_mean[0:lastIndx:plotIntv, 2],
            # label="$M_z$",
            color="tab:pink",
        )
        Mz_ax.legend(loc="upper right")
        Mz_ax.grid()
        Mz_ax.set_xlabel("time (s)")
        Mz_ax.set_ylabel("")
        # Mz_ax.set_ylim(top=1.1)

        # dMxydt_ax.plot(
        #     self.timeStamp_s[0:lastIndx:plotIntv],
        #     self.dMdt[0 : -1 : plotIntv, 0],
        #     label="$d M_x / dt$",
        #     color="tab:gray",
        #     alpha=0.7,
        # )
        # dMxydt_ax.plot(
        #     self.timeStamp_s[0:lastIndx:plotIntv],
        #     self.dMdt[0 : -1 : plotIntv, 1],
        #     label="$d M_y / dt$",
        #     color="tab:olive",
        #     alpha=0.7,
        # )
        # dMxydt_ax.legend(loc="upper right")
        # dMxydt_ax.grid()
        # # dMxydt_ax.set_xlabel('time (s)')
        # dMxydt_ax.set_ylabel("")

        # dMzdt_ax.plot(
        #     self.timeStamp_s[0:lastIndx:plotIntv],
        #     self.dMdt[0 : -1 : plotIntv, 2],
        #     label="$d M_z / dt$",
        #     color="tab:cyan",
        #     alpha=1,
        # )
        # dMzdt_ax.legend(loc="upper right")
        # dMzdt_ax.grid()
        # dMzdt_ax.set_xlabel("time (s)")
        # dMzdt_ax.set_ylabel("")

        # d2Mxydt_ax.plot(
        #     self.timeStamp_s[0:lastIndx:plotIntv],
        #     self.d2Mdt2[0 : -1 : plotIntv, 0],
        #     label="$d^2 M_x /d t^2$",
        #     color="tab:blue",
        #     alpha=0.7,
        # )
        # d2Mxydt_ax.plot(
        #     self.timeStamp_s[0:lastIndx:plotIntv],
        #     self.d2Mdt2[0 : -1 : plotIntv, 1],
        #     label="$d^2 M_y /d t^2$",
        #     color="tab:cyan",
        #     alpha=0.7,
        # )
        # d2Mxydt_ax.legend(loc="upper right")
        # d2Mxydt_ax.grid()
        # d2Mxydt_ax.set_ylabel("")

        # d2Mzdt_ax.plot(
        #     self.timeStamp_s[0:lastIndx:plotIntv],
        #     self.d2Mdt2[0 : -1 : plotIntv, 2],
        #     label="$d^2 M_z /d t^2$",
        #     color="tab:purple",
        #     alpha=1,
        # )
        # d2Mzdt_ax.legend(loc="upper right")
        # d2Mzdt_ax.grid()
        # d2Mzdt_ax.set_xlabel("time (s)")
        # d2Mzdt_ax.set_ylabel("")

        fig.suptitle(f"T2={self.sample.T2:g}; T1={self.sample.T1:g}")

        plt.show()

    def keepMeanStd(self, debug: bool = False):
        """
        Keep the mean values and standard deviations of the results
        """
        msgPrefix = f"[{self.__class__.__name__}.{self.keepMeanStd.__name__}]"
        if hasattr(self.excField, "B_vec"):
            self.excField.B_vec_mean = self.excField.B_vec.mean(axis=0)
            self.excField.B_vec_std = self.excField.B_vec.std(axis=0)
            # self.excField.B_vec.shape = (numFields, numSteps, 3)
            # self.excField.B_vec_mean.shape = (numSteps, 3)
            if not debug:
                del self.excField.B_vec
        else:
            assert hasattr(self.excField, "B_vec_mean"), (
                f"{_getLocationPrefix()} {msgPrefix}No excField.B_vec nor B_vec_mean"
            )
            assert hasattr(self.excField, "B_vec_std"), (
                f"{_getLocationPrefix()} {msgPrefix}No excField.B_vec nor B_vec_std"
            )

        if hasattr(self, "trjry"):
            Mxy_magnitudes: np.ndarray = np.sqrt(
                self.trjry[:, :, 0] ** 2 + self.trjry[:, :, 1] ** 2
            )
            # Mx_magnitudes: np.ndarray = np.abs(self.trjry[:, :, 0])
            # My_magnitudes: np.ndarray = np.abs(self.trjry[:, :, 1])
            # Mz_magnitudes: np.ndarray = np.abs(self.trjry[:, :, 2])
            self.M_mean = self.trjry.mean(axis=0)
            self.M_std = self.trjry.std(axis=0)

            Mx: np.ndarray = self.trjry[:, :, 0]
            My: np.ndarray = self.trjry[:, :, 1]
            Mz: np.ndarray = self.trjry[:, :, 2]

            # mean of root of squares
            self.Mxy_mrs = Mxy_magnitudes.mean(axis=0)
            self.Mxy_srs = Mxy_magnitudes.std(axis=0)

            # square root of mean of squares
            self.Mxy_rms = np.sqrt((Mxy_magnitudes**2).mean(axis=0))
            self.Mxy_rss = np.sqrt((Mxy_magnitudes**2).std(axis=0))

            # # mean and std of each component
            # self.Mx_mean = Mx.mean(axis=0)
            # self.Mx_std = Mx.std(axis=0)

            # self.My_mean = My.mean(axis=0)
            # self.My_std = My.std(axis=0)

            # self.Mz_mean = Mz.mean(axis=0)
            # self.Mz_std = Mz.std(axis=0)
            if not debug:
                del (
                    self.trjry,
                    Mxy_magnitudes,
                    Mx,
                    My,
                    Mz,
                )
        else:
            assert hasattr(self, "Mxy_mrs"), f"{_getLocationPrefix()} {msgPrefix}No trjry nor Mxy_mrs"
            assert hasattr(self, "Mxy_srs"), f"{_getLocationPrefix()} {msgPrefix}No trjry nor Mxy_srs"
            assert hasattr(self, "Mxy_rms"), f"{_getLocationPrefix()} {msgPrefix}No trjry nor Mxy_rms"
            assert hasattr(self, "Mxy_rss"), f"{_getLocationPrefix()} {msgPrefix}No trjry nor Mxy_rss"

    def displayTrjries(
        self,
        plotRate_Hz: float = None,  #
        verbose: bool = False,
    ):
        msgPrefix = f"[{self.__class__.__name__}.{self.displayTrjries.__name__}]"
        if plotRate_Hz is None:
            plotRate_Hz = self.rate_Hz

        if plotRate_Hz > self.rate_Hz:
            print("WARNING: samprate > self.rate. samprate will be decreased to rate")
            plotRate_Hz = self.rate_Hz
            plotIntv = 1
        else:
            plotIntv = int(1.0 * self.rate_Hz / plotRate_Hz)

        timeStamp = np.linspace(
            start=0, stop=(self.timeLen) * self.timeStep.si, num=len(self.M_mean[:, 0])
        )
        fig = plt.figure(figsize=(17 / 2.54, 9 / 2.54), dpi=300)  #
        gs = gridspec.GridSpec(nrows=2, ncols=3)  #
        # fix the margins
        left = 0.1
        bottom = 0.1
        right = 0.985
        top = 0.924
        wspace = 0.313
        hspace = 0.260
        fig.subplots_adjust(
            left=left, top=top, right=right, bottom=bottom, wspace=wspace, hspace=hspace
        )
        B_t_ax = fig.add_subplot(gs[0, 0])
        # B_f_ax = fig.add_subplot(gs[1, 0])
        Mx_ax = fig.add_subplot(gs[0, 1], sharex=B_t_ax)
        My_ax = fig.add_subplot(gs[0, 2], sharex=Mx_ax, sharey=Mx_ax)
        Mxy_ax = fig.add_subplot(gs[1, 1], sharex=Mx_ax, sharey=Mx_ax)
        Mz_ax = fig.add_subplot(gs[1, 2], sharex=Mx_ax)
        M_axes = [Mx_ax, My_ax, Mz_ax, Mxy_ax]
        all_axes = [B_t_ax, Mx_ax, My_ax, Mz_ax, Mxy_ax]
        lastIndx = -1
        B_ax_labels = ["x", "y", "z", "freq"]
        M_ax_labels = ["x", "y", "z", "xy"]
        colorSets = np.array(
            [
                ["tab:orange", "tab:blue"],
                ["tab:red", "tab:blue"],
                ["tab:green", "tab:blue"],
                ["tab:pink", "tab:blue"],
            ]
        )
        # Sets = [["tab:orange", "tab:blue"],["tab:red", "tab:blue"],["tab:green", "tab:blue"],["tab:black", "tab:blue"]]
        B_mean = [
            self.excField.B_vec_mean[:, 0],
            self.excField.B_vec_mean[:, 1],
            self.excField.B_vec_mean[:, 2],
        ]
        B_std = [
            self.excField.B_vec_std[:, 0],
            self.excField.B_vec_std[:, 1],
            self.excField.B_vec_std[:, 2],
        ]
        M_mean = [self.M_mean[:, 0], self.M_mean[:, 1], self.M_mean[:, 2], self.Mxy_mrs]
        M_std = [self.M_std[:, 0], self.M_std[:, 1], self.M_std[:, 2], self.Mxy_srs]

        # Force scientific notation on ticks, not as offset
        formatter = ScalarFormatter(useMathText=True)
        formatter.set_scientific(True)
        formatter.set_powerlimits((-1, 1))  # control when to switch to scientific
        for i, axis in enumerate(["x", "y", "z"]):
            # check(timeStamp_s.shape)
            # check(B_mean[i].shape)
            # lastIndx = min(len(timeStamp_s), len(B_mean[i])) # I do not suggest to use this one..
            lastIndx = len(B_mean[i])
            B_t_ax.errorbar(
                x=timeStamp[0:lastIndx:plotIntv],
                y=B_mean[i][0:lastIndx:plotIntv],
                yerr=B_std[i][0:lastIndx:plotIntv],
                label="$B_{" + axis + "}$",
                color=colorSets[i, 1],
                alpha=1,
            )
            B_t_ax.plot(
                timeStamp[0:lastIndx:plotIntv],
                B_mean[i][0:lastIndx:plotIntv],
                label="$B_{" + axis + "}$",
                color=colorSets[i, 0],
                alpha=1,
                zorder=3,
            )
        B_t_ax.set_ylabel(
            f"Excitation field ({B_mean[0][0].unit.to_string('unicode')})"
        )
        # TODO plot frequency domain in B_f_ax

        for i, ax in enumerate(M_axes):
            ax.errorbar(
                x=timeStamp[0:lastIndx:plotIntv],
                y=M_mean[i][0:lastIndx:plotIntv],
                yerr=M_std[i][0:lastIndx:plotIntv],
                label="$M_{" + M_ax_labels[i] + "} / M_\\mathrm{eqb}$",
                color=colorSets[i, 1],
                alpha=1,
            )
            ax.plot(
                timeStamp[0:lastIndx:plotIntv],
                M_mean[i][0:lastIndx:plotIntv],
                label="$M_{" + M_ax_labels[i] + "} / M_\\mathrm{eqb}$",
                color=colorSets[i, 0],
                alpha=1,
                zorder=3,
            )
            # ax.yaxis.set_major_formatter(FuncFormatter(sci_fmt))

        for ax in all_axes:
            ax.set_xlabel(f"Time ({timeStamp.unit.to_string('unicode')})")
            ax.set_ylabel("")
            ax.grid()
            ax.legend(loc="upper right")

        Mz_ax.set_ylim(bottom=Mxy_ax.get_ylim()[0])

        fig.suptitle(
            f"Magnet {self.magnet.B0.to(unit.T):g} {self.magnet.FWHM.to(ppm):g}"
            + f"\nSample {self.sample.name} T1={self.sample.T1:g} T2={self.sample.T2.si:g} T2*={self.T2star.si:g}"
        )
        plt.tight_layout()
        plt.show()
        return M_axes

    def displayTrjry(
        self,
        plotRate_Hz: float = None,  #
        verbose: bool = False,
    ):
        # TODO remove?
        msgPrefix = f"[{self.__class__.__name__}.{self.displayTrjry.__name__}]"
        if plotRate_Hz is None:
            plotRate_Hz = self.rate_Hz

        if plotRate_Hz > self.rate_Hz:
            print("WARNING: samprate > self.rate. samprate will be decreased to rate")
            plotRate_Hz = self.rate_Hz
            plotIntv = 1
        else:
            plotIntv = int(1.0 * self.rate_Hz / plotRate_Hz)

        timeStamp = np.linspace(
            start=0, stop=(self.timeLen) * self.timeStep.si, num=len(self.M_mean[:, 0])
        )
        fig = plt.figure(figsize=(17 / 2.54, 9 / 2.54), dpi=300)  #
        gs = gridspec.GridSpec(nrows=2, ncols=3)  #
        # fix the margins
        left = 0.1
        bottom = 0.1
        right = 0.97
        top = 0.924
        wspace = 0.35
        hspace = 0.40
        fig.subplots_adjust(
            left=left, top=top, right=right, bottom=bottom, wspace=wspace, hspace=hspace
        )
        B_t_ax = fig.add_subplot(gs[0, 0])
        # B_f_ax = fig.add_subplot(gs[1, 0])
        Mx_ax = fig.add_subplot(gs[0, 1], sharex=B_t_ax)
        My_ax = fig.add_subplot(gs[0, 2], sharex=Mx_ax, sharey=Mx_ax)
        Mxy_ax = fig.add_subplot(gs[1, 1], sharex=Mx_ax, sharey=Mx_ax)
        Mz_ax = fig.add_subplot(gs[1, 2], sharex=Mx_ax)
        M_axes = [Mx_ax, My_ax, Mz_ax, Mxy_ax]
        all_axes = [B_t_ax, Mx_ax, My_ax, Mz_ax, Mxy_ax]
        lastIndx = -1
        B_ax_labels = ["x", "y", "z", "freq"]
        M_ax_labels = ["x", "y", "z", "xy"]
        colorSets = np.array(
            [
                ["tab:orange", "tab:blue"],
                ["tab:red", "tab:blue"],
                ["tab:green", "tab:blue"],
                ["tab:pink", "tab:blue"],
            ]
        )
        # Sets = [["tab:orange", "tab:blue"],["tab:red", "tab:blue"],["tab:green", "tab:blue"],["tab:black", "tab:blue"]]
        B_mean = [
            self.excField.B_vec_mean[:, 0],
            self.excField.B_vec_mean[:, 1],
            self.excField.B_vec_mean[:, 2],
        ]
        B_std = [
            self.excField.B_vec_std[:, 0],
            self.excField.B_vec_std[:, 1],
            self.excField.B_vec_std[:, 2],
        ]
        M_mean = [self.M_mean[:, 0], self.M_mean[:, 1], self.M_mean[:, 2], self.Mxy_mrs]
        M_std = [self.M_std[:, 0], self.M_std[:, 1], self.M_std[:, 2], self.Mxy_srs]

        # Force scientific notation on ticks, not as offset
        formatter = ScalarFormatter(useMathText=True)
        formatter.set_scientific(True)
        formatter.set_powerlimits((-1, 1))  # control when to switch to scientific
        for i, axis in enumerate(["x", "y", "z"]):
            lastIndx = len(B_mean[i])
            B_t_ax.plot(
                timeStamp[0:lastIndx:plotIntv],
                B_mean[i][0:lastIndx:plotIntv],
                label="$B_{" + axis + "}$",
                color=colorSets[i, 0],
                alpha=1,
                zorder=3,
            )
        B_t_ax.set_ylabel(
            f"Excitation field ({B_mean[0][0].unit.to_string('unicode')})"
        )

        # TODO plot frequency domain in B_f_ax

        for i, ax in enumerate(M_axes):
            ax.plot(
                timeStamp[0:lastIndx:plotIntv],
                M_mean[i][0:lastIndx:plotIntv],
                label="$M_{" + M_ax_labels[i] + "} / M_{\\mathrm{eqb}}$",
                color=colorSets[i, 0],
                alpha=1,
                zorder=3,
            )
            # ax.yaxis.set_major_formatter(FuncFormatter(sci_fmt))

        for ax in all_axes:
            ax.set_xlabel(f"Time ({timeStamp.unit.to_string('unicode')})")
            ax.grid()
            ax.legend(loc="upper right")

        B_t_ax.set_ylabel(f"$B$ ({B_mean[0].unit.to_string('unicode')})")
        for ax in M_axes:
            ax.set_ylabel("$M / M_{\\mathrm{eqb}}$")

        # Mz_ax.set_ylim(bottom=Mxy_ax.get_ylim()[0])

        fig.suptitle(
            f"Magnet {self.magnet.B0:g} {self.magnet.FWHM.to(ppm):g}"
            + f"\nSample {self.sample.name} T1={self.sample.T1:g} T2={self.sample.T2.si:g} T2*={self.T2star.si:g}"
        )
        plt.tight_layout()
        plt.show()
        return M_axes

    def visualizeTrajectory3D(
        self,
        plotrate: float = None,  # [Hz]
        # rotframe=True,
        verbose=False,
    ):
        """3D visulization of magnetization vector trajectory"""
        msgPrefix = f"[{self.__class__.__name__}.{self.visualizeTrajectory3D.__name__}]"
        if plotrate is None:
            plotrate = self.rate_Hz

        if plotrate > self.rate_Hz:
            print(
                msgPrefix,
                "WARNING: plotrate > self.rate. plotrate will be decreased to rate",
            )
            plotrate = self.rate_Hz
            plotintv = 1
        else:
            plotintv = int(1.0 * self.rate_Hz / plotrate)

        # 3D plot for magnetization vector
        fig = plt.figure(figsize=(6, 5), dpi=150)
        gs = gridspec.GridSpec(nrows=1, ncols=1)
        # fig.subplots_adjust(left=left, top=top, right=right,
        #                             bottom=bottom, wspace=wspace, hspace=hspace)
        # threeD_ax:plt.Axes = fig.add_subplot(gs[0, 0], projection="3d")
        threeD_ax: Axes3D = fig.add_subplot(gs[0, 0], projection="3d")

        # verts = []
        # verts.append(list(zip(frequencies, spectrum_arr[i])))
        # print('verts.shape ', len(verts), len(verts[0]))
        # popt_arr = np.array(popt_arr)
        # confi95_arr = np.array(confi95_arr)
        # print('popt_arr.shape ', popt_arr.shape)
        # print('confi95_arr.shape ', popt_arr.shape)
        # poly = PolyCollection(verts)  # , facecolors=[cc('r'), cc('g'), cc('b'), cc('y')]
        # poly.set_alpha(0.9)
        # threeD_ax.add_collection3d(poly, zs=time_arr, zdir='y')
        # threeD_ax.set_xlabel('absolute frequency / ' + specxunit)
        # threeD_ax.set_xlim3d(np.amin(frequencies), np.amax(frequencies))
        # threeD_ax.set_zlabel('Flux PSD / $10^{-9}$' + specyunit, rotation=180)
        # threeD_ax.set_zlim3d(np.amin(spectrum_arr), np.amax(spectrum_arr))
        threeD_ax.plot(
            xs=self.trjry_mean[0:-1:plotintv, 0],
            ys=self.trjry_mean[0:-1:plotintv, 1],
            zs=self.trjry_mean[0:-1:plotintv, 2],
            zdir="z",
        )

        threeD_ax.zaxis._axinfo["juggled"] = (1, 2, 0)
        # threeD_ax.set_ylabel('Time / min')
        # threeD_ax.set_ylim3d(np.amin(time_arr)-5, np.amax(time_arr)+5)
        threeD_ax.grid(False)
        threeD_ax.w_xaxis.set_pane_color((1, 1, 1, 0.0))
        threeD_ax.w_yaxis.set_pane_color((1, 1, 1, 0.0))
        threeD_ax.w_zaxis.set_pane_color((1, 1, 1, 0.0))

        r = self.init_M_amp
        u, v = np.mgrid[0 : 2 * np.pi : 30j, 0 : np.pi : 20j]
        x = np.cos(u) * np.sin(v)
        y = np.sin(u) * np.sin(v)
        z = np.cos(v)
        threeD_ax.plot_surface(x, y, z, cmap=plt.cm.YlGnBu_r, alpha=0.4)
        XYZlim = [-1.2, 1.2]
        threeD_ax.set_xlim3d(XYZlim)
        threeD_ax.set_ylim3d(XYZlim)
        threeD_ax.set_zlim3d(XYZlim)
        try:
            threeD_ax.set_aspect("equal")
        except NotImplementedError:
            pass
        threeD_ax.set_box_aspect((1, 1, 1))

        threeD_ax.xaxis.set_label_text("x")  #
        threeD_ax.yaxis.set_label_text("y")  #
        threeD_ax.zaxis.set_label_text("z")  #

        fig.suptitle(f"T2={self.sample.T2:g}; T1={self.sample.T1:g}")
        plt.tight_layout()
        plt.show()

    def saveToH5(self, path: str = None, verbose: bool = False):
        """ """
        msgPrefix = f"[{self.__class__.__name__}.{self.saveToH5.__name__}]"
        if path[-3:] != ".h5":
            suffix = ".h5"
        else:
            suffix = ""
        h5f = h5py.File(path + suffix, "w")
        # save_LIA = True
        save_simu = True
        save_axion = False
        save_station = False
        save_sample = True
        save_magnet = True

        if save_simu:
            simu_group = h5f.create_group("simulation")
            print("self.quantities = ", self.quantities)
            self.saveToH5group(group=simu_group, verbose=True)

            if self.trjry is not None:
                M_group = h5f.create_group("magnetization")
                M_mean = np.sqrt(
                    self.trjry[:, :, 0] ** 2 + self.trjry[:, :, 1] ** 2
                ).mean(axis=0)
                M_std = np.sqrt(
                    self.trjry[:, :, 0] ** 2 + self.trjry[:, :, 1] ** 2
                ).std(axis=0)
                save_phys_quantity(
                    group=M_group,
                    name="magnetization(mean)",
                    value=M_mean,
                    unit="dimensionless",
                )
                save_phys_quantity(
                    group=M_group,
                    name="magnetization(std)",
                    value=M_std,
                    unit="dimensionless",
                )

        if save_axion:
            axion_group = h5f.create_group("axion_wind")
            self.axion.saveToH5group(group=axion_group)

        # if save_station:
        #     h5station = h5f.create_group("Station")
        #     h5station.create_dataset("name", data=[self.station.name])

        if save_sample:
            sample_group = h5f.create_group("sample")
            self.sample.saveToH5group(group=sample_group)

        if save_magnet:
            magnet_group = h5f.create_group("magnet")
            self.magnet.saveToH5group(group=magnet_group)

        h5f.close()

    def loadFromH5(self, path: str = None, verbose: bool = False):
        msgPrefix = f"[{self.__class__.__name__}.{self.loadFromH5.__name__}]"
        # print(pathAndName)
        with h5py.File(path, "r", driver="core") as df:  # h5py loading method
            if verbose:
                check(df.keys())
