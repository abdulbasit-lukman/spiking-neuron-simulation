"""Leaky integrate-and-fire (LIF) neuron model.

Membrane equation (current-based, units: mV, ms, nA, MOhm):

    tau_m * dV/dt = -(V - E_L) + R_m * I(t)

When V reaches V_th the neuron emits a spike, V is reset to V_reset,
and the neuron is held at V_reset for a refractory period t_ref.

Integration uses the exact exponential update for piecewise-constant
input current, which is stable for any time step:

    V(t+dt) = V_inf + (V(t) - V_inf) * exp(-dt / tau_m),
    V_inf   = E_L + R_m * I
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class LIFParams:
    """Parameters of a single LIF neuron (typical cortical values)."""

    tau_m: float = 20.0      # membrane time constant (ms)
    R_m: float = 10.0        # membrane resistance (MOhm) -> R*I in mV for I in nA
    E_L: float = -65.0       # resting potential (mV)
    V_th: float = -50.0      # spike threshold (mV)
    V_reset: float = -65.0   # reset potential (mV)
    t_ref: float = 2.0       # absolute refractory period (ms)

    @property
    def rheobase(self) -> float:
        """Minimum constant current that makes the neuron fire (nA)."""
        return (self.V_th - self.E_L) / self.R_m


def simulate_lif(current, dt=0.1, params=None, V0=None):
    """Simulate one LIF neuron driven by an input-current time series.

    Parameters
    ----------
    current : array_like
        Input current I(t) in nA, sampled every ``dt`` ms.
    dt : float
        Time step in ms.
    params : LIFParams
        Neuron parameters (defaults to typical cortical values).
    V0 : float, optional
        Initial membrane potential (mV); defaults to E_L.

    Returns
    -------
    t : ndarray   time axis (ms)
    V : ndarray   membrane potential (mV); a spike is drawn as a jump to
                  +30 mV at the spike time step for plotting purposes only
    spike_times : ndarray  spike times (ms)
    """
    p = params or LIFParams()
    I = np.asarray(current, dtype=float)
    n = I.size
    t = np.arange(n) * dt
    V = np.empty(n)
    v = p.E_L if V0 is None else float(V0)
    decay = np.exp(-dt / p.tau_m)
    ref_steps = int(round(p.t_ref / dt))
    ref_counter = 0
    spike_times = []

    for i in range(n):
        if ref_counter > 0:
            # Absolute refractory period: clamp at reset potential.
            v = p.V_reset
            ref_counter -= 1
            V[i] = v
            continue
        v_inf = p.E_L + p.R_m * I[i]
        v = v_inf + (v - v_inf) * decay
        if v >= p.V_th:
            spike_times.append(t[i])
            V[i] = 30.0  # plotting marker only, not part of the dynamics
            v = p.V_reset
            ref_counter = ref_steps
        else:
            V[i] = v

    return t, V, np.asarray(spike_times)


def analytical_firing_rate(I, params=None):
    """Exact steady-state firing rate (Hz) of an LIF neuron under
    constant current I (nA), from the analytical inter-spike interval:

        T_isi = t_ref + tau_m * ln( (R_m*I + E_L - V_reset)
                                    / (R_m*I + E_L - V_th) )
        f     = 1 / T_isi

    Returns 0 for currents at or below rheobase.
    """
    p = params or LIFParams()
    I = np.asarray(I, dtype=float)
    drive = p.R_m * I + p.E_L  # steady-state potential V_inf
    rate = np.zeros_like(I, dtype=float)
    active = drive > p.V_th
    isi = p.t_ref + p.tau_m * np.log(
        (drive[active] - p.V_reset) / (drive[active] - p.V_th)
    )  # ms
    rate[active] = 1000.0 / isi  # Hz
    return rate


def poisson_spike_train(rate_hz, duration_ms, dt=0.1, rng=None):
    """Generate a homogeneous Poisson spike train.

    Returns spike times (ms). Inter-spike intervals are exponential,
    which is the defining property of a Poisson process.
    """
    rng = rng or np.random.default_rng()
    if rate_hz <= 0:
        return np.empty(0)
    mean_isi_ms = 1000.0 / rate_hz
    spikes = []
    t = rng.exponential(mean_isi_ms)
    while t < duration_ms:
        spikes.append(t)
        t += rng.exponential(mean_isi_ms)
    return np.asarray(spikes)


def synaptic_current(spike_times, t, weight=0.5, tau_syn=5.0):
    """Convert presynaptic spike times into a postsynaptic current (nA)
    with an exponential synaptic kernel: each spike adds ``weight`` nA
    which then decays with time constant ``tau_syn`` (ms)."""
    dt = t[1] - t[0]
    I = np.zeros_like(t, dtype=float)
    decay = np.exp(-dt / tau_syn)
    spike_steps = set(np.round(np.asarray(spike_times) / dt).astype(int))
    current = 0.0
    for i in range(t.size):
        if i in spike_steps:
            current += weight
        I[i] = current
        current *= decay
    return I
