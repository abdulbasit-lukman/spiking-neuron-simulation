"""Small random excitatory/inhibitory LIF network.

100 neurons (80 excitatory, 20 inhibitory, the usual cortical ratio),
random sparse connectivity, current-based synapses with exponential
decay, and external Poisson drive to every neuron. This is the classic
setup for showing balanced, irregular ("asynchronous") activity:
individual neurons fire irregularly even though the population rate is
roughly steady.
"""

import numpy as np

from .lif import LIFParams


def simulate_network(
    n_exc=80,
    n_inh=20,
    duration_ms=2000.0,
    dt=0.1,
    p_connect=0.1,
    w_exc=0.6,        # nA, excitatory synaptic weight
    w_inh=-2.4,       # nA, inhibitory weight (stronger, fewer cells)
    tau_syn=5.0,      # ms
    ext_rate_hz=800.0,  # external Poisson drive per neuron (summed afferents)
    ext_weight=0.35,  # nA per external spike
    seed=42,
    params=None,
):
    """Simulate the E/I network.

    Returns a dict with spike times per neuron, population firing rate
    (Hz per neuron, 10 ms bins), mean rates, and CV of inter-spike
    intervals (a measure of firing irregularity; CV ~ 1 is Poisson-like).
    """
    p = params or LIFParams()
    rng = np.random.default_rng(seed)
    n = n_exc + n_inh
    n_steps = int(round(duration_ms / dt))
    t = np.arange(n_steps) * dt

    # Random connectivity; no self-connections.
    W = np.zeros((n, n))
    mask = rng.random((n, n)) < p_connect
    np.fill_diagonal(mask, False)
    weights = np.where(np.arange(n)[None, :] < n_exc, w_exc, w_inh)
    W[mask] = np.broadcast_to(weights, (n, n))[mask]

    V = np.full(n, p.E_L) + rng.normal(0, 1.0, n)  # slight heterogeneity
    I_syn = np.zeros(n)
    ref_counter = np.zeros(n, dtype=int)
    ref_steps = int(round(p.t_ref / dt))
    decay_m = np.exp(-dt / p.tau_m)
    decay_s = np.exp(-dt / tau_syn)

    # External Poisson input: per step, each neuron receives a Poisson
    # number of external spikes with mean rate*dt.
    ext_spikes = rng.poisson(ext_rate_hz * dt / 1000.0, size=(n_steps, n))

    spike_times = [[] for _ in range(n)]
    for step in range(n_steps):
        I_syn *= decay_s
        I_syn += ext_weight * ext_spikes[step]
        active = ref_counter == 0
        v_inf = p.E_L + p.R_m * I_syn
        V[active] = v_inf[active] + (V[active] - v_inf[active]) * decay_m
        V[~active] = p.V_reset
        ref_counter[~active] -= 1

        fired = active & (V >= p.V_th)
        if fired.any():
            for j in np.flatnonzero(fired):
                spike_times[j].append(t[step])
            # Recurrent input: columns of W are presynaptic neurons.
            I_syn += W[:, fired].sum(axis=1)
            V[fired] = p.V_reset
            ref_counter[fired] = ref_steps

    spike_times = [np.asarray(s) for s in spike_times]
    duration_s = duration_ms / 1000.0
    rates = np.array([s.size / duration_s for s in spike_times])

    # Population rate in 10 ms bins (Hz per neuron).
    bin_ms = 10.0
    bins = np.arange(0, duration_ms + bin_ms, bin_ms)
    all_spikes = np.concatenate(spike_times) if any(s.size for s in spike_times) else np.empty(0)
    counts, _ = np.histogram(all_spikes, bins=bins)
    pop_rate = counts / (n * bin_ms / 1000.0)
    pop_t = bins[:-1] + bin_ms / 2

    # CV of inter-spike intervals for neurons with enough spikes.
    cvs = []
    for s in spike_times:
        if s.size > 10:
            isi = np.diff(s)
            cvs.append(isi.std() / isi.mean())

    return {
        "t": t,
        "spike_times": spike_times,
        "n_exc": n_exc,
        "n_inh": n_inh,
        "rates_hz": rates,
        "mean_rate_exc_hz": float(rates[:n_exc].mean()),
        "mean_rate_inh_hz": float(rates[n_exc:].mean()),
        "pop_t_ms": pop_t,
        "pop_rate_hz": pop_rate,
        "mean_isi_cv": float(np.mean(cvs)) if cvs else float("nan"),
    }
