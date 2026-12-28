#!/usr/bin/env python3
"""Run all LIF experiments, verify numerically, save figures + summary.

Experiments
-----------
1. Single neuron under step currents (sub- and supra-threshold).
2. Firing-rate vs input-current (f-I) curve: simulation vs the exact
   analytical LIF formula (the numerical verification).
3. Noisy input: Gaussian current noise and Poisson spike-train input.
4. Parameter sweep: membrane time constant and threshold.
5. 100-neuron excitatory/inhibitory network: raster + population rate.

Outputs: results/*.svg (and .png), results/summary.json
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import (
    LIFParams,
    analytical_firing_rate,
    poisson_spike_train,
    simulate_lif,
    simulate_network,
    synaptic_current,
)

RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(exist_ok=True)
DT = 0.1  # ms
SEED = 42


def save(fig, name):
    fig.tight_layout()
    fig.savefig(RESULTS / f"{name}.svg")
    fig.savefig(RESULTS / f"{name}.png", dpi=150)
    plt.close(fig)
    print(f"  saved results/{name}.svg (+png)")


def sanity_checks(p):
    """Unit sanity checks: fail loudly if the model is wrong."""
    # 1. No input -> stays at rest, never fires.
    _, V, spikes = simulate_lif(np.zeros(1000), dt=DT, params=p)
    assert spikes.size == 0 and np.allclose(V, p.E_L), "rest state failed"

    # 2. Sub-threshold current (below rheobase) -> no spikes, V -> V_inf.
    I_sub = 0.8 * p.rheobase
    _, V, spikes = simulate_lif(np.full(5000, I_sub), dt=DT, params=p)
    assert spikes.size == 0, "sub-threshold current fired"
    assert abs(V[-1] - (p.E_L + p.R_m * I_sub)) < 0.01, "steady state wrong"

    # 3. Strong current -> regular firing, ISI never below refractory.
    _, _, spikes = simulate_lif(np.full(20000, 3.0), dt=DT, params=p)
    assert spikes.size > 50, "strong current did not fire"
    assert np.diff(spikes).min() >= p.t_ref - 1e-9, "refractory violated"

    # 4. Analytical rate: zero at/below rheobase, increasing above it.
    rates = analytical_firing_rate(np.array([0.0, p.rheobase, 2.0, 3.0, 5.0]), p)
    assert rates[0] == 0 and rates[1] == 0 and np.all(np.diff(rates[1:]) > 0)

    # 5. Poisson train: mean rate and ISI CV ~ 1.
    rng = np.random.default_rng(SEED)
    train = poisson_spike_train(50.0, 100_000.0, rng=rng)
    isi = np.diff(train)
    assert abs(train.size / 100.0 - 50.0) < 3.0, "Poisson rate wrong"
    assert abs(isi.std() / isi.mean() - 1.0) < 0.1, "Poisson CV wrong"

    print("Sanity checks: all passed")


def experiment_step_currents(p):
    duration = 600.0
    t = np.arange(0, duration, DT)
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(8, 6))
    summary = {}
    for ax, I_amp in zip(axes, [1.0, 2.0, 3.0]):
        I = np.where((t >= 100) & (t < 500), I_amp, 0.0)
        _, V, spikes = simulate_lif(I, dt=DT, params=p)
        ax.plot(t, V, lw=0.9)
        ax.axhline(p.V_th, color="r", ls="--", lw=0.8, label="threshold")
        ax.set_ylabel("V (mV)")
        ax.set_title(f"I = {I_amp:.1f} nA  ({spikes.size} spikes)", fontsize=10)
        ax.set_ylim(-75, 40)
        summary[f"I_{I_amp}_nA_spikes"] = int(spikes.size)
    axes[0].legend(loc="lower right", fontsize=8)
    axes[-1].set_xlabel("Time (ms)")
    fig.suptitle("Single LIF neuron under step currents (rheobase = 1.5 nA)")
    save(fig, "step_currents")
    return summary


def experiment_fi_curve(p):
    currents = np.linspace(0, 5, 51)
    duration = 5000.0  # 5 s per current for a stable rate estimate
    sim_rates = []
    for I_amp in currents:
        _, _, spikes = simulate_lif(
            np.full(int(duration / DT), I_amp), dt=DT, params=p
        )
        # Discard the first 500 ms transient before estimating the rate.
        steady = spikes[spikes >= 500.0]
        sim_rates.append(steady.size / ((duration - 500.0) / 1000.0))
    sim_rates = np.array(sim_rates)
    ana_rates = analytical_firing_rate(currents, p)

    # Agreement where the neuron actually fires.
    active = ana_rates > 0
    abs_err = np.abs(sim_rates[active] - ana_rates[active])
    rel_err = abs_err / ana_rates[active]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(currents, ana_rates, lw=2, label="Analytical f-I curve")
    ax.plot(currents, sim_rates, "o", ms=4, label="Simulated (5 s per point)")
    ax.axvline(p.rheobase, color="grey", ls="--", lw=0.9)
    ax.annotate(f"rheobase {p.rheobase:.1f} nA",
                (p.rheobase + 0.08, 5), fontsize=9, color="grey")
    ax.set_xlabel("Input current I (nA)")
    ax.set_ylabel("Firing rate (Hz)")
    ax.set_title("f-I curve: simulation vs analytical LIF formula")
    ax.legend()
    ax.grid(alpha=0.3)
    save(fig, "fi_curve")

    return {
        "rheobase_nA": p.rheobase,
        "fi_max_abs_error_Hz": float(abs_err.max()),
        "fi_mean_abs_error_Hz": float(abs_err.mean()),
        "fi_max_rel_error_pct": float(100 * rel_err.max()),
        "rate_at_2nA_Hz": float(analytical_firing_rate(2.0, p)),
        "rate_at_3nA_Hz": float(analytical_firing_rate(3.0, p)),
        "rate_at_5nA_Hz": float(analytical_firing_rate(5.0, p)),
    }


def experiment_noisy_input(p):
    rng = np.random.default_rng(SEED)
    duration = 1000.0
    t = np.arange(0, duration, DT)

    # Gaussian (Ornstein-Uhlenbeck) current noise around a mean drive.
    tau_noise, sigma = 5.0, 0.8
    noise = np.zeros_like(t)
    for i in range(1, t.size):
        noise[i] = noise[i - 1] * np.exp(-DT / tau_noise) + sigma * np.sqrt(
            1 - np.exp(-2 * DT / tau_noise)
        ) * rng.standard_normal()
    I_noise = 1.6 + noise  # mean just above rheobase
    _, V_noise, spikes_noise = simulate_lif(I_noise, dt=DT, params=p)

    # Poisson spike-train input through an exponential synapse.
    pre = poisson_spike_train(800.0, duration, rng=rng)  # summed afferents
    I_pois = synaptic_current(pre, t, weight=0.35, tau_syn=5.0)
    _, V_pois, spikes_pois = simulate_lif(I_pois, dt=DT, params=p)

    fig, axes = plt.subplots(2, 2, sharex=True, figsize=(9, 6),
                             gridspec_kw={"width_ratios": [3, 1]})
    axes[0, 0].plot(t, I_noise, lw=0.7)
    axes[0, 0].set_ylabel("I (nA)")
    axes[0, 0].set_title(f"Gaussian noise current -> {spikes_noise.size} spikes/s")
    axes[1, 0].plot(t, V_noise, lw=0.8)
    axes[1, 0].axhline(p.V_th, color="r", ls="--", lw=0.8)
    axes[1, 0].set_ylabel("V (mV)")
    axes[1, 0].set_xlabel("Time (ms)")
    axes[1, 0].set_ylim(-75, 40)
    if spikes_noise.size > 2:
        axes[0, 1].hist(np.diff(spikes_noise), bins=20)
    axes[0, 1].set_title("ISI histogram (noise)", fontsize=10)
    axes[0, 1].set_xlabel("ISI (ms)")

    fig2, axes2 = plt.subplots(2, 1, sharex=True, figsize=(9, 5))
    axes2[0].plot(t, I_pois, lw=0.7)
    axes2[0].set_ylabel("I_syn (nA)")
    axes2[0].set_title(
        f"Poisson input (800 Hz afferents) -> {spikes_pois.size} spikes/s")
    axes2[1].plot(t, V_pois, lw=0.8)
    axes2[1].axhline(p.V_th, color="r", ls="--", lw=0.8)
    axes2[1].set_ylabel("V (mV)")
    axes2[1].set_xlabel("Time (ms)")
    axes2[1].set_ylim(-75, 40)

    save(fig, "noisy_input")
    save(fig2, "poisson_input")

    def isi_cv(spikes):
        if spikes.size < 3:
            return float("nan")
        isi = np.diff(spikes)
        return float(isi.std() / isi.mean())

    return {
        "noise_input_rate_Hz": float(spikes_noise.size),
        "noise_input_isi_cv": isi_cv(spikes_noise),
        "poisson_input_rate_Hz": float(spikes_pois.size),
        "poisson_input_isi_cv": isi_cv(spikes_pois),
    }


def experiment_parameter_sweep(p):
    currents = np.linspace(0, 5, 201)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    for tau in [5.0, 10.0, 20.0, 40.0]:
        q = LIFParams(tau_m=tau)
        axes[0].plot(currents, analytical_firing_rate(currents, q),
                     label=f"tau_m = {tau:.0f} ms")
    axes[0].set_xlabel("Input current I (nA)")
    axes[0].set_ylabel("Firing rate (Hz)")
    axes[0].set_title("Effect of membrane time constant")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    for v_th in [-55.0, -50.0, -45.0, -40.0]:
        q = LIFParams(V_th=v_th)
        axes[1].plot(currents, analytical_firing_rate(currents, q),
                     label=f"V_th = {v_th:.0f} mV (rheobase {q.rheobase:.1f} nA)")
    axes[1].set_xlabel("Input current I (nA)")
    axes[1].set_title("Effect of spike threshold")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    save(fig, "parameter_sweep")

    return {
        "rate_3nA_tau5_Hz": float(analytical_firing_rate(3.0, LIFParams(tau_m=5))),
        "rate_3nA_tau20_Hz": float(analytical_firing_rate(3.0, LIFParams(tau_m=20))),
        "rate_3nA_tau40_Hz": float(analytical_firing_rate(3.0, LIFParams(tau_m=40))),
        "rheobase_Vth_minus55_nA": LIFParams(V_th=-55).rheobase,
        "rheobase_Vth_minus40_nA": LIFParams(V_th=-40).rheobase,
    }


def experiment_network(p):
    net = simulate_network(seed=SEED, params=p)
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(9, 6),
                             gridspec_kw={"height_ratios": [3, 1]})
    for j, spikes in enumerate(net["spike_times"]):
        colour = "tab:blue" if j < net["n_exc"] else "tab:red"
        axes[0].plot(spikes, np.full(spikes.size, j), ".", ms=2, color=colour)
    axes[0].axhline(net["n_exc"] - 0.5, color="grey", ls="--", lw=0.8)
    axes[0].set_ylabel("Neuron index")
    axes[0].set_title(
        "100-neuron E/I network raster (blue = excitatory, red = inhibitory)")
    axes[1].plot(net["pop_t_ms"], net["pop_rate_hz"], lw=0.9)
    axes[1].set_ylabel("Pop. rate (Hz/neuron)")
    axes[1].set_xlabel("Time (ms)")
    save(fig, "network_raster")

    return {
        "network_mean_rate_exc_Hz": net["mean_rate_exc_hz"],
        "network_mean_rate_inh_Hz": net["mean_rate_inh_hz"],
        "network_mean_isi_cv": net["mean_isi_cv"],
        "network_pop_rate_mean_Hz": float(net["pop_rate_hz"].mean()),
        "network_pop_rate_std_Hz": float(net["pop_rate_hz"].std()),
    }


def main():
    p = LIFParams()
    print(f"LIF params: {p}")
    print(f"Rheobase: {p.rheobase:.2f} nA")
    sanity_checks(p)

    summary = {"params": vars(p)}
    print("Experiment 1: step currents")
    summary.update(experiment_step_currents(p))
    print("Experiment 2: f-I curve vs analytical")
    summary.update(experiment_fi_curve(p))
    print("Experiment 3: noisy / Poisson input")
    summary.update(experiment_noisy_input(p))
    print("Experiment 4: parameter sweep")
    summary.update(experiment_parameter_sweep(p))
    print("Experiment 5: E/I network")
    summary.update(experiment_network(p))

    with open(RESULTS / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSummary:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
