# Spiking Neuron Simulation: Leaky Integrate-and-Fire Model

A from-scratch Python simulation of the leaky integrate-and-fire (LIF)
neuron — the workhorse model of computational neuroscience — built with
pure NumPy and Matplotlib. It covers a single neuron under step, noisy
and Poisson spike-train input, the firing-rate vs input-current (f-I)
curve verified against the exact analytical formula, a parameter sweep,
and a 100-neuron excitatory/inhibitory network.

Part of a machine-learning / computational-neuroscience portfolio
alongside EEG motor-imagery classification and epileptic-seizure EEG
classification.

## Question

How does a single neuron turn input current into spikes, how does its
firing rate depend on input strength and on its own biophysical
parameters, and what activity emerges when excitatory and inhibitory
neurons are connected into a small network?

## The model

Membrane potential `V` (mV) follows

```
tau_m * dV/dt = -(V - E_L) + R_m * I(t)
```

- `tau_m = 20 ms` membrane time constant
- `R_m = 10 MOhm` membrane resistance (so `R_m * I` is in mV for `I` in nA)
- `E_L = -65 mV` resting potential
- `V_th = -50 mV` spike threshold: when `V` reaches it, the neuron spikes
- `V_reset = -65 mV` reset potential after a spike
- `t_ref = 2 ms` absolute refractory period

Integration uses the exact exponential update for piecewise-constant
input, `V(t+dt) = V_inf + (V(t) - V_inf) * exp(-dt/tau_m)` with
`V_inf = E_L + R_m*I`, which is numerically stable at any time step
(here `dt = 0.1 ms`).

The **rheobase** — the smallest constant current that makes the neuron
fire — is `(V_th - E_L) / R_m = 1.5 nA`.

## Methods

1. **Step currents** (1, 2, 3 nA) applied to a single neuron.
2. **f-I curve**: simulated firing rate for 51 currents from 0–5 nA
   (5 s each, first 500 ms discarded), compared with the analytical
   steady-state rate
   `f = 1 / [ t_ref + tau_m * ln( (R_m*I + E_L - V_reset) / (R_m*I + E_L - V_th) ) ]`.
3. **Noisy input**: Ornstein-Uhlenbeck Gaussian current noise
   (mean 1.6 nA) and a Poisson spike train (800 Hz summed afferents)
   through an exponential synapse (`tau_syn = 5 ms`).
4. **Parameter sweep**: f-I curves for `tau_m` in {5, 10, 20, 40} ms and
   `V_th` in {-55, -50, -45, -40} mV.
5. **E/I network**: 100 neurons (80 excitatory, 20 inhibitory), 10%
   random connectivity, current-based synapses, external Poisson drive;
   raster plot, population rate, and inter-spike-interval (ISI)
   coefficient of variation (CV).

Built-in sanity checks assert: no firing at rest or below rheobase,
correct steady-state potential, refractory period never violated,
analytical rate zero at/below rheobase and increasing above it, and
Poisson trains with the right rate and ISI CV ≈ 1.

## Results

### Step currents
1 nA (below rheobase): **0 spikes** — the membrane settles below
threshold. 2 nA: **13 spikes** in the 400 ms step. 3 nA: **25 spikes**.
Stronger current charges the membrane to threshold faster, so the
neuron fires more often.

![Step currents](results/step_currents.svg)

### f-I curve: simulation vs analytical formula
The simulated rates sit on the analytical curve: **maximum absolute
error 0.98 Hz, mean 0.32 Hz, maximum relative error 0.95%** across all
supra-threshold currents (the residual is spike-count quantisation over
a finite 4.5 s window). Firing starts exactly at the 1.5 nA rheobase
and rises with a saturating shape: 33.6 Hz at 2 nA, 63.0 Hz at 3 nA,
109.5 Hz at 5 nA. The refractory period caps the maximum rate at
1/t_ref = 500 Hz.

![f-I curve](results/fi_curve.svg)

### Noisy and Poisson input
With Gaussian noise around a mean just above rheobase the neuron fired
**17 spikes/s** with ISI CV **0.60** — irregular, unlike the perfectly
regular firing under constant current. Driven only by Poisson afferents
(mean current below rheobase) it fired **4 spikes/s** with CV **0.76**:
fluctuation-driven firing, where spikes are triggered by random input
surges rather than the mean drive. This irregularity is a hallmark of
real cortical neurons.

![Noisy input](results/noisy_input.svg)
![Poisson input](results/poisson_input.svg)

### Parameter sweep
Shorter membrane time constant → much faster firing at the same current
(at 3 nA: **183 Hz** for tau_m = 5 ms, **63 Hz** for 20 ms, **34 Hz**
for 40 ms), because the membrane charges to threshold sooner. Higher
threshold → higher rheobase (1.0 nA at V_th = -55 mV, 2.5 nA at
-40 mV) and lower rates everywhere.

![Parameter sweep](results/parameter_sweep.svg)

### Excitatory/inhibitory network
The 100-neuron network settled into asynchronous, irregular activity:
mean rate **16.6 Hz** (excitatory) and **14.2 Hz** (inhibitory),
population rate 16.1 ± 6.8 Hz per neuron, mean ISI CV **0.54**. No
neuron fires in lockstep; inhibition balances excitation so activity
neither dies out nor explodes — the balanced regime thought to underlie
cortical dynamics.

![Network raster](results/network_raster.svg)

Full numbers: [`results/summary.json`](results/summary.json).

## Limitations

- LIF is a deliberate simplification: no spike shape, no ion channels,
  no adaptation, no dendrites. Models like Izhikevich or Hodgkin-Huxley
  capture richer firing patterns at higher cost.
- Synapses are current-based with a single exponential decay; real
  synapses are conductance-based with rise times and short-term
  plasticity.
- The network is small (100 neurons), homogeneous, and randomly wired;
  rates (~16 Hz) are higher than typical cortical averages because of
  the strong external drive chosen to keep it active.
- Parameters are textbook-typical values, not fitted to recorded data.

## How to reproduce

```bash
pip install -r requirements.txt
python run_simulation.py
```

This runs the sanity checks and all five experiments, regenerating the
figures in `results/` (SVG + PNG) and `results/summary.json`. Random
seed is fixed (42), so results are reproducible. Runtime is a few
seconds.

## What I learned

- A neuron is, to first approximation, a leaky integrator: input
  charges the membrane, leak pulls it back to rest, and a spike is a
  threshold-crossing event followed by reset and refractoriness.
- The f-I curve has an exact analytical form, and checking a simulation
  against theory is the fastest way to catch modelling bugs — agreement
  within ~1% here validates the integrator, reset and refractory logic.
- Constant input gives clock-like regular firing, but noisy/Poisson
  input gives irregular firing (CV 0.6–0.8) like real cortex; much of
  neural variability comes from input fluctuations, not the neuron.
- Excitation/inhibition balance lets a recurrent network sustain
  irregular activity without synchronising or exploding — a core idea
  in computational neuroscience and a bridge to analysing real neural
  data (EEG) in my other projects.
