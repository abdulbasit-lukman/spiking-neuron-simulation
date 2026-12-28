# Defence notes — LIF spiking-neuron simulation

Plain-language explanations so I can defend every part of this project.

## The one-sentence version
I simulated the standard mathematical model of a neuron — a leaky
integrator that spikes when its membrane potential crosses a threshold —
verified the simulation against the exact analytical firing-rate
formula (agreement within ~1%), and showed that a small
excitatory/inhibitory network of these neurons produces the irregular,
asynchronous activity seen in real cortex.

## Key ideas, in plain language

**Leaky integrate-and-fire.** Think of the membrane as a bucket with a
hole in it. Input current pours water in (charges the membrane up from
-65 mV), the leak drains it back toward rest, and when the level hits
the threshold (-50 mV) the neuron "spikes", the bucket empties to the
reset value, and it cannot spike again for 2 ms (refractory period).
The membrane time constant tau_m = 20 ms says how fast the bucket
fills and drains: bigger tau = slower, more memory of past input.

**Rheobase.** The minimum steady current that ever makes it fire:
(threshold - rest) / resistance = 15 mV / 10 MOhm = 1.5 nA. Below that,
the membrane settles below threshold and stays silent — my 1 nA step
shows exactly that.

**f-I curve.** Plot firing rate against input current. It is zero until
rheobase, jumps up, then rises with a saturating shape because the
refractory period limits how fast it can possibly fire (max 500 Hz
here). Crucially, this curve has an exact formula, derived from how
long the membrane takes to charge from reset to threshold. My
simulated points match the formula to within 0.98 Hz (under 1%
relative error) — that is the proof the code is correct, not just
plausible-looking. The small residual is because counting spikes over
4.5 seconds quantises the rate.

**Why exact exponential integration?** Instead of Euler steps
(V += dt * slope), which can go unstable, I use the closed-form update
for constant input over each 0.1 ms step. It is exact for
piecewise-constant current, so the only approximation is treating the
input as constant within each step.

**Regular vs irregular firing.** Constant current → perfectly regular
spikes (a clock). Real cortical neurons fire irregularly. Adding
Gaussian noise or Poisson spike-train input reproduces that: ISI
coefficient of variation (std/mean of gaps between spikes) was 0.60
with noise and 0.76 with Poisson input, versus 0 for constant current
and 1.0 for a pure Poisson process. With Poisson input the *mean*
current was below rheobase, yet the neuron still fired 4 times a
second — spikes caused by random surges. That is called
fluctuation-driven firing and is thought to be how cortex operates.

**Parameter sweep.** Shorter tau_m = faster charging = much higher
rates (183 vs 34 Hz at 3 nA for tau 5 vs 40 ms). Higher threshold =
more current needed (rheobase 1.0 → 2.5 nA) and lower rates. These are
the two main knobs controlling a neuron's gain and sensitivity.

**E/I network.** 80 excitatory + 20 inhibitory neurons (the cortical
ratio), each connected to 10% of the others at random, plus external
Poisson drive. Excitation alone would explode into synchronised
seizure-like activity; inhibition alone would silence it. Balanced
together, the network sustains irregular asynchronous firing
(~16 Hz mean, ISI CV 0.54, no lockstep in the raster). That balanced
regime is a central concept in computational neuroscience.

## Likely questions and answers

- *Why not Hodgkin-Huxley?* It models ion channels in detail but is
  slower and harder to analyse; LIF captures the input-output behaviour
  (integration, threshold, refractoriness) that matters for network
  dynamics and is the standard first model in the field.
- *How do you know the simulation is right?* Three ways: sanity checks
  in code (rest state, sub-threshold silence, refractory respected),
  the analytical f-I comparison (~1% agreement), and Poisson input
  statistics matching theory (rate and CV ≈ 1).
- *What are the units?* mV, ms, nA, MOhm — chosen so R*I comes out in
  mV directly. Parameters are typical cortical values from textbooks
  (e.g. Dayan & Abbott; Gerstner et al.).
- *Limitations?* No spike shape, adaptation, dendrites, conductance
  synapses or plasticity; small homogeneous network; parameters not
  fitted to data. It is a model for understanding, not a digital twin.
- *How does this connect to your EEG projects / CaMinA?* EEG is the
  summed activity of populations of neurons like these. Understanding
  single-neuron and network dynamics is the theory underneath the data
  analysis — exactly the computational-neuroscience foundation CaMinA
  teaches.
