"""Leaky integrate-and-fire spiking-neuron simulation package."""

from .lif import (
    LIFParams,
    analytical_firing_rate,
    poisson_spike_train,
    simulate_lif,
    synaptic_current,
)
from .network import simulate_network

__all__ = [
    "LIFParams",
    "analytical_firing_rate",
    "poisson_spike_train",
    "simulate_lif",
    "simulate_network",
    "synaptic_current",
]
