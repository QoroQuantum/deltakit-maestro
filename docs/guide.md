# Guide

This guide explains how `deltakit-maestro` executes Deltakit and Stim QEC
circuits on Qoro's Maestro simulator, translates circuit noise into hardware
noise models and decoder priors, and scales across simulation backends. For
step-by-step runnable walkthroughs, see [Examples](examples/index.md); for every
class and function signature, see the [API reference](api.rst).

## Getting started & core workflow

- **[When to use Maestro](guide/when_to_use.md)** — Which QEC problems benefit
  from Maestro (coherent errors, `T1` decay, hardware-calibrated noise) and when
  Stim or another simulator is a better fit.
- **[Sampling and Sinter](guide/sampling.md)** — Choosing between `simulate()`,
  `compile_sampler()`, and multi-worker `sinter.collect` sweeps, plus seeding and
  decoding.
- **[Simulation types](guide/simulation_types.md)** — How `MaestroBackend`
  automatically selects `Stabilizer` or `MatrixProductState`, and when to pick
  `Statevector`, `ExtendedStabilizer`, or GPU execution manually.

## Noise models & decoding

- **[Noise](guide/noise.md)** — How the four `noise_type` modes (`'pauli'`,
  `'coherent'`, `'full'`, `'none'`) and keyword overrides interact with a
  circuit's existing Stim noise.
- **[The decoder's detector error model](guide/decoding.md)** — How
  `twirled_circuit()` generates a matched Detector Error Model (DEM) for
  graphlike (PyMatching) and non-graphlike (BP-OSD) decoders.
- **[Coherent noise](guide/coherent_noise.md)** — What unitary gate
  over-rotations simulate, how to isolate coherence against a Pauli twirl, and
  how default rates compare to Deltakit's `SI1000Noise`.

## Accuracy, scaling & compatibility

- **[Bond dimension](guide/bond_dimension.md)** — Two-step verification (`noise_type='none'`
  and convergence sweeps) to ensure MPS truncation never masquerades as coherent
  noise, plus which code families fit practical MPS bond dimensions.
- **[Performance](guide/performance.md)** — Throughput across Pauli frames,
  shot-by-shot `T1` decay, and MPS coherent runs, plus multi-process CPU scaling.
- **[Supported circuits and gotchas](guide/supported.md)** — Supported code
  families, unsupported Stim instructions, import-order pitfalls, and version
  compatibility.

## Beyond Maestro's own noise models

- **[Qiskit export and read-back](guide/qiskit.md)** — Handing a circuit to a
  device simulator or to hardware with `to_qiskit()`, choosing its schedule with
  `barriers`, and reading the counts back into detection events with
  `result_from_counts()`.

```{toctree}
:hidden:

guide/when_to_use
guide/sampling
guide/simulation_types
guide/noise
guide/decoding
guide/coherent_noise
guide/bond_dimension
guide/performance
guide/supported
guide/qiskit
```
