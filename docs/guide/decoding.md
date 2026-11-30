# The decoder's detector error model

A `stim.DetectorErrorModel` (DEM) lists independent fault mechanisms, their
probabilities, and which detectors and logical observables each fault flips—the
error prior consumed by QEC decoders such as PyMatching and BP-OSD.

Every task created by `MaestroBackend` carries a matched DEM—accessible via
`sampler.task.detector_error_model` on `compile_sampler()` or
`as_sinter_task(...).detector_error_model`—that reflects the exact noise strength
Maestro simulates, including keyword overrides, coherent rotations, and `T1`
decay.

## The Pauli twirl of what is simulated

Because standard QEC decoders take a stochastic Pauli error graph as input, the
DEM is computed from `backend.twirled_circuit(...)`—the executed circuit plus the
exact Pauli twirl of each active `maestro.NoiseModel` layer inserted after every
unitary gate:

| Simulated `NoiseModel` layer | Pauli twirl inserted for the DEM |
|---|---|
| `p_1q`, `p_2q` gate depolarizing | Exact `DEPOLARIZE1(p_1q)`, `DEPOLARIZE2(p_2q)` |
| Coherent over-rotation (`coherent`) | Exact single-gate twirl `DEPOLARIZE1(coherent)` |
| `T1` decay γ under amplitude damping (`DensityMatrix`, `MatrixProductOperator`, or QCSim / Qiskit Aer `Statevector` and `MatrixProductState`) | `PAULI_CHANNEL_1(γ/4, γ/4, (1-√(1-γ))²/4)` (`T2 = 2·T1` dephasing) |
| `T1` decay γ under probabilistic reset (`Stabilizer` and all other simulation types / engines) | `PAULI_CHANNEL_1(γ/4, γ/4, γ/4)` (`T2 = T1`, dephases roughly twice as fast as amplitude damping) |
| `readout_error` override | Composed onto each measurement's existing flip probability (`p_own + p_ro - 2·p_own·p_ro`) |

For `noise_type='pauli'` without overrides, the DEM is simply the input circuit's
own DEM. For `noise_type='none'` (noiseless simulation), the task retains the
input circuit's original DEM so decoders still have valid edge weights if called.

## Using `twirled_circuit` as a baseline

Calling `backend.twirled_circuit(noisy, ...)` returns that Pauli-twirled
`stim.Circuit` directly. Sampling it with the default `noise_type='pauli'` runs
fast Pauli frames and provides the exact Pauli-twirled baseline for isolating
non-Pauli effects:

```python
coherent = backend.compile_sampler(noisy, noise_type="coherent", seed=1)
twirl = backend.compile_sampler(backend.twirled_circuit(noisy, noise_type="coherent"), seed=1)
```

Both samplers produce identical `task.detector_error_model`s, so any difference
in detection-event rates or decoded logical error probabilities between `coherent`
and `twirl` comes purely from multi-gate coherent interference (see
[Coherent noise](coherent_noise.md)).

## Decoding with your own decoder

Always construct external decoders from `sampler.task.detector_error_model`:

```python
import pymatching

sampler = backend.compile_sampler(noisy)
matcher = pymatching.Matching.from_detector_error_model(sampler.task.detector_error_model)
```

:::{warning} Don't mix separate Deltakit Stim conversions
Do not decode Maestro's detection events using a decoder built via Deltakit's
`PyMatchingDecoder.construct_decoder_and_stim_circuit()`. That helper orders
gates and detectors differently from `circuit.as_stim_circuit()`, so its detector
indices will not match the shots returned by Maestro.
:::

:::{note} DEMs for custom per-qubit `maestro.NoiseModel`s
{func}`~deltakit_maestro.pauli_twirl_circuit` builds uniform-rate DEMs matching
`MaestroBackend`'s layers. When you run a heterogeneous per-qubit or per-coupler
`maestro.NoiseModel` via `MaestroCompiledSampler` (see
[Custom Maestro noise model](../examples/custom_noise_model.md)), passing the
uniform baseline circuit's DEM models an uncalibrated decoder; if you want a
device-calibrated decoder instead, construct the matching per-qubit Pauli-twirled
`stim.Circuit` and compute `detector_error_model()` from it.
:::

## Codes whose errors aren't graphlike

By default, `as_sinter_task()` calls `detector_error_model(decompose_errors=True)`
so matching decoders like PyMatching receive graphlike (at most two-detector)
fault edges. High-rate qLDPC codes—such as Deltakit's `BivariateBicycleCode`—have
faults that flip three or more detectors without graphlike decompositions. When
`decompose_errors=True` raises `ValueError`, `MaestroBackend` automatically falls
back to the undecomposed `detector_error_model()`.

To decode non-graphlike codes:

- Pass `decoder=None` to `compile_sampler()` and decode the detection events
  with a general linear/hypergraph decoder such as `ldpc.BpOsdDecoder`, as shown
  in [Every Deltakit code family](../examples/deltakit_codes.md); or
- Wrap your decoder in a `sinter.Decoder` subclass implementing
  `compile_decoder_for_dem` and pass it to `sinter_decoders(decoder=...)` (see
  `benchmarks/common.py` for BP-OSD and BP-LSD examples).
