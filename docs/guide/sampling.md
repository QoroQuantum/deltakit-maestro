# Sampling and Sinter

`MaestroBackend` accepts either a Deltakit `Circuit` or a `stim.Circuit` and
offers three sampling workflows depending on whether you want immediate NumPy
arrays, repeated batch sampling, or parallel Sinter sweeps. Deltakit circuits are
converted automatically via `as_stim_circuit()` (see
{func}`~deltakit_maestro.to_stim`), so every method works identically on plain
Stim circuits.

```python
from deltakit_maestro import MaestroBackend

backend = MaestroBackend()  # Stabilizer for Pauli/T1 runs, MPS (χ=32) for coherent runs
```

| Method | Returns | Best for |
|---|---|---|
| `backend.simulate(circuit, shots=...)` | {class}`~deltakit_maestro.SimulationResult` (`measurements`, `detection_events`, `observable_flips`) | Quick one-call runs, inspecting raw measurement records, custom post-processing |
| `backend.compile_sampler(circuit, ...)` | `MaestroCompiledSampler` (plus `.task.detector_error_model`) | Drawing multiple batches, seeded runs, or decoding with your own decoder (e.g. PyMatching, BP-OSD) |
| `backend.as_sinter_task(circuit, ...)` + `backend.sinter_decoders(...)` | `sinter.Task` + decoder dict for `sinter.collect()` | Multi-worker parameter sweeps across physical error rates, distances, and rounds |

All three accept the same `noise_type` (`'pauli'`, `'coherent'`, `'full'`,
`'none'`) and noise override keywords (`p_1q`, `p_2q`, `readout_error`, `t1`,
`coherent`, `coherent_signs`). See [Simulation types](simulation_types.md) for
how Maestro chooses a simulator and [Noise](noise.md) for how noise channels are
applied.

## Measurements and detection events: `simulate`

Use `simulate()` when you want raw measurements, detection events, and logical
observable flips returned in one call:

```python
result = backend.simulate(noisy, shots=1000, seed=1)
result.measurements       # (1000, n_meas) uint8, in Stim measurement record order
result.detection_events   # (1000, n_detectors) bool
result.observable_flips   # (1000, n_observables) bool
result.metadata           # {'backend': 'MaestroBackend', 'shots': 1000, 'noise': ...}

# Switch to coherent noise or add T1 relaxation with keyword arguments:
coh_result = backend.simulate(noisy, shots=300, noise_type="coherent", seed=1)
t1_result = backend.simulate(noisy, shots=1000, t1=1e-3, seed=1)
```

Internally, `simulate()` samples the measurement record on Maestro and converts
it to detection events and observable flips using Stim's
`compile_m2d_converter()` on the executed circuit.

## A compiled sampler: `compile_sampler`

`compile_sampler()` compiles a reusable `maestro.sinter.MaestroCompiledSampler`
so you can sample as many batches as needed and access the matched Detector Error
Model (DEM):

```python
sampler = backend.compile_sampler(noisy, seed=1)
meas = sampler.sample_measurements(1000)             # (1000, n_meas) bool
dets, obs = sampler.sample_detection_events(1000)    # (1000, n_detectors), (1000, n_obs) bool
stats = sampler.sample(1000)                         # sinter.AnonTaskStats (decoded)
```

`decoder=` (default `'pymatching'`) is compiled against
`sampler.task.detector_error_model` and is only invoked when you call
`sampler.sample()`. Both `sample_detection_events()` and `sample_measurements()`
skip decoding. Pass `decoder='vacuous'` (or `decoder=None`) if you want undecoded
statistics or if the DEM is non-graphlike (for example, on qLDPC codes).

To decode detection events yourself, build your decoder from
`sampler.task.detector_error_model`:

```python
import numpy as np
import pymatching

matcher = pymatching.Matching.from_detector_error_model(sampler.task.detector_error_model)
failures = np.any(matcher.decode_batch(dets) != obs, axis=1)
print(f"logical error probability: {failures.mean():.4f}")
```

See [The decoder's detector error model](decoding.md) for how that DEM is
constructed.

## Sinter: `as_sinter_task` and `sinter_decoders`

For multi-process sweeps across physical noise rates or code distances, package
each circuit with `as_sinter_task()` and pass `sinter_decoders()` to
`sinter.collect()`:

```python
import sinter

stats = sinter.collect(
    num_workers=4,
    tasks=[
        backend.as_sinter_task(noisy, json_metadata={"p": 0.01, "mode": "pauli"}),
        backend.as_sinter_task(
            noisy, noise_type="coherent", json_metadata={"p": 0.01, "mode": "coherent"}
        ),
    ],
    custom_decoders=backend.sinter_decoders(decoder="pymatching"),
    max_shots=10_000,
)
```

`as_sinter_task()` returns a `sinter.Task` containing:

- the `stim.Circuit` Maestro will execute,
- the matched `detector_error_model`,
- `decoder='maestro'` ({data}`~deltakit_maestro.SINTER_DECODER`), and
- your `json_metadata` merged with a `'noise'` entry describing any
  `maestro.NoiseModel` layers so each worker process can reconstruct them.

`sinter_decoders()` maps `'maestro'` to a `sinter.Sampler` that compiles a
Maestro sampler inside each worker and decodes shots with the `decoder=` you
specify. Note that under `sinter.collect`, Python-side decoding often dominates
wall-clock time for fast Pauli runs (see [Performance](performance.md)).

## Seeds

Pass an integer `seed=` to `simulate(..., seed=...)` or
`compile_sampler(..., seed=...)` for deterministic, reproducible runs.

Seeded `sinter.collect` is not supported by `maestro.sinter`, and passing `seed=`
to `MaestroBackend(seed=...)` raises `ValueError` immediately—otherwise every
Sinter worker process would initialize with the same seed and draw identical
shots.

## Shot order

Returned shots are shuffled into random order, so taking any prefix or slice of a
batch yields a statistically fair sample, and every shot uses an independent
noise realisation.
