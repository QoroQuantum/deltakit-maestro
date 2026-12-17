# deltakit-maestro

[![PyPI](https://img.shields.io/pypi/v/deltakit-maestro)](https://pypi.org/project/deltakit-maestro/)
[![Python](https://img.shields.io/pypi/pyversions/deltakit-maestro)](https://pypi.org/project/deltakit-maestro/)
[![Tests](https://github.com/QoroQuantum/deltakit-maestro/actions/workflows/tests.yml/badge.svg)](https://github.com/QoroQuantum/deltakit-maestro/actions/workflows/tests.yml)
[![Docs](https://github.com/QoroQuantum/deltakit-maestro/actions/workflows/docs.yml/badge.svg)](https://qoroquantum.github.io/deltakit-maestro/)

<!-- The documentation's home page (docs/index.md) shows the README from here to "end-docs". -->
<!-- start-docs -->

**deltakit-maestro** connects [Riverlane Deltakit](https://deltakit.riverlane.com/)
quantum error correction (QEC) circuits—as well as plain `stim.Circuit` objects—to
Qoro's [Maestro](https://qoroquantum.github.io/maestro/) quantum simulator. It lets
you run QEC memory experiments under realistic **non-Clifford and non-Pauli noise**
that Clifford simulators such as Stim cannot execute directly, including coherent gate
over-rotations, `T1` relaxation, per-qubit hardware calibration, and ZZ crosstalk.

For every simulation, `MaestroBackend` automatically builds a **Detector Error Model
(DEM)** from the exact **Pauli twirl** of the simulated noise. Because both the
physical non-Pauli simulation and its Pauli-twirled baseline can be decoded with the
same DEM, you can directly measure what the Pauli approximation misses:

- On the rotated `d=3` surface code, coherent over-rotations produce **17–40% more
  logical errors** than their Pauli twirl.
- On repetition codes, the gap grows with code distance—reaching **45% more logical
  errors** at `d=15`—because the Pauli twirl overstates the error-suppression factor.
- A stronger twirl doesn't fix it: fitted to fire as many detection events as the
  coherent noise, it overestimates the logical errors instead, by **58% at `d=15`**.
  No single-rate Pauli twirl matches both the detection-event rate and the logical
  error scaling (`Λ`) as the code grows (see
  [Benchmarks](https://qoroquantum.github.io/deltakit-maestro/benchmarks/coherent.html)).

## When to use it

- **Measure what the Pauli twirl misses:** simulate physical coherent or relaxation
  noise alongside its exact Pauli twirl and decode both with the same DEM.
- **Coherent gate over-rotations:** simulated on Maestro's matrix product state (MPS)
  or statevector engines—practical for the rotated `d=3` surface code and repetition
  codes up to 101 qubits.
- **Small coherent errors on larger codes:** when coherent errors are weaker than
  stochastic Pauli noise, Maestro's extended stabilizer runs surface codes up to `d=7`
  (97 qubits) and the `[[72,12,6]]` bivariate bicycle qLDPC code (144 qubits).
- **`T1` relaxation at scale:** `T1` decay toward `|0⟩` is not a Pauli channel; Maestro's
  stabilizer simulator runs it shot by shot on codes with hundreds of qubits (tested up
  to 288 qubits).
- **Hardware-shaped noise models:** configure per-qubit and per-coupler error rates,
  asymmetric readout errors, directed over-rotations, and ZZ crosstalk via
  `maestro.NoiseModel`.
- **Noise from a device simulator or hardware:** `to_qiskit` exports the noiseless
  circuit to Qiskit with its measurements in Stim's record order, and
  `result_from_counts` reads the counts back into detection events and observable
  flips (needs `pip install "deltakit-maestro[qiskit]"`; see the
  [API reference](https://qoroquantum.github.io/deltakit-maestro/api.html#qiskit-export-and-read-back)).

For pure Pauli noise at scale, Stim samples faster on x86 and produces identical logical
error rates. Because `deltakit-maestro` also samples Pauli noise on Pauli frames, you
can keep a single pipeline across Pauli and non-Pauli experiments. See
[When to use Maestro](https://qoroquantum.github.io/deltakit-maestro/guide/when_to_use.html).

## How it works

`MaestroBackend` is a lightweight adapter built on `maestro.sinter`. You pass in a
Deltakit `Circuit` (converted via `as_stim_circuit()`) or a `stim.Circuit`, and the
backend splits the work into three parts:

| Component | Role |
|---|---|
| **Circuit executed by Maestro** | Runs in-circuit Stim Pauli channels, idle/reset noise, and `M(p)` readout flips directly (stripping gate noise only when replaced by coherent noise or rate overrides). |
| **`maestro.NoiseModel` layers** | Supplies non-Pauli hardware channels (`coherent` over-rotations, `t1` decay) or overridden gate/readout error rates. |
| **Pauli-twirled DEM** | Written back into a Stim circuit to generate the matching `stim.DetectorErrorModel` for PyMatching, BP-OSD, or Sinter decoders. |

Results come back as NumPy arrays (`simulate`), a reusable sampler (`compile_sampler`),
or multi-worker `sinter.collect` statistics (`as_sinter_task`).

By default (`simulation_type=None`), `MaestroBackend` chooses the fastest Maestro
simulator capable of running the requested noise:

| Noise configuration | Maestro simulation type |
|---|---|
| `'pauli'` (including rate overrides) or `'none'` | `Stabilizer` (fast Pauli-frame sampling) |
| Any run with `t1=` and no coherent noise | `Stabilizer` (shot-by-shot trajectory sampling) |
| `'coherent'` or `'full'` | `MatrixProductState` (default `max_bond_dimension=32`) |
| Explicit `simulation_type=...` on `MaestroBackend` | Always uses that simulation type (e.g. `Statevector`, `ExtendedStabilizer`) |

Call `backend.config_for(noise_type, **noise).simulation_type` to inspect which
simulator a configuration selects.

## Install

```bash
pip install deltakit-maestro
pip install "deltakit-maestro[examples]"   # adds decoders used in examples: pymatching, ldpc
```

Requires **Python 3.10 or later** (matching Deltakit's supported range) on macOS or
Linux. Tested in CI on Python 3.10 through 3.14.

Verify your installation:

```bash
python -c "from deltakit_maestro import MaestroBackend; print(MaestroBackend())"
```

For local development, clone the repository and install with
`pip install -e ".[test,examples]"` (see
[Contributing](https://github.com/QoroQuantum/deltakit-maestro/blob/main/CONTRIBUTING.md)).

## Quick start

```python
# Import Deltakit before pymatching (see "Supported circuits and gotchas" in the guide).
from deltakit.circuit.gates import PauliBasis
from deltakit.explorer.codes import RotatedPlanarCode, css_code_memory_circuit
from deltakit.explorer.qpu import QPU, SI1000Noise
import pymatching
import sinter

from deltakit_maestro import MaestroBackend

# Build a noisy d=3 rotated surface code memory circuit with Deltakit (or pass any stim.Circuit)
code = RotatedPlanarCode(width=3, height=3)
circuit = css_code_memory_circuit(code, num_rounds=3, logical_basis=PauliBasis.Z)
noisy = QPU(circuit.qubits, noise_model=SI1000Noise(p=0.01)).compile_and_add_noise_to_circuit(
    circuit
)

backend = MaestroBackend()  # Stabilizer for Pauli/T1 runs, MPS (chi=32) for coherent runs

# 1. One-call simulation: raw measurements, detection events, and observable flips
result = backend.simulate(noisy, shots=1000, seed=1)
result.measurements      # (1000, n_measurements) uint8, in Stim record order
result.detection_events  # (1000, n_detectors) bool
result.observable_flips  # (1000, n_observables) bool

# 2. Reusable compiled sampler + decoding with the matched Detector Error Model
sampler = backend.compile_sampler(noisy, seed=1)
dets, obs = sampler.sample_detection_events(1000)
matcher = pymatching.Matching.from_detector_error_model(sampler.task.detector_error_model)
logical_errors = (matcher.decode_batch(dets) != obs).any(axis=1)

# 3. Multi-worker parameter sweeps with Sinter
stats = sinter.collect(
    num_workers=4,
    tasks=[backend.as_sinter_task(noisy, json_metadata={"p": 0.01})],
    custom_decoders=backend.sinter_decoders(decoder="pymatching"),
    max_shots=10_000,
)

# 4. Non-Pauli coherent noise (MPS) compared against its exact Pauli twirl (Stabilizer)
coherent = backend.simulate(noisy, shots=300, noise_type="coherent", seed=1)
twirl_circuit = backend.twirled_circuit(noisy, noise_type="coherent")
twirl = backend.simulate(twirl_circuit, shots=100_000, seed=1)
ratio = coherent.detection_events.mean() / twirl.detection_events.mean()
print(f"detection-event ratio (coherent / twirl): {ratio:.2f}x")
```

Read the [Guide](https://qoroquantum.github.io/deltakit-maestro/guide.html) for details on
[sampling and Sinter](https://qoroquantum.github.io/deltakit-maestro/guide/sampling.html),
[simulation types](https://qoroquantum.github.io/deltakit-maestro/guide/simulation_types.html),
[noise modes and overrides](https://qoroquantum.github.io/deltakit-maestro/guide/noise.html),
[the decoder's detector error model](https://qoroquantum.github.io/deltakit-maestro/guide/decoding.html),
and [coherent noise](https://qoroquantum.github.io/deltakit-maestro/guide/coherent_noise.html)
with [MPS bond-dimension checks](https://qoroquantum.github.io/deltakit-maestro/guide/bond_dimension.html).

<!-- end-docs -->

## Learn more

- [Documentation](https://qoroquantum.github.io/deltakit-maestro/):
  - [Guide](https://qoroquantum.github.io/deltakit-maestro/guide.html): sampling and Sinter, how each run is simulated,
    the noise modes and overrides, the decoder's detector error model, coherent
    noise and its calibration against SI1000, the MPS bond dimension,
    performance, and gotchas.
  - [Benchmarks](https://qoroquantum.github.io/deltakit-maestro/benchmarks.html):
    coherent noise against its Pauli twirl, coherent errors past a statevector
    on the extended stabilizer, `T1` decay on qLDPC codes, the matrix product
    state against exact statevector simulation, and a check of Pauli noise
    against Stim.
  - [Examples](https://qoroquantum.github.io/deltakit-maestro/examples/): a notebook with plots of coherent noise on the
    `d=3` surface code, plus step-by-step scripts (shown alongside their live
    output) covering plain Stim circuits, noise modes, custom per-qubit
    `maestro.NoiseModel`s, surface code sweeps, every Deltakit code family, a
    96-qubit directional qLDPC code from its authors' own iSWAP circuit, with
    coherent iSWAP errors on `ExtendedStabilizer`, pruned
    `ExtendedStabilizer` on a 49-qubit `d=5` surface code, repetition-code
    coherent noise, and MPS bond-dimension checks.
  - [API reference](https://qoroquantum.github.io/deltakit-maestro/api.html).
- [PyPI](https://pypi.org/project/deltakit-maestro/).
- [Maestro docs](https://qoroquantum.github.io/maestro/).
- [Changelog](https://github.com/QoroQuantum/deltakit-maestro/blob/main/CHANGELOG.md).
- [Contributing](https://github.com/QoroQuantum/deltakit-maestro/blob/main/CONTRIBUTING.md): running the tests and building the docs.

## Citing

If you use `deltakit-maestro` in research, please cite this repository using
[CITATION.cff](https://github.com/QoroQuantum/deltakit-maestro/blob/main/CITATION.cff)
(or GitHub's "Cite this repository" button).

## License

GPL-3.0, like Maestro. See [LICENSE](https://github.com/QoroQuantum/deltakit-maestro/blob/main/LICENSE).
