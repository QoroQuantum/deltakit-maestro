# Simulation types

Every circuit run executes on Maestro. By default, `MaestroBackend` automatically
picks the fastest Maestro simulation type capable of representing the requested
noise—or you can pin a specific simulation type yourself.

## How the type is picked

With the default `simulation_type=None`:

| Run configuration | Maestro simulation type | How it executes |
|---|---|---|
| `'pauli'` (including rate overrides) or `'none'` | `Stabilizer` | Sampled in batches on Pauli frames |
| Any run with `t1=` and no coherent noise | `Stabilizer` | Sampled shot by shot (`T1` decay is not a Pauli channel) |
| `'coherent'` or `'full'` (with nonzero coherent strength) | `MatrixProductState` | Tensor-network trajectory per shot (default `χ=32`) |
| Explicit `simulation_type=` on `MaestroBackend` | That simulation type | Used for every run unless `fixed_backend=False` |

Pauli-frame sampling produces the exact same error statistics as Stim; Stim is
faster on x86 while the two are comparable on Apple Silicon (see
[Performance](performance.md) and [Benchmarks](../benchmarks/stabilizer.md)).
Coherent over-rotations require a non-Clifford simulator such as
`MatrixProductState` (MPS), whose bond dimension `χ` should always be verified
for convergence (see [Bond dimension](bond_dimension.md)).

You can inspect the `maestro.SimulatorConfig` selected for any noise mode with
`config_for()`:

```python
from deltakit_maestro import MaestroBackend

backend = MaestroBackend()
backend.config_for("pauli").simulation_type                 # SimulationType.Stabilizer
backend.config_for("pauli", t1=1e-3).simulation_type        # SimulationType.Stabilizer
backend.config_for("coherent").simulation_type              # SimulationType.MatrixProductState
backend.config_for("coherent", coherent=0).simulation_type  # SimulationType.Stabilizer
```

Because `config_for()` does not inspect a circuit, when `noise_type` is
`'coherent'` or `'full'` and neither `coherent=` nor `p_2q=` is passed, it
assumes the circuit's two-qubit gate error rate is nonzero and returns
`MatrixProductState`. When you compile or simulate a concrete circuit, the
sampler inspects the circuit's extracted `p_2q` rate and falls back to
`Stabilizer` if the coherent strength turns out to be `0`.

## Picking the type yourself

Pass an explicit `maestro.SimulationType` to run all circuits—including Pauli or
noiseless circuits—on that simulator:

```python
import maestro

mps = MaestroBackend(
    simulation_type=maestro.SimulationType.MatrixProductState,
    max_bond_dimension=64,
)
```

For example:

- **Noiseless MPS truncation checks** use `simulation_type=MatrixProductState`
  with `noise_type='none'` (see [Bond dimension](bond_dimension.md#checking-χ)).
- **Small 2D coherent circuits** (`d=3` rotated surface code, 17 qubits) run
  about 2× faster on `simulation_type=maestro.SimulationType.Statevector` than
  on MPS at `χ=32` (1.9 ms vs. 3.8 ms per shot on Maestro 0.3.16).

The simulation type also determines how `T1` relaxation is modelled physically:
`DensityMatrix` and `MatrixProductOperator` apply exact amplitude damping,
`Statevector` and `MatrixProductState` sample amplitude-damping branches on the
QCSim and Qiskit Aer engines, and all other types (including `Stabilizer`) apply
a probabilistic reset to `|0⟩` (see
[The decoder's detector error model](decoding.md)).

## Small coherent errors on larger codes

When the coherent component of gate noise is smaller than the stochastic Pauli
component—as on most hardware—Maestro's `ExtendedStabilizer` can simulate codes
that exceed both statevector memory and practical MPS bond dimensions. It
represents the state as a Clifford operator acting on a sparse sum of stabilizer
components: Clifford gates and Pauli errors add no components, coherent
over-rotations branch new ones, and syndrome measurements collapse them. Setting
`extended_stabilizer_amplitude_tolerance` prunes components whose amplitude falls
below that fraction of the state norm (requires Maestro 0.3.16+):

```python
ext = MaestroBackend(
    simulation_type=maestro.SimulationType.ExtendedStabilizer,
    extended_stabilizer_amplitude_tolerance=3e-4,
)
sampler = ext.compile_sampler(noisy, noise_type="full", coherent=5e-4)
```

Because pruning discards small-amplitude error branches, a tolerance that is too
loose undercounts coherent errors and biases results toward the Pauli twirl.
Always check convergence at a tighter tolerance—larger codes accumulate more
simultaneous rotations per round and require tighter thresholds (see
[Extended stabilizer](../benchmarks/extended.md) and the runnable
[Extended stabilizer walkthrough](../examples/extended_stabilizer.md)). Without a
tolerance, `ExtendedStabilizer` is exact, but its component count grows
exponentially like a statevector.

## The type is pinned

By default, `MaestroBackend` sets `fixed_backend=True` on
`maestro.SimulatorConfig`. Without `fixed_backend=True`, Maestro automatically
redirects any Clifford circuit (such as a noiseless or Pauli-only circuit) to its
Pauli-frame fast path even when you explicitly ask for `MatrixProductState` or
`Statevector`—which would cause a noiseless MPS check to bypass the MPS
completely. Pass `fixed_backend=False` if you want to allow Maestro to substitute
Pauli frames automatically:

```python
MaestroBackend(simulation_type=maestro.SimulationType.MatrixProductState, fixed_backend=False)
```

Note that `SimulationType.Stabilizer` still uses fast Pauli frames when
`fixed_backend=True` (whenever `t1` is not active).

## Other simulator options

`MaestroBackend` forwards any additional
[`maestro.SimulatorConfig`](https://qoroquantum.github.io/maestro/api/configuration.html)
fields as keyword arguments, including:

- `simulator_type=maestro.SimulatorType.Gpu` to run on a GPU
  ([GPU setup guide](https://qoroquantum.github.io/maestro/getting-started/gpu-access.html)).
  Note that the [Benchmarks](../benchmarks.md) in these docs are CPU-only, and
  on `SimulatorType.Gpu`, `T1` decay runs as a probabilistic reset on
  `Statevector`/`MatrixProductState` (and as amplitude damping on
  `DensityMatrix`); `twirled_circuit()` adjusts the decoder DEM accordingly.
- `max_simulators=...` to cap the number of threads used by a single sampler.

The one exception is `seed`, which belongs on `simulate()` or `compile_sampler()`
instead (see [Seeds](sampling.md#seeds)). All `SimulatorConfig` fields are
validated in `MaestroBackend.__init__`, so misspelled options raise `TypeError`
immediately.
