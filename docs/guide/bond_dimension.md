# Bond dimension

Coherent simulations default to Maestro's matrix product state (MPS) engine,
which represents an `n`-qubit state as a 1D chain of tensors linked by bonds of
size at most `χ` (`MaestroBackend(max_bond_dimension=...)`, default `32`). Larger
`χ` captures more entanglement across cuts of the chain at higher compute cost.

If `χ` is too small, singular-value truncation discards entanglement and
introduces spurious bit/phase flips—which appear as **extra detection events**,
in the exact same direction as physical coherent noise. Always verify `χ` rather
than assuming the default is sufficient.

## Checking χ

Use this two-step check whenever you run a new code, distance, or noise regime:

1. **Noiseless truncation check.** Force MPS execution with
   `simulation_type=MatrixProductState` and strip all noise with
   `noise_type='none'`. Every detector in a valid CSS memory circuit must stay
   `0`, so any fired detector is pure truncation error. This requires no
   reference simulator and only a few dozen shots. (It relies on
   [the type being pinned](simulation_types.md#the-type-is-pinned); with
   `fixed_backend=False`, Maestro would redirect the noiseless Clifford circuit
   to Pauli frames and hide truncation.)
2. **Noisy convergence sweep.** Coherent rotations generate extra entanglement
   beyond the noiseless stabilizer state, so passing Step 1 is necessary but not
   sufficient. Double `χ` under the actual noise model you plan to run until the
   mean detection-event rate stops changing within statistical error bars.

```python
import maestro
from deltakit_maestro import MaestroBackend

MPS = maestro.SimulationType.MatrixProductState

# Step 1: Noiseless truncation check (must reach 0.0)
for chi in (4, 8, 16, 32):
    mps = MaestroBackend(simulation_type=MPS, max_bond_dimension=chi)
    dets = mps.simulate(noisy, shots=200, noise_type="none", seed=1).detection_events
    print(chi, dets.any(axis=1).mean())  # fraction of shots with any fired detector

# Step 2: Convergence sweep under target noise (raise χ until rate stabilizes)
for chi in (8, 16, 32, 64):
    backend = MaestroBackend(max_bond_dimension=chi)
    dets = backend.simulate(noisy, shots=400, noise_type="coherent", seed=1).detection_events
    print(chi, dets.mean())              # mean detection-event rate
```

On the rotated `d=3` surface code at `p=0.01`, the noiseless circuit is exact
from `χ=8`, yet under coherent noise the detection-event rate drops from `0.298`
(`χ=8`) to `0.273` (`χ=16`) before converging at `0.259`–`0.260` (`χ=32` and
`χ=64`), compared with `0.236` for its Pauli twirl. Stopping at `χ=8` would add
more truncation error than the coherent effect itself:

```{figure} ../_generated/bond_dimension_check.png
:alt: Two plots against bond dimension χ. Left, the noiseless check: 96% of shots have a detection event at χ=4 and none from χ=8. Right, the coherent detection-event rate falls from 0.31 at χ=4 to 0.26 at χ=32 and stays there at χ=64, above the Pauli twirl's 0.236.

Noiseless check (left) and coherent convergence sweep (right) on the rotated
`d=3` surface code (`SI1000(0.01)`, 3 rounds). From the
[coherent noise notebook](../examples/coherent_noise_d3.ipynb).
```

Combined noise channels can require higher bond dimensions: adding `T1`
amplitude damping alongside Pauli and coherent noise (`noise_type='full'`,
`t1=0.005` on `SI1000(0.005)`) requires **`χ=48`** on the same `d=3` code,
producing 9% excess detection events if left at the default `χ=32`. See
[Matrix product state benchmarks](../benchmarks/mps.md#bond-dimension-converging-to-the-exact-result)
for comparisons against exact statevector runs, and
[Bond dimension walkthrough](../examples/bond_dimension.md) for a runnable script.

## Automatic qubit chain layout on larger 2D grids

For a 2D surface code mapped onto a 1D MPS chain in column-by-column coordinate
order, the entanglement cut scales only with the strip width (for example, a
noiseless rotated `d=5` memory circuit of 49 qubits is exact at `χ=64`). With
dynamic SWAP routing, however, two-qubit gates leave qubits out of geometric
order across syndrome rounds, causing a rotated `d=5` circuit in Deltakit's
qubit numbering to truncate even at `χ=256`.

On QCSim's CPU MPS (when Maestro supports `mps_initial_layout`), `MaestroBackend`
automatically sorts qubits by their `QUBIT_COORDS` `(x, y, ...)` column by column
and sets `mps_routing_strategy='fixed'` whenever a circuit has **26 or more
qubits** and all active qubits define coordinates. Smaller circuits (such as
rotated `d=3` at 17 qubits) keep Maestro's default dynamic routing, which stays
within `χ=32` and executes faster there. Passing either `mps_initial_layout` or
`mps_routing_strategy` to `MaestroBackend(...)` disables this automatic layout.

## Which codes are checked

These docs benchmark MPS accuracy on two code families:

- **Rotated `d=3` surface code (17 qubits):** exact noiselessly from `χ=8` (~1 ms
  per shot), converged at `χ=32` under pure coherent noise, and at `χ=48` under
  combined Pauli + coherent + `T1` noise.
- **Repetition codes (up to 101 qubits / `d=51`):** 1D chains have bounded
  entanglement, so `χ=32` agrees with `χ=64` all the way to 101 qubits (~0.91 s
  per shot across 30 threads) and matches exact statevectors up to 25 qubits (see
  [Benchmarks](../benchmarks/mps.md#beyond-a-statevector)).
