# Extended stabilizer beyond a statevector

Real quantum hardware errors are typically mostly stochastic Pauli noise with a
smaller coherent over-rotation component. Statevectors stop around ~30 qubits,
and 2D matrix product states (MPS) need bond dimensions that grow exponentially
with code width.

Maestro's `ExtendedStabilizer` (with `extended_stabilizer_amplitude_tolerance`,
available in Maestro 0.3.16+) represents the state as a Clifford operator acting
on a sparse sum of stabilizer components—letting small coherent errors run on
codes far past statevector or MPS limits.

:::{admonition} At a glance
:class: note

- **Guides:** [Simulation types](../guide/simulation_types.md#small-coherent-errors-on-larger-codes) · [Extended stabilizer benchmarks](../benchmarks/extended.md)
- **Key APIs:** `MaestroBackend(simulation_type=ExtendedStabilizer, extended_stabilizer_amplitude_tolerance=...)`, `twirled_circuit()`
- **Simulators used:** `Statevector` (exact `d=3` reference), `ExtendedStabilizer` (`d=3` and 49-qubit `d=5`), `Stabilizer` (Pauli twirl)
- **Run locally:** `python examples/example_extended_stabilizer.py` (~45 s)
:::

## Setup: `d=3` and `d=5` rotated surface codes

We build `d=3` (17 qubits) and `d=5` (49 qubits) 3-round Z-basis memory circuits
under Deltakit's `SI1000Noise(p=0.002)`.

```{literalinclude} ../../examples/example_extended_stabilizer.py
:language: python
:start-at: def build_surface_code(
:end-before: def detection_rate(
```

## Step 1: Checking amplitude tolerance against exact `Statevector`

Under `noise_type="coherent"` at `p = 0.002`, each coherent over-rotation adds a
branch of amplitude `sin(ε/2) = √p ≈ 0.045`. Setting
`extended_stabilizer_amplitude_tolerance=0.05` exceeds that single-error
amplitude and prunes coherent error branches almost completely, sharply
undercounting detection events. Tightening the tolerance to `1e-3` and `3e-4`
keeps the contributing branches and converges to Maestro's exact `Statevector`.

```{literalinclude} ../../examples/example_extended_stabilizer.py
:language: python
:start-at:     for idx, tol in enumerate(TOLERANCES, start=1):
:end-before: def step_2_beyond_statevector_on_d5(
:dedent: 4
```

**Output:**

```{literalinclude} ../_generated/example_extended_stabilizer.txt
:language: text
:start-at:   simulator              │
:end-before: ───
```

## Step 2: Past statevector scale on a 49-qubit `d=5` surface code

A 49-qubit statevector would require 8 PiB of RAM. With realistic mixed noise
(`SI1000(p=0.002)` plus `noise_type="full", coherent=5e-4`, a quarter of the
two-qubit gate Pauli error), `ExtendedStabilizer` samples the `d=5` surface code
directly. Both runs are decoded with PyMatching using the matched Pauli-twirl
DEM (`twirl_sampler.task.detector_error_model`), and checked at a tighter
tolerance (`3e-4`):

```{literalinclude} ../../examples/example_extended_stabilizer.py
:language: python
:start-at:     for idx, (tol, shots) in enumerate(((1e-3, SHOTS_D5),
:end-before: =============================================================================
:dedent: 4
```

**Output:**

```{literalinclude} ../_generated/example_extended_stabilizer.txt
:language: text
:start-at:   run                      │
:end-before: ===
```

## Key takeaways

- Pruning biases results downward toward the Pauli twirl whenever the tolerance
  is too loose; validate on a smaller code against `Statevector` and spot-check
  at a tighter tolerance on larger codes.
- `ExtendedStabilizer` is fastest when the coherent component is smaller than
  the stochastic Pauli error rate (see
  [Extended stabilizer benchmarks](../benchmarks/extended.md) for high-shot
  studies up to `d=7` (97 qubits) and `[[72,12,6]]` (144 qubits)).
- **Next:** [Coherent noise on a repetition code](coherent_noise.md) switches to
  Maestro's MPS simulator for strong coherent errors on 1D chains.

---

## Full script and complete output

:::{dropdown} View full script (`examples/example_extended_stabilizer.py`)
```{literalinclude} ../../examples/example_extended_stabilizer.py
:language: python
:start-at: '"""'
```
:::

:::{dropdown} View complete output
```{literalinclude} ../_generated/example_extended_stabilizer.txt
:language: text
```
:::
