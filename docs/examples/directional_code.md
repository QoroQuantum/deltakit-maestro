# A directional code with iSWAP gates

[Directional codes](https://doi.org/10.1038/s41467-026-79572-9) (Gehér, Byfield
and Ruban, *Nature Communications*, 2026) are qLDPC codes whose syndrome
extraction needs only a square grid of couplers. They measure stabilisers of
weight 7 with CXSWAP and CZSWAP gates, each an iSWAP up to single-qubit
Cliffords. A CPSWAP gate entangles an ancilla with a data qubit and swaps the
two, so every layer moves the ancillas one step across the grid, and the next
layer pairs each ancilla with a data qubit it hasn't met.

This guide builds the smallest code the paper benchmarks, the rotated N2E3N2
code `[[48,12,4]]` on 96 qubits, from the paper's construction. No Deltakit
code class is involved: the circuit is built in Stim, Deltakit adds its SI1000
noise, and `MaestroBackend` runs it. It then adds coherent dynamical Z-phase
drift (`Rz(θ)`) on two miscalibrated physical sites of the `6 × 16` iSWAP
grid—running 96 non-Clifford twisted-torus qubits on Maestro's pruned
`ExtendedStabilizer` against their exact single-gate Pauli twirl.

:::{admonition} At a glance
:class: note

- **Paper:** [Directional codes for quantum LDPC error correction on square and hexagonal grid architectures](https://doi.org/10.1038/s41467-026-79572-9)
- **Guides:** [Extended stabilizer: coherent errors past a statevector](../benchmarks/extended.md) · [Custom Maestro noise model](custom_noise_model.md)
- **Key APIs:** `simulate()`, `MaestroBackend(simulation_type=ExtendedStabilizer, extended_stabilizer_amplitude_tolerance=...)`, `NoiseModel.set_coherent_rotation`, Deltakit's `QPU.add_noise_to_circuit`
- **Decoder used:** `ldpc.BpOsdDecoder`
- **Run locally:** `python examples/example_directional_code.py` (~65 s)
:::

## Step 1: Building the code from its syndrome extraction circuit

Data and ancilla qubits alternate like a chequerboard on a twisted torus wrapped
by the lattice vectors `v1 = (−6, 8)` and `v2 = (6, 8)`. X and Z ancillas
alternate by row and column, as in the surface code. Each round resets the
ancillas to `|+⟩`, applies seven CPSWAP layers (north, north, east, east, east,
north, north) with each ancilla acting as control (`CXSWAP` from an X ancilla,
`CZSWAP` from a Z ancilla), and finishes by measuring the ancillas in the X
basis.

Because each CPSWAP layer swaps ancillas and data qubits in opposite directions,
the circuit builder tracks which physical qubit holds each logical role and
pairs each stabiliser measurement with the matching stabiliser from the previous
round. The Z logical operators are derived algebraically from the check matrices
as operators that commute with every X stabiliser without being products of Z
stabilisers.

```{literalinclude} ../../examples/example_directional_code.py
:language: python
:start-at: def directional_code(
:end-before: def row_reduce(
```

Stim's `detector_error_model()` raises if a detector or observable isn't
deterministic, so the circuit is checked before any noise is added. Twelve
logical qubits come out, as the paper gives for every N2E3N2 code. The lightest
logical of each type has weight 4.

```{literalinclude} ../_generated/example_directional_code.txt
:language: text
:start-at: 1. The code
:end-before: 2. The iSWAP circuit
```

## Step 2: iSWAP gates and SI1000 noise

Each CPSWAP becomes an iSWAP with single-qubit Cliffords. The identities are
checked against Stim's tableaux when the script loads:

```{literalinclude} ../../examples/example_directional_code.py
:language: python
:start-at: CXSWAP a b = H b
:end-before: =============================================================================
```

A layer's CXSWAPs and CZSWAPs become one layer of iSWAPs: H on the CXSWAP
targets, `S_DAG` on every qubit in the layer, `ISWAP`, then H on the CXSWAP
controls. This is the example's own compilation, not necessarily the paper's.
Deltakit then adds SI1000 noise on a `QPU` whose native gates are the ones the
circuit uses.

```{literalinclude} ../../examples/example_directional_code.py
:language: python
:start-at: def to_iswap(
:end-before: =============================================================================
```

Two things about Deltakit 0.10.2 shaped this step:

- `Circuit.from_stim_circuit` reads Deltakit's own Stim fork, `deltakit_stim`.
  Given a `stim.Circuit`, it returns an empty circuit, so the circuit goes in
  as `deltakit_stim.Circuit(str(circuit))`. Deltakit 0.8 has no fork and reads
  a `stim.Circuit`, which the example falls back to.
- `QPU.compile_circuit` to a native gate set of `ISWAP` gave this circuit
  non-deterministic detectors, even when its input was already in iSWAP form.
  So the gates are rewritten in Stim, and Deltakit only adds the noise with
  `add_noise_to_circuit`.

Deltakit's own memory circuits take `use_iswap_gates=True` only with a Deltakit
cloud `client`. This circuit needs none.

```{literalinclude} ../_generated/example_directional_code.txt
:language: text
:start-at: 2. The iSWAP circuit
:end-before: 3. Pauli noise
```

## Step 3: Pauli noise against Stim

SI1000 is Pauli noise, so Maestro samples it on Pauli frames, and Stim samples
the same circuit as an independent check. For Pauli noise alone, Stim is as
fast or faster (see [Performance](../guide/performance.md)); the check is here
to show that the iSWAP gates run correctly.

```{literalinclude} ../../examples/example_directional_code.py
:language: python
:start-at: backend = MaestroBackend()
:end-before: 4. Coherent Rz drift
:dedent: 4
```

```{literalinclude} ../_generated/example_directional_code.txt
:language: text
:start-at: 3. Pauli noise
:end-before: 4. Coherent Rz drift
```

## Step 4: Coherent flux-phase drift on `ExtendedStabilizer` against its Pauli twirl

Directional codes target square-grid processors with native iSWAP-family couplers
(such as flux-tunable transmons), where residual flux-pulse detuning produces
coherent single-qubit Z-phase offsets `Rz(θ)`. Unlike a stationary-ancilla code,
every CPSWAP layer physically swaps data and ancilla states across the chip—so a
single miscalibrated physical site acts as a stationary defect that seven passing
qubit states traverse every round, and consecutive `S_DAG` and `ISWAP` gates let
those Z rotations add in amplitude rather than probability.

Here all 96 qubits keep Deltakit's `SI1000(p=0.0004)` Pauli noise, while two
miscalibrated grid sites—`(1, 4)` and `(5, 12)` (marked with crimson stars on the
grid below, right on the highlighted ancilla walk)—apply a coherent rotation
`Rz(θ = 0.28)` after every gate touching them. Neither Stim (Clifford-only), a
statevector (`2^96` amplitudes), nor a 1D MPS (on a twisted `6 × 16` 2D torus)
can run this circuit directly; Maestro's pruned `ExtendedStabilizer` samples it
at ~19 ms a shot (`tol = 1e-3`, spot-checked against `tol = 3e-4`).

Its exact single-gate Pauli twirl replaces each `Rz(θ)` by
`Z_ERROR(sin²(θ/2))` (`≈ 0.01947`) after the same gates and runs on Pauli
frames. Measured on any single gate in isolation—for example, via Randomized
Benchmarking to calibrate a Stim noise model—both models have the exact same
per-gate infidelity (`sin²(0.14) = 0.01947`). Both arms are also decoded
identically with BP-OSD against the twirl's detector error model:

```{literalinclude} ../../examples/example_directional_code.py
:language: python
:start-at: def coherent_rz_model(
:end-before: =============================================================================
```

```{literalinclude} ../../examples/example_directional_code.py
:language: python
:start-at: hot_qubits = qubits_at(
:end-before: why they diverge:
:dedent: 4
```

### Why a Pauli noise model misses the circuit-level error rate

Although the two models match on every individual gate, a Pauli model treats
back-to-back gate errors as independent coin flips (`p + p = 2p`), whereas
coherent rotations carry a phase sign. Across consecutive `Z`-commuting gates
(`S_DAG` followed immediately by `ISWAP` in every layer), the rotation *angles*
add before squaring (`2θ` gives roughly `4p` instead of `2p`). As a result,
coherent drift fires **~47% more detection events** than its Pauli twirl across
every syndrome time slice (`t = 0..4`) and drives **nearly double the BP-OSD
logical error rate** (`1.91×`) across the 12 logical qubits.

Simply inflating the Pauli error rate does not fix the approximation either:
fitting a stronger Pauli channel to match coherent detection-event counts
distorts multi-fault correlations and mispredicts distance scaling `Λ` in the
opposite direction (see [Not a stronger Pauli
twirl](../benchmarks/coherent.md#not-a-stronger-pauli-twirl)). If the hardware
actively runs Randomized Compiling around every layer, physical twirling
converts coherent drift into its Pauli twirl and a Clifford simulator is
sufficient; without perfect twirling, any Pauli model calibrated from per-gate
fidelities systematically underpredicts the error rate on moving-qubit qLDPC
circuits.

BP-OSD (`osd0`) is a simpler decoder than the Tesseract decoder the paper uses,
so compare the coherent simulation against its matched Pauli twirl here rather
than against the paper's threshold curves.

```{literalinclude} ../_generated/example_directional_code.txt
:language: text
:start-at: 4. Coherent Rz drift
:end-before: ===
```

```{figure} ../_generated/directional_code.png
:alt: Left, the 6 by 16 square grid of the 96-qubit N2E3N2 directional code showing one ancilla's 7-step nearest-neighbor walk in blue arrows, its 7 measured data qubits in orange, and two miscalibrated physical Rz sites in crimson stars (one directly on the walk at (5, 12)). Right top, detection-event rate across time slices t=0 to t=4 showing coherent Rz drift on ExtendedStabilizer sitting roughly 40 to 50 percent above its exact Pauli twirl across every round. Right bottom, the coherent divided by Pauli twirl ratio (±2σ), remaining well above 1.0 (around 1.3 to 1.55) across all five time slices.

Left: the 96-qubit `[[48,12,4]]` N2E3N2 square grid showing one ancilla's 7-step
nearest-neighbor walk (`N, N, E, E, E, N, N`), its weight-7 X stabiliser
support, and the two physical sites with coherent `Rz(θ)` drift (`(1, 4)` and
`(5, 12)`). Right: round-by-round detection rates and `coherent ÷ twirl` ratio
(`±2σ`) from the live `ExtendedStabilizer` and Pauli-frame runs above.
```

## Key takeaways

- A circuit built straight from a paper's construction, with no Deltakit code
  class, runs through `MaestroBackend` like Deltakit's own circuits, with
  Deltakit's noise models.
- Each iSWAP-family gate gets its `NoiseModel` noise once, after the whole
  gate, as a native gate would (see [Supported circuits](../guide/supported.md)).
- On a 96-qubit twisted-torus directional code—past statevector and 1D MPS
  limits—Maestro's pruned `ExtendedStabilizer` captures coherent phase
  accumulation across `S_DAG`/`ISWAP` swap layers that Stim's Pauli twirl misses
  by ~47% in detections and nearly 2× in BP-OSD logical errors.
- **Next:** [Extended stabilizer beyond a statevector](extended_stabilizer.md)
  validates `ExtendedStabilizer` amplitude pruning against exact `Statevector` on
  `d=3` and scales uniform mixed Pauli + coherent noise to `d=5`.

---

## Full script and complete output

:::{dropdown} View full script (`examples/example_directional_code.py`)
```{literalinclude} ../../examples/example_directional_code.py
:language: python
:start-at: '"""'
```
:::

:::{dropdown} View complete output
```{literalinclude} ../_generated/example_directional_code.txt
:language: text
```
:::
