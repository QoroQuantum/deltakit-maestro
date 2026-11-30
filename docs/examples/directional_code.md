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
noise, and `MaestroBackend` runs it. It then runs `T1` decay, which Stim can
only run as its Pauli twirl, on Maestro's stabilizer.

:::{admonition} At a glance
:class: note

- **Paper:** [Directional codes for quantum LDPC error correction on square and hexagonal grid architectures](https://doi.org/10.1038/s41467-026-79572-9)
- **Guide:** [`T1` decay on qLDPC codes](../benchmarks/qldpc.md), the same comparison on bivariate bicycle codes
- **Key APIs:** `simulate()`, `compile_sampler(..., t1=)`, `twirled_circuit()`, Deltakit's `QPU.add_noise_to_circuit`
- **Decoder used:** `ldpc.BpOsdDecoder`
- **Run locally:** `python examples/example_directional_code.py` (~75 s)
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
:end-before: 4. T1 decay (gamma=
:dedent: 4
```

```{literalinclude} ../_generated/example_directional_code.txt
:language: text
:start-at: 3. Pauli noise
:end-before: 4. T1 decay
```

## Step 4: `T1` decay against its Pauli twirl

`t1=` adds `T1` decay after every gate, one- or two-qubit. The iSWAP circuit
has four gates a layer, so the decay adds up: γ = p would about double the
detection rate of SI1000(p), and the example takes γ = p/2. Maestro's
stabilizer runs the decay itself, shot by shot,
resetting each qubit a gate touched to |0⟩ with probability γ. Its Pauli twirl,
`PAULI_CHANNEL_1(γ/4, γ/4, γ/4)` after the same gates, runs on Pauli frames.
Both are decoded with BP-OSD against the twirl's detector error model, which is
what `compile_sampler` gives either one. A logical error is any of the 12
observables decoded wrong.

```{literalinclude} ../../examples/example_directional_code.py
:language: python
:start-at: decay = backend.compile_sampler(
:end-before: {'=' * 86}
:dedent: 4
```

The decay and its twirl differ where a qubit sits in |0⟩. The decay leaves such
a qubit alone, and the twirl flips it. In the first round the data qubits are
still in |0⟩, so the first round's detectors are where to look. After the X
stabilisers are measured, the data qubits' states are spread over |0⟩ and |1⟩,
and the two act alike on average. [`T1` decay on qLDPC
codes](../benchmarks/qldpc.md) measures the same comparison on bivariate
bicycle codes, with more shots.

BP-OSD is a simpler decoder than the Tesseract decoder the paper uses, so these
logical error rates sit above the paper's. Compare the decay with its twirl
here, not with the paper.

```{literalinclude} ../_generated/example_directional_code.txt
:language: text
:start-at: 4. T1 decay
:end-before: ===
```

```{figure} ../_generated/directional_code.png
:alt: Left, the 6 by 16 square grid of the 96-qubit N2E3N2 directional code showing one ancilla's 7-step N2E3N2 nearest-neighbor CPSWAP walk in blue arrows and its 7 measured data qubits in orange. Right top, detection-event rate across time slices t=0 to t=4 for T1 decay and its Pauli twirl. Right bottom, the Pauli twirl divided by T1 decay ratio (±2σ), starting at 1.044 in the initial round where data qubits begin in |0⟩ and settling near 1.00 in bulk rounds.

Left: the 96-qubit `[[48,12,4]]` N2E3N2 square grid showing a single ancilla's
7-step nearest-neighbor walk (`N, N, E, E, E, N, N`) and the weight-7 X
stabiliser support it assembles across the twisted torus. Right: round-by-round
detection rates and `twirl ÷ T1 decay` ratio (`±2σ`) from the live run above.
```

## Key takeaways

- A circuit built straight from a paper's construction, with no Deltakit code
  class, runs through `MaestroBackend` like Deltakit's own circuits, with
  Deltakit's noise models.
- Each iSWAP-family gate gets its `NoiseModel` noise once, after the whole
  gate, as a native gate would (see [Supported circuits](../guide/supported.md)).
- `T1` decay on a 96-qubit qLDPC code runs on Maestro's stabilizer shot by
  shot, and its twirl, decoded alike, shows what the Pauli approximation changes.
- **Next:** [Extended stabilizer beyond a statevector](extended_stabilizer.md)
  runs small coherent over-rotations on a 49-qubit `d=5` surface code.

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
