# A directional code with iSWAP gates

[Directional codes](https://doi.org/10.1038/s41467-026-79572-9) (Gehér, Byfield
and Ruban, *Nature Communications*, 2026) are qLDPC codes whose syndrome
extraction needs only a square grid of couplers. They measure stabilisers of
weight 7 with CXSWAP and CZSWAP gates, each an iSWAP up to single-qubit
Cliffords. A CPSWAP gate entangles an ancilla with a data qubit and swaps the
two, so every layer moves the ancillas one step across the grid, and the next
layer pairs each ancilla with a data qubit it hasn't met.

The authors published the Stim circuit of every code they benchmark, compiled
to iSWAP gates, together with their results
([Zenodo](https://doi.org/10.5281/zenodo.21242387), CC BY 4.0). This guide takes
the smallest of them, the rotated N2E3N2 code `[[48,12,4]]` on 96 qubits, at
the lowest noise strength the paper benchmarks, SI1000 with p = 0.001. The
script:

1. builds the code from the paper's construction and checks it against the
   authors' check matrices;
2. has Deltakit add SI1000 noise to the authors' iSWAP circuit, which gives
   back the authors' noisy circuit exactly;
3. runs that circuit on Maestro's Pauli frames against Stim. Decoded as the
   paper decoded it, Maestro's shots reproduce the paper's logical error rate;
4. adds a coherent error after every iSWAP and runs the circuit on Maestro's
   pruned `ExtendedStabilizer`. Stim can't run these errors, only the Pauli
   twirl a Stim model would use in their place, so the script compares the two.

:::{admonition} At a glance
:class: note

- **Paper:** [Directional codes for quantum LDPC error correction on square and hexagonal grid architectures](https://doi.org/10.1038/s41467-026-79572-9)
- **Data:** the authors' circuit and check matrices, in [`examples/data/directional_codes/`](https://github.com/QoroQuantum/deltakit-maestro/tree/main/examples/data/directional_codes) (CC BY 4.0)
- **Benchmark:** [Directional codes: the paper's results and coherent iSWAP errors](../benchmarks/directional.md), with the paper's decoder and more error types
- **Key APIs:** `simulate()`, `MaestroBackend(simulation_type=ExtendedStabilizer, extended_stabilizer_amplitude_tolerance=...)`, `maestro.sinter.MaestroCompiledSampler` on a `NonCliffordTaskCircuit`, Deltakit's `QPU.add_noise_to_circuit`
- **Decoder used:** none here. The benchmark decodes with Tesseract, the paper's decoder.
- **Run locally:** `python examples/example_directional_code.py` (~2 min)
:::

## Step 1: The code, from the paper's construction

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
logical qubits come out, as the paper gives for every N2E3N2 code.

Matching parameters don't make it the same code. The script also compares
Tanner graphs, which join each data qubit to the checks that act on it. The
graph built here and the one from the authors' published check matrices are
isomorphic, with X checks matched to X checks and Z checks to Z checks:

```{literalinclude} ../../examples/example_directional_code.py
:language: python
:start-at: def tanner_graph(
:end-before: =============================================================================
```

```{literalinclude} ../_generated/example_directional_code.txt
:language: text
:start-at: 1. The code
:end-before: 2. The authors
```

## Step 2: The authors' iSWAP circuit, with Deltakit's noise

The rest of the script runs the authors' own circuit rather than one compiled
here. Besides resets and measurements, theirs uses only iSWAP gates, `S` and
`SQRT_X`, and puts iSWAPs that point the same way back to back, so four rounds
take 62 moments. An earlier version of
this example compiled the circuit itself, at twice the depth, and had more
noise for it.

The script takes the noise out of the authors' circuit and lets Deltakit add
its own SI1000 noise, on a `QPU` whose native gates are the circuit's own:

```{literalinclude} ../../examples/example_directional_code.py
:language: python
:start-at: def with_si1000(
:end-before: def load_matrix(
```

```{literalinclude} ../../examples/example_directional_code.py
:language: python
:start-at: authors = stim.Circuit.from_file(AUTHORS_CIRCUIT)
:end-before: counts = Counter(
:dedent: 4
```

The detector error model comes out identical to that of the authors' noisy
circuit: Deltakit's SI1000 is the paper's SI1000, applied to the same gates.

From Deltakit 0.9, `Circuit.from_stim_circuit` reads Deltakit's own Stim fork,
`deltakit_stim`. Given a `stim.Circuit`, it returns an empty circuit, so the
circuit goes in as `deltakit_stim.Circuit(str(circuit))`. Deltakit 0.8 reads a
`stim.Circuit`, which the script falls back to.

```{literalinclude} ../_generated/example_directional_code.txt
:language: text
:start-at: 2. The authors
:end-before: 3. Pauli noise
```

## Step 3: Pauli noise against Stim, and the paper's logical error rate

SI1000 is Pauli noise, so Maestro samples it on Pauli frames, and Stim samples
the same circuit as an independent check. For Pauli noise alone, Stim is as
fast or faster (see [Performance](../guide/performance.md)); the check is here
to show that the circuit runs correctly.

```{literalinclude} ../../examples/example_directional_code.py
:language: python
:start-at: backend = MaestroBackend()
:end-before: m, s = rate(
:dedent: 4
```

```{literalinclude} ../_generated/example_directional_code.txt
:language: text
:start-at: 3. Pauli noise
:end-before: 4. Coherent iSWAP errors
```

The paper decodes with Tesseract's short beam, which takes about a quarter of a
second of CPU a shot on this circuit, too slow for an example, so the
[benchmark](../benchmarks/directional.md#the-papers-logical-error-rate) runs it.
On 30,000 of Maestro's shots it gives a logical error probability of
0.0115 ± 0.0006, against the paper's 0.01157 ± 0.00011 (z = −0.1). The earlier
version of this example decoded with BP-OSD, which on the same shots fails ten
times as often, 0.118: the decoder, more than the simulation, kept that version
from matching the paper.

## Step 4: Coherent iSWAP errors on every coupler

Stim runs Pauli noise: each fault is a Pauli that happens with some
probability. Part of a real iSWAP's error is coherent instead, a small unitary
left over after every gate. Calibrating iSWAPs on flux-tunable transmons leaves
three kinds, each a parameter of the general fSim gate slightly off its
target:

- a **conditional phase** `diag(1, 1, 1, e^{−iφ})`, a phase on `|11⟩` the
  iSWAP should not leave (fSim's φ);
- a **residual phase** `Rz(θ)` on each qubit, a single-qubit phase the
  calibration left uncorrected;
- a **swap angle** a little too large, `exp(−iδ(XX + YY)/2)` (fSim's θ),
  which the [benchmark](../benchmarks/directional.md#coherent-errors-against-their-twirls)
  runs too, with always-on ZZ crosstalk.

The script puts one of them after every one of the circuit's 1,344 iSWAPs, on
every coupler, on top of the SI1000 noise. It sets each so that its Pauli twirl
has probability 0.001 per iSWAP, as much as SI1000's own two-qubit noise. An
error and its twirl have the same average gate fidelity, which is what
randomized benchmarking measures, so a Stim model calibrated from benchmarking
would use the twirl.

`ExtendedStabilizer` runs Clifford gates and `RZ` rotations, so each error is
written as Clifford gates around `RZ`s. The script checks each against its
unitary when it loads, and computes its exact twirl, `|tr(P†U)|²/16` for each
two-qubit Pauli `P`:

```{literalinclude} ../../examples/example_directional_code.py
:language: python
:start-at: def error_gates(
:end-before: def gates_unitary(
```

```{literalinclude} ../../examples/example_directional_code.py
:language: python
:start-at: def with_iswap_errors(
:end-before: def coherent_detection_events(
```

With `signs="random"`, each qubit's residual phase gets its own fixed sign: a
miscalibration that differs from qubit to qubit but not from shot to shot.

The coherent circuit isn't Clifford, so Stim can't run it, a statevector would
need 2⁹⁶ amplitudes, and its two-dimensional torus is a poor fit for a matrix
product state. Maestro's `ExtendedStabilizer` keeps a sum of stabilizer states
and prunes the terms whose amplitude falls below a tolerance. A sample's
reference would include the rotations, so the script takes raw measurements and
turns them into detection events with the Clifford circuit's converter:

```{literalinclude} ../../examples/example_directional_code.py
:language: python
:start-at: def coherent_detection_events(
:end-before: =============================================================================
```

```{literalinclude} ../../examples/example_directional_code.py
:language: python
:start-at: errors = {
:end-before: runs[label] = (c_dets, t_dets)
:dedent: 4
```

```{literalinclude} ../_generated/example_directional_code.txt
:language: text
:start-at: 4. Coherent iSWAP errors
:end-before: ===
```

```{figure} ../_generated/directional_code.png
:alt: Left, the 6 by 16 grid of the 96-qubit N2E3N2 directional code, showing one ancilla's seven-step walk north, north, east, east, east, north, north, and the seven data qubits of its weight-7 X check. Right, for each detector round, the detection rate with coherent iSWAP errors on ExtendedStabilizer divided by the rate with their Pauli twirls on Stim, with two-standard-error bars, for a conditional phase, a residual phase of one sign, and a residual phase of random signs; the dotted line at 1 marks where the twirl would be right.

Left: the 96-qubit `[[48,12,4]]` N2E3N2 grid, one ancilla's walk
(`N, N, E, E, E, N, N`) and the support of its weight-7 X check. Right: the
detection rate in each round with each coherent error, divided by the rate
with its Pauli twirl (`±2σ`), from the runs above.
```

### Why the twirl falls short

An iSWAP moves a qubit's state to its neighbour, and a Z rotation moves with
it: iSWAP (Z ⊗ I) iSWAP† = I ⊗ Z. In the authors' circuit, iSWAPs that point
the same way follow one another with no gate between them, two or three in a
row, and each state moves one step with each. So along each run the residual
phases a state picks up add up in angle: k rotations by θ make one rotation by
kθ, which errs with probability sin²(kθ/2), growing as k². The twirl replaces
each rotation with a fault of probability sin²(θ/2), and k of them grow only as
k. The `SQRT_X` gates at each turn end a run. The conditional phase includes a
Z rotation on each qubit, which adds up the same way.

With random signs, the angles add like a random walk. The square of a sum of k
rotations by ±θ is kθ² on average, as for the twirl, and the twirl is right on
average.

So the same gate fidelity can give a Pauli model that is right or one that
falls short. What decides it is whether the coherent errors keep one sign
across the couplers a state passes through, and a gate's fidelity doesn't show
that. Randomized compiling randomizes the signs, and then the twirl is right.
Without it, a Pauli model calibrated to gate fidelities undercounts these
errors, and only a simulation that keeps their phases shows by how much. The
[benchmark](../benchmarks/directional.md#coherent-errors-against-their-twirls)
runs each error on 2,000 shots:

- over SI1000 alone, the one-sign residual phase adds 3.2 times the detection
  events its twirl adds, and the conditional phase 1.9 times;
- the swap angle goes the other way: it adds 0.73 times what its twirl adds,
  so no single factor fixes a twirl;
- with an error after every one of the 1,344 iSWAPs, a shot takes 0.15 to
  2.7 s on one thread.

## Key takeaways

- The authors' published iSWAP circuit runs on Maestro unchanged, with
  Deltakit's SI1000 noise, and with the paper's decoder it reproduces the
  paper's logical error rate.
- Coherent errors on all 1,344 iSWAPs of a 96-qubit qLDPC circuit run on
  Maestro's pruned `ExtendedStabilizer`. Stim can run only their twirls.
- Phase errors with the same gate fidelity as their twirls give more
  detection events when they keep one sign, and the same or fewer when their
  signs are random. A swap-angle error gives fewer. A Pauli model calibrated
  to gate fidelities is right only if the hardware's coherent errors are
  randomized.
- **Next:** [Extended stabilizer beyond a statevector](extended_stabilizer.md)
  validates `ExtendedStabilizer`'s pruning against an exact statevector on the
  `d=3` surface code.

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
