# Coherent noise

Physical quantum gate errors are often **coherent**: small, systematic unitary
over-rotations whose quantum amplitudes interfere across consecutive gates before
syndrome measurements project them. Because Clifford simulators cannot represent
arbitrary rotations, QEC studies routinely replace coherent errors with their
**Pauli twirl**, which has the same single-gate average infidelity but destroys
all phase coherence between gates.

Passing `noise_type='coherent'` (or `'full'`) simulates the unitary
over-rotations directly—by default on Maestro's matrix product state (MPS)
simulator for the rotated `d=3` surface code and repetition codes (see
[Bond dimension](bond_dimension.md#which-codes-are-checked)), or on
`ExtendedStabilizer` when coherent errors are a small fraction of Pauli gate
noise on larger codes (see
[Simulation types](simulation_types.md#small-coherent-errors-on-larger-codes)).

## What `'coherent'` simulates

With `noise_type='coherent'`, gate depolarizing noise is stripped from the
circuit and replaced by a single-qubit unitary over-rotation applied after every
gate on every qubit that gate touches:

```text
U = exp(-i (ε / 2) (n · σ)) = cos(ε / 2) I - i sin(ε / 2) (n_x X + n_y Y + n_z Z)
```

where `ε = 2·arcsin(√p)` and `n = (±1, ±1, ±1) / √3` is a body diagonal of the
Bloch sphere. Because `cos²(ε/2) = 1 - p` and `sin²(ε/2) · n_k² = p / 3` for
each `k ∈ {x, y, z}`, the exact Pauli twirl of `U` is `DEPOLARIZE1(p)`. Idle,
reset, and readout noise remain in the circuit unchanged. With
`noise_type='full'`, the circuit's stochastic Pauli gate noise is kept and `U`
is applied alongside it.

- **Strength (`coherent=`):** sets the per-gate **process (entanglement)
  infidelity** `p`, matching `DEPOLARIZE1(p)`'s total Pauli error probability
  (the corresponding average gate infidelity over pure states is `2p/3`). When
  omitted, it defaults to the circuit's extracted two-qubit gate error rate
  `p_2q`.
- **Rotation axis:** each qubit draws a body diagonal `(±1, ±1, ±1) / √3`
  independently at the start of each shot and holds it fixed throughout that
  shot. A run averages over an ensemble of devices with random static
  miscalibrations while preserving full phase coherence across gates and rounds
  within each shot.
- **Uniform or fixed-axis over-rotations:** if you instead want a fixed axis
  across all qubits and shots (for example, a uniform `RZ(θ)` over-rotation
  common in analytical surface-code studies), configure it directly on a custom
  `maestro.NoiseModel` with `nm.set_coherent_rotation(q, rx, ry, rz)` (see
  [Custom Maestro noise model](../examples/custom_noise_model.md)).

## Comparing against the Pauli twirl

To isolate the impact of coherent interference from overall noise strength,
always compare a coherent run against `backend.twirled_circuit(...)` and decode
both with the twirl's Detector Error Model:

```python
coherent = backend.simulate(noisy, shots=300, noise_type="coherent", seed=1)
twirl = backend.simulate(backend.twirled_circuit(noisy, noise_type="coherent"), shots=100_000, seed=1)
```

Because the twirled circuit contains only Pauli channels, it runs on fast Pauli
frames and can easily take 100,000+ shots for a low-variance baseline.

On the `d=3` rotated surface code, coherent over-rotations fire **12–20% more
detection events** than their Pauli twirl in quick laptop sweeps—and in
600,000-shot [Benchmarks](../benchmarks/coherent.md) from `p=0.01` down to
`p=0.002`, **13–21% more detection events** and **17–40% more logical errors**
(with the gap growing on repetition codes up to 45% at `d=15`):

```{figure} ../_generated/coherent_vs_twirl.png
:alt: Two plots against noise strength p from 0.003 to 0.01. Left, logical error probability on log axes: coherent noise is highest at every p, then its Pauli twirl, then SI1000. Right, coherent over twirl: the logical error ratio is 1.60 at p = 0.003 and 1.31 at p = 0.01, with wide error bars, and the detection-event ratio stays between 1.12 and 1.20.

Rotated `d=3` surface code, 3 rounds: coherent noise (MPS, `χ=32`, 800 shots per
point) against its Pauli twirl and `SI1000` (Stabilizer, 200,000 shots each), all
decoded by PyMatching with the twirl's detector error model. From the
[coherent noise notebook](../examples/coherent_noise_d3.ipynb).
```

The excess error rate is spread across the lattice: most detectors fire more
frequently in every round, and zero-syndrome shots become rarer:

```{figure} ../_generated/coherent_per_detector.png
:alt: Two plots at p = 0.01. Left, each detector's rate under coherent noise against under the twirl: most points lie above the diagonal. Right, the distribution of detection events per shot: the coherent distribution is shifted to more events than the twirl's.

Per-detector firing rates and detection-event counts per shot at `p = 0.01`. The
coherent histogram stops near `10⁻³` where its 800 shots run out.
```

At modest shot counts (hundreds of MPS shots), the **detection-event ratio** has
much tighter error bars than the logical error ratio and serves as a sensitive
diagnostic. Always verify that the MPS bond dimension `χ` has converged first,
since truncation error also increases detection-event rates (see
[Bond dimension](bond_dimension.md)).

## Calibration against SI1000

:::{important} Compare `'coherent'` against `twirled_circuit()`, not raw `SI1000`
`noise_type='coherent'` keeps `SI1000`'s idle, reset, and readout noise and
replaces gate noise—but `maestro.NoiseModel` configures a single coherent
infidelity per qubit applied after **every** gate regardless of arity. With the
default `coherent = p_2q = p`, an `SI1000(p)` circuit receives an over-rotation
of infidelity `p` after each 1Q gate (where `SI1000` has `p/10`) and on **both**
qubits of each 2Q gate (roughly `2p` total, where `SI1000` has `p`).
:::

Measured on the `d=3`, 3-round surface code memory circuit at `p=0.01` (logical
error probability decoded with PyMatching, from the
[coherent noise notebook](../examples/coherent_noise_d3.ipynb)):

| Noise configuration | Logical error probability (LEP) |
|---|---|
| Raw `SI1000` Pauli (`Stabilizer`) | 0.1986 ± 0.0009 |
| Pauli twirl of `'coherent'` (`Stabilizer`) | 0.2329 ± 0.0009 |
| `'coherent'` (`MatrixProductState`, 800 shots) | 0.3050 ± 0.0163 |

The ~17% jump from raw `SI1000` (`0.1986`) to the Pauli twirl of `'coherent'`
(`0.2329`) comes solely from that higher per-gate error budget before any
coherent interference occurs. Comparing `'coherent'` (`0.3050`, ratio `1.31`)
against `twirled_circuit(..., noise_type='coherent')` (`0.2329`) matches every
per-gate infidelity and isolates the effect of coherence cleanly.
