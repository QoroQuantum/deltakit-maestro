# Noise

`MaestroBackend` inspects the noise instructions already inside your Deltakit or
Stim circuit, so you do not need to build a `maestro.NoiseModel` manually for
standard runs. Maestro executes in-circuit Stim noise directly, while
`noise_type` and optional keyword arguments let you replace gate noise with
coherent over-rotations, override error rates, or add `T1` relaxation. See
[Noise modes](../examples/noise_modes.md) for a live walkthrough of every mode on
both Deltakit and Stim circuits.

## The circuit's own noise

Maestro natively executes Stim's Pauli error channels (`DEPOLARIZE1`,
`DEPOLARIZE2`, `X_ERROR`, `Y_ERROR`, `Z_ERROR`, `PAULI_CHANNEL_1`,
`PAULI_CHANNEL_2`) and noisy measurements (`M(p)` and its `MX`/`MY`/`MR`
variants). With the default `noise_type='pauli'` and no keyword overrides, a
noisy circuit (such as Deltakit's `SI1000Noise`) runs as-is without modification.

## Noise types

`noise_type` controls how gate and circuit errors are realised:

| `noise_type` | Gate noise | Idle, reset & readout noise | Default simulator |
|---|---|---|---|
| `'pauli'` (default) | In-circuit Stim gate noise (or `NoiseModel` depolarizing if `p_1q`/`p_2q` are overridden) | Kept in circuit (readout moved to `NoiseModel` only if `readout_error` is overridden) | `Stabilizer` (Pauli frames) |
| `'coherent'` | Gate depolarizing stripped and replaced by isotropic coherent over-rotation (`ε = 2·arcsin√p` about a Bloch body diagonal after every gate) | Kept in circuit | `MatrixProductState` |
| `'full'` | Keeps Pauli gate noise **and** adds the coherent over-rotation on top | Kept in circuit | `MatrixProductState` |
| `'none'` | All circuit and model noise removed (`circuit.without_noise()`) | Removed | `Stabilizer` |

See [Coherent noise](coherent_noise.md) for details on how unitary over-rotations
are parameterized and calibrated.

## Overriding and extending rates

Pass keyword arguments to `simulate()`, `compile_sampler()`, `as_sinter_task()`,
or `twirled_circuit()` to override extracted circuit rates or add hardware noise
layers:

| Keyword | Meaning | Accepted in `noise_type` |
|---|---|---|
| `p_1q` | Single-qubit depolarizing probability after 1Q gates | `'pauli'`, `'full'` |
| `p_2q` | Two-qubit depolarizing probability after 2Q gates (also fallback default for `coherent`) | `'pauli'`, `'coherent'`, `'full'` |
| `readout_error` | Symmetric measurement bit-flip probability | `'pauli'`, `'coherent'`, `'full'` |
| `t1` | Per-gate `T1` relaxation probability γ | `'pauli'`, `'coherent'`, `'full'` |
| `coherent` | Per-qubit coherent over-rotation infidelity after every gate (defaults to `p_2q`) | `'coherent'`, `'full'` |
| `coherent_signs` | `'random'` (default, per-qubit axis drawn once per shot) or `'fixed'` (`(+1,+1,+1)/√3` on every qubit and shot; requires Maestro > 0.3.16) | `'coherent'`, `'full'` |

```python
backend.simulate(noisy, shots=1000, noise_type="full", coherent=0.002, t1=1e-4)
```

Invalid arguments fail fast before any sampling begins:

- Unknown keyword names raise `TypeError`.
- Keywords unused by the chosen `noise_type` raise `ValueError` (for example,
  `coherent` or `coherent_signs` with `noise_type='pauli'`, `p_1q` with
  `noise_type='coherent'`, or any keyword with `noise_type='none'`).

`t1` applies relaxation of strength γ after every gate: `DensityMatrix` and
`MatrixProductOperator` apply amplitude damping γ; `Statevector` and
`MatrixProductState` sample one amplitude-damping trajectory branch per shot on
the QCSim and Qiskit Aer engines; and all other simulation types and engines
(including `Stabilizer`) reset the qubit to `|0⟩` with probability γ.

## How gate noise is separated from idle noise

Whenever `noise_type='coherent'` is selected—or when `p_1q`, `p_2q`, or
`readout_error` is overridden—`MaestroBackend` removes the circuit's existing
after-gate depolarizing channels with {func}`~deltakit_maestro.strip_gate_noise`
so the `maestro.NoiseModel` can supply the replacement without double-counting:

| Original Stim instruction | Replacement on `maestro.NoiseModel` |
|---|---|
| `DEPOLARIZE2(p)` immediately following 2Q gates | `set_2q_depolarizing` on each active 2Q pair (or coherent rotation) |
| `DEPOLARIZE1(p)` immediately following 1Q gates | `set_all_1q_gate_depolarizing` (or coherent rotation) |
| `M(p)` measurement flip (stripped **only** if `readout_error=` is passed) | `set_all_readout_error` |

A `DEPOLARIZE1` or `DEPOLARIZE2` target counts as gate noise if that qubit's most
recent operation was a unitary gate (other than `I` or `II`) of the same arity with no
intervening noise. Deltakit places gate noise after the next `TICK`, merged into
the same instruction as idle noise on spectator qubits, so `strip_gate_noise()`
splits the targets within that instruction:

```text
# Before strip_gate_noise (qubit 0 just ran H; qubit 1 was idle):
H 0
TICK
DEPOLARIZE1(0.001) 0 1

# After strip_gate_noise (gate noise on qubit 0 removed; idle noise on qubit 1 kept):
H 0
TICK
DEPOLARIZE1(0.001) 1
```

Reset noise (`X_ERROR`), un-overridden measurement flips (`M(p)`), idle noise,
and non-depolarizing channels after gates all stay in the circuit. If a circuit
contains multiple distinct 1Q gate rates, 2Q gate rates, or readout flip rates,
{func}`~deltakit_maestro.noise_params_from_stim` emits a warning because a single
uniform rate replaces them.

## Working with the noise directly

All noise-translation helpers used by `MaestroBackend` are public so you can
inspect extracted rates or seed a custom `maestro.NoiseModel`:

```python
from deltakit_maestro import build_noise_model, noise_params_from_stim, strip_gate_noise, to_stim

stim_circuit = to_stim(noisy)                 # convert Deltakit SI1000(p=0.01) circuit
rates = noise_params_from_stim(stim_circuit)  # {'p_1q': 0.001, 'p_2q': 0.01, 'readout_error': 0.05}
clean_gates = strip_gate_noise(stim_circuit)  # remove gate depolarizing, keep idle/reset/readout
model = build_noise_model(clean_gates, "coherent", p_2q=rates["p_2q"])
```

See the [API reference](../api.rst) for full signatures, and
[Custom Maestro noise model](../examples/custom_noise_model.md) for customizing
per-qubit rates, asymmetric readout, and ZZ crosstalk on the resulting
`maestro.NoiseModel`.
