# Supported circuits and gotchas

## Supported circuits

`MaestroBackend` accepts any Deltakit `Circuit` (converted via
`Circuit.as_stim_circuit()`, the only Deltakit API this package calls) or any
compatible `stim.Circuit`. Every CSS memory code family in Deltakit runs
unchanged:

- `RepetitionCode`
- `RotatedPlanarCode` and `UnrotatedPlanarCode`
- `UnrotatedToricCode`
- `BivariateBicycleCode` (qLDPC)

Besides the gates Deltakit's circuits use, Maestro runs the rest of Stim's one-
and two-qubit Clifford gates: the iSWAP family (`ISWAP`, `ISWAP_DAG`, `CXSWAP`,
`CZSWAP`, `SWAPCX`), `SQRT_XX`, `SQRT_YY`, `SQRT_ZZ` and their inverses, `XCX`
through `YCZ`, `II`, and the `C_XYZ` and `H_XY` families. Each gets its
`NoiseModel` noise once, after the whole gate, as a native gate does. `II` is an
idle, like `I`, and the Pauli twirl adds no gate noise after either.

See [Every Deltakit code family](../examples/deltakit_codes.md) for a runnable
benchmark across all of them.

Deltakit's stability experiments and `use_iswap_gates=True` compilation require
an authenticated Deltakit cloud `client`, so the offline examples omit them.
[A directional code with iSWAP gates](../examples/directional_code.md) instead
takes the iSWAP circuit its paper's authors published and uses Deltakit offline
to attach `SI1000Noise`.

## What isn't supported

- **Unsupported Stim instructions:** multi-qubit Pauli product measurements
  (`MPP`), correlated error blocks (`CORRELATED_ERROR` / `E`,
  `ELSE_CORRELATED_ERROR`), heralded channels (`HERALDED_ERASE`,
  `HERALDED_PAULI_CHANNEL_1`), classically controlled gate targets (`rec[-k]`),
  and inverted measurement targets (`M !0`) are rejected by
  `maestro.sinter.translate_stim_to_maestro`.
- **Instructions `to_qiskit` can't translate:** {func}`~deltakit_maestro.to_qiskit`
  raises `ValueError`, naming the instruction, for measurements of a Pauli
  product (`MPP`, `MXX`, `MYY`, `MZZ`), `MPAD`, the Pauli product rotations `SPP`
  and `SPP_DAG`, heralded channels (they add bits to the measurement record),
  gates controlled by a measurement record (`rec[-k]`) or a sweep bit, and
  inverted measurement targets (`M !0`). It drops every other noise channel,
  `CORRELATED_ERROR` included (see
  [Qiskit export and read-back](qiskit.md#what-the-circuit-keeps-and-drops)).
- **Seeded `sinter.collect`:** use `compile_sampler(..., seed=...)` or
  `simulate(..., seed=...)` when you need exact shot-by-shot reproducibility
  (see [Seeds](sampling.md#seeds)).

## Gotchas

- **Import Deltakit before PyMatching.** Importing `pymatching` 2.4 before
  `deltakit.explorer` causes Deltakit's native circuit builders to fail with
  `RuntimeError: Caught an unknown exception!`. Once `deltakit.explorer` has been
  imported, `pymatching` can be imported safely in any order.
- **Don't mix separate Deltakit Stim conversions.**
  `PyMatchingDecoder.construct_decoder_and_stim_circuit()` orders gates and
  detectors differently from `circuit.as_stim_circuit()`. Always build decoders
  from `sampler.task.detector_error_model` or
  `as_sinter_task(...).detector_error_model`.
- **Pass `seed=` to sampling calls, not `MaestroBackend`.**
  `MaestroBackend(seed=...)` raises `ValueError` so multi-worker `sinter.collect`
  runs never accidentally share the same random stream across workers.
- **Pass `deltakit_stim.Circuit` to `Circuit.from_stim_circuit()`.** When using
  Deltakit to add noise to a circuit built in Stim, Deltakit's
  `Circuit.from_stim_circuit()` expects its own `deltakit_stim.Circuit` class
  from Deltakit 0.9 on. Passing an upstream `stim.Circuit` to Deltakit 0.9.0 or
  0.10.2 silently returns an empty circuit—convert via
  `deltakit_stim.Circuit(str(circuit))` instead. Deltakit 0.8 has no Stim fork
  and reads a `stim.Circuit` directly.

## Versions and dependencies

- **Python & OS:** Python 3.10 or later (matching Deltakit's supported range of
  3.10–3.15 across current releases) on macOS and Linux. CI tests Python 3.10
  through 3.14.
- **Core dependencies:** `numpy>=2.0`, `deltakit>=0.8.0`,
  `qoro-maestro[sinter]>=0.3.16,<0.4.0`, `stim>=1.14`, and `sinter>=1.16`.
  (`stim` and `sinter` are declared directly because Deltakit 0.9+ ships its own
  `deltakit-stim` fork rather than upstream `stim`.)
- **Optional `qiskit` extra:** installs `qiskit>=2.0`, which only
  {func}`~deltakit_maestro.to_qiskit` needs. Without it the rest of the package
  works, and `to_qiskit` raises `ImportError` with the command to install it.
- **Optional `examples` extra:** installs `pymatching` and `ldpc` (for BP-OSD /
  BP-LSD qLDPC decoding, which `deltakit-explorer` stopped bundling in 0.9.2).
- **Deltakit compatibility notes:** CI tests Deltakit `0.8.0`, `0.9.0`, and
  `0.10.2` pinned to the subpackage versions each release shipped with, plus the
  latest Deltakit across all tested Python versions. If you use Deltakit 0.9+,
  ensure `deltakit-stim>=0.2.4` is installed (the default resolved by `pip`);
  earlier `deltakit-stim` builds crash when imported alongside upstream `stim`
  ([deltakit#310](https://github.com/Deltakit/deltakit/issues/310)).
