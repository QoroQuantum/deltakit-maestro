# Performance

The tables below report detection-event sampling throughput (in shots per second)
on rotated surface code Z-memory experiments of `d` rounds under `SI1000(0.002)`
noise. See [Benchmarks](../benchmarks.md) for methodology, additional code
families, and accuracy comparisons against Stim and exact statevectors.

## Pauli noise

Pauli-only circuits are sampled in batches on Pauli frames. Single-thread
throughput via `compile_sampler(...).sample_detection_events()` (a pre-release
build of Maestro 0.3.16, `655dca4`; fastest of 7 runs):

| Machine | `d=3` | `d=5` | `d=7` | `d=9` |
|---|---:|---:|---:|---:|
| x86 (`c2-standard-30`, Intel Cascade Lake 3.1 GHz) | 3.61M | 549k | 196k | 142k |
| Apple M4 Pro | 14.4M | 2.60M | 608k | 445k |

For pure Pauli noise at scale, Stim samples 1.4–2.6× faster on x86 while giving
identical logical error rates (see
[Pauli noise against Stim](../benchmarks/stabilizer.md)).

Under `sinter.collect`, decoder execution accounts for a substantial share of
total runtime. On the 144-qubit `[[72,12,6]]` bivariate bicycle code
(`SI1000(0.003)`, 3 rounds, in
[Every Deltakit code family](../examples/deltakit_codes.md)), Pauli-frame
sampling takes ~42 µs per shot on the M4 Pro.

## `T1` decay

Because `T1` relaxation is not a Pauli channel, `Stabilizer` simulates it shot by
shot: with `t1=1e-3`, single-thread throughput on the Apple M4 Pro is ~23,000
shots/s at `d=3` and ~2,700 shots/s at `d=5`. By default, a single sampler
parallelizes shots across CPU cores (~45,000 shots/s at `d=3` and ~11,000 shots/s
at `d=5` on the M4 Pro); pass `max_simulators=...` to `MaestroBackend` to limit
thread count.

## Coherent noise

Coherent noise runs on `MatrixProductState` (`χ=32` by default): ~3.8 ms per shot
on the rotated `d=3` surface code on the 30-thread x86 machine above, with
Maestro 0.3.16. Because a single MPS sampler already distributes shots across
available cores, one `simulate()` or `compile_sampler()` call achieves roughly
the same throughput as multi-worker `sinter.collect`.

- **Faster `d=3` option:** on 17 qubits, Maestro's exact `Statevector` is about
  2× faster (1.9 ms/shot vs. 3.8 ms/shot). Pass
  `simulation_type=maestro.SimulationType.Statevector` to `MaestroBackend`.
- **1D chains:** repetition codes keep a small MPS bond dimension and scale to
  101 qubits at 0.91 s/shot across 30 threads (see
  [Benchmarks](../benchmarks/mps.md#beyond-a-statevector)).

## Many cores

On very wide servers (for example, 128 hardware threads), a single MPS sampler
typically saturates only 7–34 threads at once. To utilize all cores efficiently,
launch independent worker processes—each with its own `seed`—and set
`OMP_NUM_THREADS=1` (or a small thread count per worker whose product equals your
total thread count) so OpenMP thread pools do not contend:

```bash
OMP_NUM_THREADS=1 python my_sweep_worker.py
```
