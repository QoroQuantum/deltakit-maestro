# Benchmarks

Accuracy, convergence, and scaling studies on Deltakit QEC memory experiments
run through `deltakit-maestro` and verified against independent references
(Stim or exact statevector simulation):

| Study | Noise model | Maestro simulator | Codes & scale | Key finding |
|---|---|---|---|---|
| **[Coherent noise vs. Pauli twirl](benchmarks/coherent.md)** | Coherent over-rotations vs. nominal & fitted twirls | `MatrixProductState` (`χ=32`) | Rotated `d=3` surface code; repetition codes `d=3..15` | Coherent noise produces **17–40% more** logical errors than its Pauli twirl on `d=3` surface code and up to **45% more** on `d=15` repetition code; a detection-matched twirl overestimates them by **58%** instead |
| **[Extended stabilizer](benchmarks/extended.md)** | Pauli + small coherent (`p/4`) | `ExtendedStabilizer` (pruned) | Surface codes `d=3, 5, 7` (97q); `[[72,12,6]]` BB (144q) | Matches exact statevector at `d=3`; coherent noise produces **5–9% more** detection events and **≥16% more** logical errors at `d=5` than its Pauli twirl |
| **[Directional codes](benchmarks/directional.md)** | `SI1000`; coherent iSWAP errors vs. their exact twirls | `Stabilizer` (Pauli frames), `ExtendedStabilizer` (pruned) | The paper's own `[[48,12,4]]` circuit (96q) | With the paper's decoder, reproduces its logical error rate (`z = −0.1`); at the same gate fidelity, coherent phases of one sign give **20–39% more** detection events than their twirls, random signs the same or fewer, and a swap-angle error **10% fewer** |
| **[`T1` decay on qLDPC codes](benchmarks/qldpc.md)** | Pauli + `T1` relaxation vs. twirl | `Stabilizer` (shot by shot) | `[[72,12,6]]` (144q) and `[[144,12,12]]` (288q) BB | Twirl fires **6–9%** more first-round detectors, **<1%** more overall, and matches logical error probabilities within uncertainty |
| **[Matrix product state](benchmarks/mps.md)** | Pauli, coherent, and `T1` | `MatrixProductState` | Rotated `d=3` surface code; repetition codes up to `d=51` (101q) | Matches Stim (Pauli) and exact statevector (coherent/`T1`); scales to 101 qubits at 0.91 s/shot |
| **[Pauli noise against Stim](benchmarks/stabilizer.md)** | `SI1000`, `SD6`, `Toy` Pauli | `Stabilizer` (Pauli frames) | Rotated surface codes `d=3, 5, 7` (54 configurations) | Matches Stim at all 54 points (`χ² = 56.2` on 54 d.o.f.); Stim is 1.4–2.6× faster on x86 |

```{toctree}
:hidden:

benchmarks/coherent
benchmarks/extended
benchmarks/directional
benchmarks/qldpc
benchmarks/mps
benchmarks/stabilizer
```

## How they were run

Unless noted on an individual page, benchmarks ran on an otherwise idle Google
Cloud `c2-standard-30` virtual machine (Intel Xeon Cascade Lake, 3.1 GHz, 15
cores / 30 threads, 120 GB RAM, Debian 12) in November 2026; the 600,000-shot
coherent sweep ran on an `n2d-highcpu-128` (128 threads) and the extended
stabilizer study on a `c4-standard-32` (32 threads). Software stack:
`deltakit-maestro` 0.1.2 (and 0.2.0 for the re-run Matrix product state page),
`deltakit` 0.10.2, `stim` 1.16.0, `sinter` 1.16.0, `pymatching` 2.4.0, and
Python 3.12. Most pages ran on pre-release builds of
Maestro 0.3.16, from commits the release contains: `655dca4` on `main`, and for
the extended stabilizer the branch of the pull request that added its pruning.
The coherent sweep ran on Maestro 0.3.15. The matrix product state page ran
again on the 0.3.16 release: one accuracy result changed (see [Matrix product
state](benchmarks/mps.md)), and the MPS runs the surface code faster. The
directional codes page ran on an Apple M4 Pro laptop (12 cores, 10 of them
used) in December 2026, on the Maestro 0.3.16 release and `deltakit-maestro`
0.2.0. Every circuit is a Deltakit Z-basis memory experiment compiled with
Deltakit's noise models and converted via `as_stim_circuit()`, except on the
directional codes page, which runs its paper's published circuits with
Deltakit's noise.

Every comparison uses independent random samples, so two runs agree when their
difference lies within combined sampling uncertainty. Results are reported with
standard errors and `z`-scores (difference divided by combined standard error;
~95% of `z`-scores from identical distributions fall within `±2`). Logical error
probability (LEP) is the fraction of shots mispredicted by the decoder using the
task's detector error model (`pymatching` on topological codes, `ldpc` BP-OSD or
BP-LSD on bivariate bicycle codes, Tesseract on directional codes).

## Reproducing them

The scripts are in
[benchmarks/](https://github.com/QoroQuantum/deltakit-maestro/tree/main/benchmarks)
in the repository, with the results quoted here:

```bash
pip install -e ".[examples]" matplotlib    # from the repository root
python benchmarks/stabilizer_speed.py      # throughput against Stim, ~10 min
python benchmarks/stabilizer_ler.py        # logical error rates against Stim, ~3 min
python benchmarks/mps.py                   # MPS against statevector and Stim, ~2 hours
OMP_NUM_THREADS=1 WORKERS=120 python benchmarks/coherent.py   # coherent against twirl, ~2½ hours on 128 threads
OMP_NUM_THREADS=1 WORKERS=32 python benchmarks/extended.py    # extended stabilizer, ~4½ hours on 32 threads
OMP_NUM_THREADS=1 python benchmarks/qldpc_decoders.py         # decoders for the qLDPC codes, ~1¼ hours
OMP_NUM_THREADS=1 python benchmarks/qldpc.py rates            # T1 against twirl, detection events, ~1¾ hours
OMP_NUM_THREADS=1 WORKERS=30 python benchmarks/qldpc.py logical  # and logical error rates, ~5 hours
pip install tesseract-decoder && OMP_NUM_THREADS=1 WORKERS=10 python benchmarks/directional.py  # ~2 hours on 10 cores
python benchmarks/plot.py                  # the figures on these pages
python benchmarks/tables.py                # the tables on these pages
```

Each script writes `benchmarks/results/<name>.json` with the machine and the
library versions it ran on. Timings need an otherwise idle machine; accuracy
doesn't.
