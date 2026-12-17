# Changelog

## [Unreleased]

Two new functions, `to_qiskit` and `result_from_counts`, and one fix, for
classically controlled gates; the rest of the package is the same as 0.2.0.

- `to_qiskit(circuit, barriers="round")` converts a Deltakit or Stim circuit into
  the noiseless Qiskit circuit to hand to a device simulator or to hardware,
  which then supplies the noise. Classical bit `k` is Stim measurement record
  `k`. It translates every one- and two-qubit Clifford gate of Stim, and resets
  and measurements in the Z, X and Y bases; drops noise channels, idles and
  annotations; and raises `ValueError`, naming the instruction, for what it
  can't translate (`MPP`, heralded channels, `rec[-k]` controls and the like).
  `barriers` chooses the schedule that runs: `"round"` puts a barrier after each
  block of measurements and resets, `"tick"` one at every Stim `TICK`, and
  `"none"` leaves the device compiler free. It needs Qiskit, which is a new
  optional extra: `pip install "deltakit-maestro[qiskit]"`.
- `result_from_counts(circuit, counts, bit_order=...)` reads the counts of such a
  run back into a `SimulationResult` with the measurements, detection events and
  observable flips. `bit_order` is required: `"qiskit"` when classical bit 0 is
  the rightmost character of a key, `"maestro"` when it is the leftmost.
- Both functions are in the API reference, under "Qiskit export and read-back".
  The `test` extra now installs Qiskit.
- The noise helpers (`strip_gate_noise`, `noise_params_from_stim`,
  `pauli_twirl_circuit`, `build_noise_model`) and the `MaestroBackend` methods
  that take a circuit raise `ValueError` on a gate controlled by a measurement
  record or sweep bit, such as `CX rec[-1] 0`. They read such a target as a
  qubit: `rec[-1]` as qubit −1, so `strip_gate_noise` could remove the noise
  after the gate as 1-qubit gate noise, and `sweep[1]` as qubit 1, so
  `build_noise_model` could put two-qubit noise on a pair that never
  interacts. Maestro doesn't run these gates, so no Maestro simulation used
  those results.
- The directional code example runs its paper's own circuit. Gehér, Byfield
  and Ruban published the Stim circuits behind their results (Zenodo, CC BY
  4.0), and the example copies the `[[48,12,4]]` one and its check matrices
  into `examples/data/directional_codes/`, with their attribution. The code
  the example builds from the paper's construction has the same Tanner graph as
  the authors' check matrices, and Deltakit's SI1000 noise on the authors'
  noiseless circuit gives back their detector error model exactly. The example
  then puts a coherent error after every one of the circuit's 1,344 iSWAPs (a
  conditional phase, or a residual phase with one sign or with random signs)
  and runs it on `ExtendedStabilizer` against its exact Pauli twirl on Stim.
- This corrects the version of the example on `main` since 0.2.0. It compiled
  the circuit itself, at twice the depth of the authors', put `Rz(0.28)` on two
  qubits, and reported 47% more detection events than the twirl and 1.91 times
  its logical error rate. Those numbers belong to that compilation, whose extra
  single-qubit gates gave the rotations more to add up across, not to the
  paper's circuit. It called a static rotation "drift". And it decoded with
  BP-OSD, which on this circuit fails about ten times as often as the paper's
  decoder: that, more than the simulation, kept its numbers from the
  paper's.
- A new benchmark, `benchmarks/directional.py`, with its page "Directional
  codes". Maestro's shots of the authors' circuit, decoded with Tesseract as
  the paper's were, give the paper's logical error rate (0.0115 ± 0.0006
  against 0.0116, z = −0.1), and BP-OSD fails 5 to 10 times as often on the
  same shots. It also takes a first look at six coherent iSWAP errors, each
  with the same gate fidelity as its Pauli twirl: those that keep one sign
  across the device give 20–39% more detection events than their twirls, with
  random signs they give the same or fewer, and a swap-angle error gives 10%
  fewer. It needs `tesseract-decoder`, which the package doesn't.
- The coherent noise benchmarks gain a section, "Not a stronger Pauli twirl",
  and `benchmarks/coherent.py` a `fitted` part behind it. The page said that,
  round by round, coherent noise acts like Pauli noise a few percent stronger,
  whose excess compounds with distance. It doesn't: a twirl strengthened until
  it fires as many detection events as coherent noise gives more logical errors
  than coherent noise, at every point, and by more the larger the code. Coherent
  noise has 93–95% of its logical errors on the rotated d=3 code and 63% on the
  d=15 repetition code, and the fitted twirl's Λ is below coherent noise's where
  the nominal twirl's is above it. Decoding the fitted twirl with its own
  detector error model doesn't close the gap. The README and the When to use
  page say so.
- The matrix product state benchmarks ran again on the Maestro 0.3.16 release,
  and one result changed. With Pauli noise, coherent noise and `T1` decay
  together on the rotated d=3 code (SI1000(0.005), `t1=0.005`), 0.3.16 agrees
  with the exact statevector at the default χ=32. The pre-release build they
  were first measured on needed χ=48, and at χ=32 gave 9% too many detection
  events. The 0.2.0 docs reported that, and the 0.2.0 entry below repeats it;
  it doesn't hold for the release. The Bond dimension and Matrix product state
  pages now say so. Every other result reproduced.
- On Maestro 0.3.16 a coherent shot of the rotated d=3 code takes 3.8 ms on the
  matrix product state, where the pre-release build took 9.6 ms. The exact
  statevector, at 1.9 ms, is now about twice as fast on that code, not five
  times; the Performance, When to use and Matrix product state pages give the
  new times. The times on repetition codes didn't change.
- The benchmark pages name the Maestro build each ran on: a pre-release build
  of 0.3.16 (`655dca4`) for most of them, the branch of the pull request that
  added the extended stabilizer's pruning for that page, 0.3.15 for the coherent
  sweep, and the 0.3.16 release for the matrix product state. These are the
  builds the 0.2.0 entry's "with Maestro 0.3.16" refers to.
- The coherent noise notebook ran again on Maestro 0.3.16, and the Coherent
  noise and Bond dimension pages quote its new numbers. On 0.3.16 coherent noise
  on the rotated d=3 code holds from χ=16, so the notes `example_bond_dimension.py`
  prints, and its page, no longer say χ=16 is still a little high.
- A new runnable example, `examples/example_extended_stabilizer.py` (with its
  page "Extended stabilizer beyond a statevector" and a smoke test in
  `tests/test_examples.py`), demonstrates validating
  `extended_stabilizer_amplitude_tolerance` against exact `Statevector` on `d=3`
  and running small coherent errors (`noise_type='full'`) on the 49-qubit `d=5`
  rotated surface code against its Pauli twirl.
- Documentation and example polish:
  - Added `figures/coherent_fitted.png` (from `benchmarks/plot.py`) to
    illustrate the nominal vs. detection-matched Pauli twirl bracketing
    coherent noise, fixed the label overlap in `figures/mps_chi.png`, and
    embedded `figures/stabilizer_speed.png` on the Pauli noise benchmark page.
  - Updated stale Maestro 0.3.15 numbers in the Coherent noise calibration table
    and the stale "5× faster" Statevector note on the Simulation types page,
    aligned percentage-increase vs. underestimate wording across benchmark
    summaries, separated detection-rate and LEP χ² checks on the MPS page, and
    standardized `LEP` terminology across examples.
  - Fixed `examples/example_custom_noise_model.py` so the hot data qubit and
    syndrome ancilla are identified dynamically from the compiled circuit rather
    than hardcoded (the previous indices `0` and `2` had data and ancilla roles
    swapped), and made `examples/example_noise_modes.py` display the effective
    `NoiseModel` layers in `coherent` mode.
  - Clarified the exact coherent over-rotation unitary, process vs. average
    infidelity, fixed-axis `set_coherent_rotation`, calibrated vs. uncalibrated
    DEMs for custom `NoiseModel`s, 2D MPS limits, and GPU `T1` scope in the
    guide, and added `CITATION.cff`.

## [0.2.0]

- Requires `qoro-maestro>=0.3.16`, which runs the rest of Stim's one- and
  two-qubit Clifford gates (the iSWAP family among them) and has the extended
  stabilizer's pruning settings.
- A new example, `examples/example_directional_code.py`, with its page "A
  directional code with iSWAP gates". It builds the rotated N2E3N2 directional
  code `[[48,12,4]]` of Gehér, Byfield and Ruban (Nat. Commun. 2026) on 96 qubits
  from the paper's construction, with no Deltakit code class. It compiles the
  CXSWAP and CZSWAP gates to iSWAP in Stim and has Deltakit add SI1000 noise. It
  then runs the circuit on Pauli frames against Stim, and with `T1` decay shot by
  shot against its Pauli twirl, decoded alike with BP-OSD.
- Stim's `II` is an idle, like `I`: the decoder's twirl adds no noise after it,
  `strip_gate_noise` doesn't count noise after it as gate noise, and the
  `NoiseModel`'s two-qubit depolarizing isn't set for its pairs. Maestro runs
  `II` as an idle from 0.3.16.
- The Supported circuits page lists the Stim gates Maestro 0.3.16 adds, and
  gains a gotcha: Deltakit's `Circuit.from_stim_circuit` needs a
  `deltakit_stim.Circuit`, and given a `stim.Circuit` returns an empty circuit.
- A "When to use Maestro" page opens the guide, and the README gains a short
  "When to use it" section: deltakit-maestro is for noise that isn't a Pauli
  channel (coherent over-rotations, `T1` decay, hardware-shaped noise models),
  and for measuring what its Pauli twirl misses. For Pauli noise alone, Stim is
  faster on x86.
- A Benchmarks section in the documentation, with the scripts behind it and
  their results in `benchmarks/`:
  - Coherent noise on the matrix product state against its Pauli twirl on
    Stim, decoded alike (`benchmarks/coherent.py`). The twirl underestimates
    the logical error rate by 17–40% on the rotated d=3 surface code, most at
    the weakest noise, and on repetition codes by more the larger the code, up
    to 45% at d=15: it overstates the error-suppression factor Λ by about the
    6–9% excess of detection events.
  - Pauli noise plus a small coherent part on Maestro's extended stabilizer,
    pruned with `extended_stabilizer_amplitude_tolerance`
    (`benchmarks/extended.py`; needs Maestro 0.3.16): against an exact
    statevector on the rotated d=3 code, and against its Pauli twirl on
    surface codes up to d=7 (97 qubits) and the [[72,12,6]] bivariate bicycle
    code (144 qubits), past what a statevector or an MPS holds. A coherent
    part a quarter the size of SI1000(0.002)'s gate noise gives 5–9% more
    detection events than its twirl, and at d=5 at least 16% more logical
    errors. Measured on a `c4-standard-32`.
  - `T1` decay on Maestro's stabilizer, shot by shot, against its Pauli twirl
    on the [[72,12,6]] and [[144,12,12]] bivariate bicycle codes (144 and 288
    qubits), decoded alike by BP-LSD (`benchmarks/qldpc.py`, with the decoder
    chosen by `benchmarks/qldpc_decoders.py`). The twirl gives 6–9% more
    detection events in the first round, while the data qubits are in |0⟩,
    under 1% more over all rounds, and the same logical error rates within
    sampling error. `benchmarks/common.py` gains Sinter decoders for `ldpc`'s BP-OSD and
    BP-LSD that Maestro's sampler can compile.
  - Pauli noise on Maestro's stabilizer against Stim, as a correctness check:
    logical error rates under `sinter.collect` on the rotated surface code, d=3
    to 7, under Deltakit's SI1000, SD6 and Toy noise, agree at all 54 points.
    For Pauli noise alone, Stim samples detection events 1.4–2.6× faster on
    one thread of an x86 machine; on Apple Silicon the two are even.
  - Maestro's matrix product state against an exact statevector under coherent
    noise and `T1` decay, and against Stim under Pauli noise as a correctness
    check; its convergence in the bond dimension; and its cost against a
    statevector's on repetition codes past what a statevector can hold.
  - Measured on a Google Cloud `c2-standard-30` (Intel Cascade Lake) with
    Maestro 0.3.16.
- The Bond dimension page says that coherent noise with `T1` decay needs more
  than the default χ=32 on the rotated d=3 code: with SI1000(0.005) and
  `t1=0.005` it needs χ=48, and at χ=32 gives 9% too many detection events.
- The README, the Simulation types page and the Performance page no longer
  say Pauli frames are as fast as Stim: Stim is faster on x86, and the two are
  even on Apple Silicon. The Performance page gives Maestro's own speed on
  both, without Stim's, and a new section says how to run several samplers on
  a large machine.
- The Bond dimension page, `example_bond_dimension.py` and the coherent noise
  notebook cover the codes the docs check the matrix product state on: the
  rotated d=3 surface code and repetition codes. The table of other codes, and
  the unrotated d=3 code in the example, are gone.
- The README opens with what the package is for and what it measures, says
  where coherent noise is practical, and installs from PyPI
  (`pip install deltakit-maestro`) rather than from a clone. It gains PyPI,
  Python, Tests and Docs badges.
- CI tests Deltakit 0.8.0, 0.9.0 and 0.10.2 as released: a new job pins each to
  the subpackages it shipped with, from `.github/constraints/`. The docs said
  these versions were tested, but Deltakit 0.8.0 and 0.9.0 only set minimums
  for their subpackages, so installing either one got today's subpackages. All
  three pass. Deltakit 0.9.0 shipped with `deltakit-stim` 0.2.0, which crashes
  once Stim is imported too (deltakit#310), so its job uses 0.2.4, the first
  fixed release. The docs now say so.

## [0.1.2]

- Requires `qoro-maestro>=0.3.15`. From 0.3.15, Maestro's `Statevector` and
  `MatrixProductState` on the QCSim and Qiskit Aer engines run `T1` decay as
  amplitude damping, one branch drawn each shot, where they reset the qubit to
  |0⟩ before. The decoder's detector error model now twirls `T1` as amplitude
  damping on those types, including the `MatrixProductState` picked
  automatically for coherent noise; it twirled a reset there before, which
  dephases about twice as fast. `Stabilizer`, the GPU and QuEST engines and the
  other pure-state types still reset the qubit, and their twirl is unchanged.
- Declares `stim>=1.14` and `sinter>=1.16`, which it imports. They came only
  through `qoro-maestro[sinter]`, since Deltakit uses its own Stim fork
  (`deltakit-stim`) from 0.9.0. Sinter 1.14 needs `numpy<2`, and with Sinter
  1.15 `sinter.collect` fails on the numpy error counts Maestro reports. The
  test suite passes on Stim 1.14 with Sinter 1.16.
- The documentation is measured on Maestro 0.3.15: the example notebook is run
  again, since seeded noise on the matrix product state is drawn differently,
  and the guide's figures, the bond dimension table and the performance page
  follow it. Coherent noise gives 12–19% more detection events than its twirl
  in this run, where the 0.3.14 run gave 11–16%. The docs no longer say that
  Deltakit installs `ldpc`: `deltakit-explorer` dropped it in 0.9.2, and the
  `examples` extra installs it.

## [0.1.1]

- No upper bound on Python of its own: `requires-python` is now `>=3.10`, and
  Deltakit's own metadata sets the ceiling. 0.1.0 capped it at `<3.14`, which
  followed Deltakit 0.8 and 0.9; Deltakit 0.10.0 and 0.10.1 support 3.10 to
  3.14, and 0.10.2 supports 3.11 to 3.15. The test suite passes on 3.14, and CI
  now tests it.
- `examples/example_custom_noise_model.py`: build a custom `maestro.NoiseModel`
  from a Deltakit SI1000 circuit (a hot qubit and coupler, asymmetric readout,
  directed coherent over-rotations and ZZ crosstalk) and sample it with
  `MaestroCompiledSampler` and `sinter.collect`.
- A documentation site, at
  [qoroquantum.github.io/deltakit-maestro](https://qoroquantum.github.io/deltakit-maestro/),
  built with Sphinx: the README's overview, a guide, the example notebook with
  its plots, each example script with the output of a run made by the build, an
  API reference from the docstrings, and this changelog. The guide holds what
  the README used to cover in depth: the noise modes, the decoder's detector
  error model, coherent noise, the bond dimension, performance and gotchas. The
  Docs workflow builds the site on every pull request, failing on any Sphinx
  warning or failing example, and publishes it from `main`.
  `pip install -e ".[docs,examples]"` installs what the build needs, and the
  README and the PyPI Documentation link point at the site.

## [0.1.0]

First release.

- `MaestroBackend` adapter for Riverlane Deltakit QEC circuits and Stim circuits over `maestro.sinter`.
- Every run is simulated by Maestro (`qoro-maestro>=0.3.14`), with the simulation type
  picked from the noise:
  - Pauli-only and noiseless runs on `Stabilizer`, which samples them on Pauli frames.
  - T1 decay without coherent noise on `Stabilizer`, shot by shot (T1 is not a Pauli
    channel).
  - Coherent over-rotations on `MatrixProductState` (MPS).
  - An explicit `simulation_type` overrides the choice. The chosen type is pinned
    (`fixed_backend=True`), so Maestro does not swap it for Pauli frames; pass
    `fixed_backend=False` to allow that.
- Shots come back in random order, so any slice of them is a fair sample.
- Noise model translation:
  - Extracts gate noise, idle noise, reset noise, and readout errors from Deltakit circuits.
  - Supports Pauli twirling of coherent channels and hardware noise layers for detector error model (DEM) generation.
- Sinter integration:
  - `as_sinter_task` produces Sinter-compatible tasks with matched DEMs and JSON metadata.
  - `sinter_decoders` provides configured decoders (including PyMatching).
  - `compile_sampler` for direct sampling of detection events and observable flips.
- Source distribution packaging includes the full test suite and examples, verified with `scripts/verify_dist.py`.
- Supports Python 3.10 to 3.13 on macOS and Linux.

