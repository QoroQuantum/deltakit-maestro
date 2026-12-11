# Directional codes: the paper's results and coherent iSWAP errors

[Directional codes](https://doi.org/10.1038/s41467-026-79572-9) (Gehér, Byfield
and Ruban, *Nature Communications*, 2026) are qLDPC codes whose syndrome
extraction runs on a square grid of iSWAP couplers. The authors published the
Stim circuit of every code they benchmark, with their results
([Zenodo](https://doi.org/10.5281/zenodo.21242387), CC BY 4.0), and the
[directional code example](../examples/directional_code.md) runs the smallest
of them, the `[[48,12,4]]` code on 96 qubits. This page checks Maestro against
the paper's own logical error rate on it, and then takes a first look at how six
coherent iSWAP errors differ, in detection events, from the Pauli twirls a Stim
model would put in their place.

The circuit is the authors': an X-basis memory experiment of 4 rounds of the
rotated N2E3N2 code, compiled to iSWAP, `S` and `SQRT_X`.
Deltakit adds its SI1000 noise at p = 0.001, the lowest strength the paper
benchmarks, which gives the same detector error model as the authors' own noisy
circuit. `benchmarks/directional.py` downloads the archive and checks its
SHA-256. It ran on an Apple M4 Pro (12 cores, 10 of them used) in December 2026,
on Maestro 0.3.16 and `deltakit-maestro` 0.2.0.

In short: decoded as the paper decoded its own shots, Maestro's shots give the
paper's logical error rate. At the same gate fidelity, coherent errors that
keep one sign across the device give up to 39% more detection events than
their twirls (the residual phase adds 3.2 times what its twirl adds), random
signs give the same or fewer, and a swap-angle error gives 10% fewer.

## The paper's logical error rate

The paper sampled the `[[48,12,4]]` circuit with Stim and decoded it with
Tesseract's short beam (`tesseract-short-beam` from
`tesseract_decoder.make_tesseract_sinter_decoders_dict`), and published the
counts. Here Maestro samples the same circuit on Pauli frames, and the same
decoder, given the circuit's detector error model, decodes its shots. Any of
the 12 logical qubits wrong counts as a logical error, as in the paper:

| Shots from | Decoder | Shots | Logical errors | LEP | Per round | z |
|:---|:---|---:|---:|---:|---:|---:|
| Paper (Stim) | Tesseract short beam | 873,617 | 10,105 | 0.01157 ± 0.00011 | 0.00290 | |
| Maestro | Tesseract short beam | 30,000 | 345 | 0.01150 ± 0.00062 | 0.00289 | −0.1 |
| Maestro, same shots | BP-OSD-CS 7 | 30,000 | 1,921 | 0.0640 ± 0.0014 | 0.0164 | |
| Maestro, same shots | BP-OSD-0 | 30,000 | 3,529 | 0.1176 ± 0.0019 | 0.0308 | |

Per round is 1 − (1 − LEP)^(1/d), as in the paper. Maestro's shots give the
paper's logical error rate, 0.1 standard errors from it. Tesseract took 0.25 s
of CPU a shot.

BP-OSD, with 30 product-sum iterations and the same detector error model, fails
5.6 times as often with OSD-CS of order 7 and 10 times as often with OSD-0,
which an earlier version of the example used. Comparing with the paper takes
the paper's decoder.

## Coherent errors against their twirls

Each error goes on the `[[48,12,4]]` circuit on top of its SI1000 noise:

| Error | Unitary | Where | Angle |
|:---|:---|:---|---:|
| Conditional phase (fSim's φ) | `diag(1, 1, 1, e^{−iφ})` | after every iSWAP | φ = 0.0730 |
| Residual phase | `Rz(θ) ⊗ Rz(θ)` | after every iSWAP | θ = 0.0447 |
| Swap angle (fSim's θ) | `exp(−iδ(XX + YY)/2)` | after every iSWAP | δ = 0.0447 |
| ZZ crosstalk | `exp(−iζ ZZ/2)` | on every coupler, each moment it runs no iSWAP | ζ = 0.0200 |

Each angle is set so that the error's exact Pauli twirl, the channel with the
Pauli probabilities `|tr(P†U)|²/16`, has probability 0.001 per iSWAP, as much
as SI1000's own two-qubit noise (10⁻⁴ per coupler per moment for ZZ crosstalk).
That twirl is what a Stim model calibrated to the same gate fidelity would run.
With one sign, every error has the same angle. With random signs, each coupler
(conditional phase) or qubit (residual phase) has a sign of its own, drawn once.
The coherent circuits ran on the extended stabilizer at a pruning tolerance of
10⁻³, 2,000 shots each, and the twirls on Stim, 200,000 shots each. SI1000 alone
fires 0.06698 ± 0.00004 of the detectors.

| Error | Twirl | Coherent | Ratio | z | Added, coherent ÷ twirl | First round | At 3×10⁻⁴, z | s/shot |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Conditional phase, one sign | 0.0857 | 0.1027 | 1.199 ± 0.010 | +19.3 | 1.91 ± 0.05 | 1.11 ± 0.03 | −0.2 | 1.44 |
| Conditional phase, random signs | 0.0857 | 0.0828 | 0.967 ± 0.011 | −3.2 | 0.85 ± 0.05 | 0.93 ± 0.03 | −1.5 | 0.69 |
| Residual phase, one sign | 0.0812 | 0.1127 | 1.388 ± 0.011 | +36.9 | 3.22 ± 0.06 | 1.39 ± 0.03 | −0.6 | 0.67 |
| Residual phase, random signs | 0.0812 | 0.0812 | 1.000 ± 0.011 | −0.0 | 1.00 ± 0.06 | 0.99 ± 0.03 | −1.6 | 0.27 |
| Swap angle, one sign | 0.1065 | 0.0957 | 0.898 ± 0.010 | −10.7 | 0.73 ± 0.03 | 0.94 ± 0.03 | +1.1 | 0.15 |
| ZZ crosstalk, one sign | 0.0854 | 0.0893 | 1.046 ± 0.011 | +4.3 | 1.21 ± 0.05 | 1.08 ± 0.03 | −0.9 | 2.74 |

Twirl and Coherent are detection rates over all rounds. *Added* divides what
the coherent error adds to SI1000's detection rate by what its twirl adds, and
*First round* compares the first round's detectors alone. *At 3×10⁻⁴* reruns
each coherent circuit at the tighter tolerance, 300 shots, and gives its
distance from the run at 10⁻³ in standard errors. All six are within 1.6
(χ² = 7.2 on 6 degrees of freedom), so pruning at 10⁻³ doesn't move the
rates.

With one sign, the residual phase adds 3.2 times as many detection events as
its twirl does, and the conditional phase 1.9 times. An iSWAP carries a Z
rotation along with the state it moves, and iSWAPs that point the same way
follow one another with no gate between, so a state's rotations add up in
angle along each run, while the twirl's faults add only in probability (see
[the example](../examples/directional_code.md#why-the-twirl-falls-short)).
With random signs, the rotations cancel as often as they add: the residual
phase adds exactly what its twirl does, and the conditional phase a little
less, 0.85 ± 0.05 of it.

The swap angle goes the other way: it adds 0.73 times what its twirl adds. It
moves amplitude between `|01⟩` and `|10⟩` and leaves `|00⟩` and `|11⟩` alone,
while its twirl's XX and YY faults flip both qubits whatever their state, as
the twirl of `T1` decay does on [the qLDPC page](qldpc.md). ZZ crosstalk at
this strength adds 1.21 times its twirl's.

So at the same gate fidelity the twirl is off by a factor from 0.73 to 3.2,
in either direction, depending on the kind of error and on whether its sign
holds across the device. No single correction to a Pauli model fixes all of
them, and a gate fidelity, which is the same for all of them, can't tell them
apart.

## What this leaves out

This is a first look, not a study of coherent noise on directional codes:

- It compares detection events, not logical error rates. Detection events
  aren't logical errors: how much of a coherent excess reaches the logical
  qubits depends on the decoder and on how the faults correlate.
- It runs one code, at one strength, with every error at the same angle. Real
  couplers spread around their calibration, which lies between the one-sign
  and random-sign rows above.
- The random signs are one draw.
