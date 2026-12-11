# Directional code circuits from the paper's data

These three files are copied unchanged from the data published with:

> G. P. Gehér, D. Byfield and A. Ruban, *Directional codes for quantum LDPC
> error correction on square and hexagonal grid architectures*, Nature
> Communications (2026), https://doi.org/10.1038/s41467-026-79572-9

Source: Gehér, Byfield and Ruban, *Stim circuits and parity check matrices for
"Directional Codes: a new family of quantum LDPC codes on hexagonal- and
square-grid connectivity hardware" manuscript*, Zenodo (2026),
https://doi.org/10.5281/zenodo.21242387, file
`iswap_paper_circuits_and_data_revised.zip`. They are licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), not under this
repository's GPL.

| File | In the archive | What it is |
|---|---|---|
| `d4_r4_p-3_0_bX_v1=12_0_v2=6_8_LAYOUT1.stim` | `circuits/weight7/NNEEENN/noisy/` | The rotated N2E3N2 code [[48,12,4]]: an X-basis memory of 4 rounds, compiled to iSWAP, the single-qubit gates `S` and `SQRT_X`, resets and measurements, with SI1000 noise at p = 0.001 |
| `NNEEENN_d4_v1=12_0_v2=6_8_Hx.txt`, `..._Hz.txt` | `pcm/weight7/NNEEENN/` | Its X and Z check matrices |

`examples/example_directional_code.py` removes the noise from the circuit,
lets Deltakit add its SI1000 noise again, and checks the code it builds from
the paper's construction against the check matrices.
`benchmarks/directional.py` downloads the whole archive to compare against the
paper's results.
