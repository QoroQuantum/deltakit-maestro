# SPDX-FileCopyrightText: 2026 Qoro Quantum
# SPDX-License-Identifier: GPL-3.0-or-later

"""Directional codes: the paper's own circuit and result, and coherent iSWAP errors.

Gehér, Byfield and Ruban (Nat. Commun. 2026) published the Stim circuits of
every code they benchmark and their sinter results (Zenodo,
https://doi.org/10.5281/zenodo.21242387, CC BY 4.0). This script downloads the
archive once into benchmarks/data/ and uses its rotated N2E3N2 code [[48,12,4]]
(96 qubits, 4 rounds, compiled to iSWAP) with the paper's SI1000 noise at
p=0.001, the lowest it benchmarks.

``paper``
    Maestro's Pauli frames on the authors' circuit, decoded with Tesseract's
    short beam as the paper's shots were, against the paper's own result; and
    the same shots with BP-OSD, which an earlier version of the example used.
    Also checks that Deltakit's SI1000 noise on the circuit's gates gives back
    the authors' noisy circuit.
``errors``
    Coherent iSWAP errors on every coupler, each with a Pauli twirl of
    probability 0.001 per iSWAP (ZZ crosstalk: 1e-4 per coupler per moment),
    on the pruned ExtendedStabilizer against their exact twirls on Stim:
    detection rates, each checked at a tighter pruning tolerance.

    pip install tesseract-decoder
    OMP_NUM_THREADS=1 WORKERS=10 python benchmarks/directional.py          # both parts
    OMP_NUM_THREADS=1 WORKERS=10 python benchmarks/directional.py paper    # one

The coherent errors and their twirls are built by
examples/example_directional_code.py. Writes
benchmarks/results/directional_<part>.json.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "examples"))
import example_directional_code as ex

# isort: split
import argparse
import concurrent.futures as cf
import csv
import hashlib
import io
import json
import math
import multiprocessing
import os
import time
import urllib.request
import zipfile

import numpy as np
import stim
from common import BpOsd, proportion, save, z_score

from deltakit_maestro import MaestroBackend

WORKERS = int(os.environ.get("WORKERS", os.cpu_count() or 1))
SEED = 2026

ZENODO = (
    "https://zenodo.org/records/21242387/files/iswap_paper_circuits_and_data_revised.zip?download=1"
)
ARCHIVE_SHA256 = "e3f861208c02d25285ffb795df14338c297c33008c7bb58896b1bba253a698aa"
DATA = pathlib.Path(__file__).resolve().parent / "data"
ROOT = "iswap_paper_circuits_and_data_revised/"
CIRCUIT = ROOT + "circuits/weight7/NNEEENN/noisy/d4_r4_p-3_0_bX_v1=12_0_v2=6_8_LAYOUT1.stim"
PAPER_RESULTS = ROOT + "csv/directional_codes/directional_codes_N2E3N2.csv"
PAPER_DECODER = "tesseract-short-beam"
BPOSD = {  # on the same shots: osd0 is what an earlier version of the example used
    "BP-OSD-0": {"max_iter": 30, "bp_method": "product_sum", "osd_method": "osd0"},
    "BP-OSD-CS 7": {
        "max_iter": 30,
        "bp_method": "product_sum",
        "osd_method": "osd_cs",
        "osd_order": 7,
    },
}

SHOTS_PAPER = 30_000
SHOTS_DETECTION = 2_000  # ExtendedStabilizer shots for each error's detection rate
SHOTS_CHECK = 300  # ... and at CHECK_TOLERANCE
SHOTS_TWIRL = 200_000
SHOTS_BASELINE = 1_000_000  # SI1000 alone, on Stim
CHECK_TOLERANCE = 3e-4

TWIRLED = ex.TWIRLED
ZZ_TWIRLED = 1e-4
ERRORS = {  # label: (kind, angle, signs)
    "conditional phase, one sign": ("conditional_phase", ex.CPHASE, "same"),
    "conditional phase, random signs": ("conditional_phase", ex.CPHASE, "random"),
    "residual phase, one sign": ("residual_phase", ex.RESIDUAL, "same"),
    "residual phase, random signs": ("residual_phase", ex.RESIDUAL, "random"),
    "swap angle, one sign": ("swap_angle", 2 * math.acos((1 - TWIRLED) ** 0.25), "same"),
    "ZZ crosstalk, one sign": ("zz", 2 * math.asin(math.sqrt(ZZ_TWIRLED)), "same"),
}


# -----------------------------------------------------------------------------
# The paper's data
# -----------------------------------------------------------------------------


def archive() -> zipfile.ZipFile:
    """The paper's Zenodo archive, downloaded once and checked."""
    path = DATA / "iswap_paper_circuits_and_data_revised.zip"
    if not path.exists():
        DATA.mkdir(parents=True, exist_ok=True)
        print(f"downloading {ZENODO}", flush=True)
        urllib.request.urlretrieve(ZENODO, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != ARCHIVE_SHA256:
        raise RuntimeError(f"{path} has sha256 {digest}, expected {ARCHIVE_SHA256}")
    return zipfile.ZipFile(path)


def authors_circuit() -> stim.Circuit:
    """The authors' noisy [[48,12,4]] circuit, from the archive."""
    with archive() as z:
        return stim.Circuit(z.read(CIRCUIT).decode())


def paper_result(d: int = 4, n: int = 48, p: float = 0.001) -> dict:
    """The paper's sinter row for the [[n,12,d]] N2E3N2 code at physical error rate p."""
    with archive() as z:
        rows = csv.DictReader(io.StringIO(z.read(PAPER_RESULTS).decode()), skipinitialspace=True)
        for row in rows:
            meta = json.loads(row["json_metadata"])
            if meta["d"] == d and meta["n"] == n and math.isclose(meta["p"], p):
                return {
                    "shots": int(row["shots"]),
                    "errors": int(row["errors"]),
                    "decoder": row["decoder"].strip(),
                    "metadata": meta,
                }
    raise LookupError((d, n, p))


# -----------------------------------------------------------------------------
# Sampling and decoding, chunked over a process pool
# -----------------------------------------------------------------------------

_DECODER: dict[tuple[str, str], object] = {}


def _decode_chunk(decoder: str, dem_text: str, dets: np.ndarray, obs: np.ndarray) -> int:
    """Failures of one decoder, Tesseract's short beam or a BPOSD entry, on one chunk of shots."""
    from tesseract_decoder import make_tesseract_sinter_decoders_dict

    key = (decoder, dem_text)
    if key not in _DECODER:
        _DECODER.clear()
        factory = (
            make_tesseract_sinter_decoders_dict()[decoder]
            if decoder == PAPER_DECODER
            else BpOsd(**BPOSD[decoder])
        )
        _DECODER[key] = factory.compile_decoder_for_dem(dem=stim.DetectorErrorModel(dem_text))
    packed = np.packbits(dets.astype(np.uint8), axis=1, bitorder="little")
    predicted = _DECODER[key].decode_shots_bit_packed(bit_packed_detection_event_data=packed)
    predicted = np.unpackbits(predicted, axis=1, bitorder="little")[:, : obs.shape[1]]
    return int(np.any(predicted.astype(bool) != obs, axis=1).sum())


def failures(
    pool,
    dem: stim.DetectorErrorModel,
    dets: np.ndarray,
    obs: np.ndarray,
    decoder: str = PAPER_DECODER,
) -> int:
    text, chunk = str(dem), 100
    jobs = [
        pool.submit(_decode_chunk, decoder, text, dets[i : i + chunk], obs[i : i + chunk])
        for i in range(0, len(dets), chunk)
    ]
    return sum(job.result() for job in jobs)


def _coherent_chunk(extended: str, clifford: str, shots: int, tolerance: float, seed: int):
    start = time.perf_counter()
    dets, obs = ex.coherent_detection_events(
        extended, stim.Circuit(clifford), shots, tolerance, seed
    )
    return dets, obs, time.perf_counter() - start


def coherent(pool, extended: str, clifford: stim.Circuit, shots: int, tolerance: float, seed: int):
    """ExtendedStabilizer detection events, observables and CPU seconds per shot."""
    chunk = max(1, min(25, math.ceil(shots / WORKERS)))
    jobs = [
        pool.submit(
            _coherent_chunk, extended, str(clifford), min(chunk, shots - i), tolerance, seed + i
        )
        for i in range(0, shots, chunk)
    ]
    parts = [job.result() for job in jobs]
    dets = np.concatenate([p[0] for p in parts])
    obs = np.concatenate([p[1] for p in parts])
    return dets, obs, sum(p[2] for p in parts) / shots


# -----------------------------------------------------------------------------
# Errors
# -----------------------------------------------------------------------------


def with_zz_crosstalk(circuit: stim.Circuit, angle: float) -> tuple[str, stim.Circuit]:
    """An always-on ZZ coupling exp(-i angle ZZ/2) on every coupler for every
    moment it isn't running an iSWAP, and its twirl."""
    couplers = sorted(
        {
            tuple(sorted(t.value for t in group))
            for inst in circuit.flattened()
            if inst.name == "ISWAP"
            for group in inst.target_groups()
        }
    )
    twirl_args = ex.twirl_channel("zz", angle)
    extended, twirled, busy = [], stim.Circuit(), set()
    for inst in circuit.flattened():
        if inst.name == "TICK":
            for a, b in couplers:
                if (a, b) not in busy:
                    extended += ex.error_text("zz", angle, a, b)
                    twirled.append("PAULI_CHANNEL_2", [a, b], twirl_args)
            busy = set()
        elif inst.name == "ISWAP":
            busy |= {tuple(sorted(t.value for t in g)) for g in inst.target_groups()}
        extended.append(str(inst))
        twirled.append(inst)
    return "\n".join(extended), twirled


def build(circuit: stim.Circuit, label: str) -> tuple[str, stim.Circuit]:
    kind, angle, signs = ERRORS[label]
    if kind == "zz":
        return with_zz_crosstalk(circuit, angle)
    return ex.with_iswap_errors(circuit, kind, angle, signs, seed=SEED)


def noisy_circuit() -> stim.Circuit:
    """The authors' [[48,12,4]] circuit, its noise added again by Deltakit."""
    return ex.with_si1000(authors_circuit().without_noise(), ex.P)


def rates(dets: np.ndarray, first: list[int]) -> dict:
    every, first_round = dets.mean(1), dets[:, first].mean(1)
    se = lambda v: float(v.std(ddof=1) / math.sqrt(len(v)))
    return {
        "shots": len(dets),
        "detection_rate": float(every.mean()),
        "detection_rate_err": se(every),
        "first_round_rate": float(first_round.mean()),
        "first_round_rate_err": se(first_round),
    }


def ratio(a: dict, b: dict, key: str) -> dict:
    x, y = (a[key], a[key + "_err"]), (b[key], b[key + "_err"])
    return {"ratio": x[0] / y[0], "z": z_score(x, y)}


# -----------------------------------------------------------------------------
# Parts
# -----------------------------------------------------------------------------


def part_paper(pool):
    authors = authors_circuit()
    noisy = noisy_circuit()
    identical = noisy.detector_error_model() == authors.detector_error_model()
    print(f"Deltakit's SI1000 gives the authors' detector error model: {identical}")
    run = MaestroBackend().simulate(noisy, shots=SHOTS_PAPER, seed=SEED)
    start = time.perf_counter()
    k = failures(pool, authors.detector_error_model(), run.detection_events, run.observable_flips)
    seconds = time.perf_counter() - start
    paper = paper_result()
    ours, theirs = proportion(k, SHOTS_PAPER), proportion(paper["errors"], paper["shots"])
    per_round = lambda p: 1 - (1 - p) ** (1 / ex.ROUNDS)
    bposd = {}
    for name, settings in BPOSD.items():
        start = time.perf_counter()
        kb = failures(
            pool, authors.detector_error_model(), run.detection_events, run.observable_flips, name
        )
        lep, lep_err = proportion(kb, SHOTS_PAPER)
        bposd[name] = {
            "settings": settings,
            "errors": kb,
            "lep": lep,
            "lep_err": lep_err,
            "per_round": per_round(lep),
            "decode_seconds": time.perf_counter() - start,
        }
        print(
            f"{name} on the same shots: {kb}/{SHOTS_PAPER} = {lep:.5f} ± {lep_err:.5f}", flush=True
        )
    record = {
        "code": "rotated N2E3N2 [[48,12,4]]",
        "p": ex.P,
        "rounds": ex.ROUNDS,
        "deltakit_si1000_identical_dem": identical,
        "decoder": PAPER_DECODER,
        "maestro": {
            "shots": SHOTS_PAPER,
            "errors": k,
            "lep": ours[0],
            "lep_err": ours[1],
            "per_round": per_round(ours[0]),
            "decode_seconds": seconds,
        },
        "paper": {
            **paper,
            "lep": theirs[0],
            "lep_err": theirs[1],
            "per_round": per_round(theirs[0]),
        },
        "bposd": bposd,
        "z": z_score(ours, theirs),
    }
    print(
        f"Maestro + {PAPER_DECODER}: {k}/{SHOTS_PAPER} = {ours[0]:.5f} ± {ours[1]:.5f}; "
        f"paper {paper['errors']}/{paper['shots']} = {theirs[0]:.5f}; z {record['z']:+.2f}"
    )
    save("directional_paper", record, workers=WORKERS)


def si1000_alone(noisy: stim.Circuit, first: list[int]) -> dict:
    """Detection rates with SI1000 alone, the base each error adds to."""
    dets, _ = noisy.compile_detector_sampler(seed=SEED).sample(
        SHOTS_BASELINE, separate_observables=True
    )
    return rates(dets, first)


def part_errors(pool):
    noisy = noisy_circuit()
    first = ex.by_round(noisy)[0]
    base = si1000_alone(noisy, first)
    records = []
    for label, (kind, angle, signs) in ERRORS.items():
        extended, twirled = build(noisy, label)
        twirl_dets, _ = twirled.compile_detector_sampler(seed=SEED).sample(
            SHOTS_TWIRL, separate_observables=True
        )
        twirl = rates(twirl_dets, first)
        runs = {}
        for tolerance, shots in ((ex.TOLERANCE, SHOTS_DETECTION), (CHECK_TOLERANCE, SHOTS_CHECK)):
            dets, _, per_shot = coherent(pool, extended, noisy, shots, tolerance, SEED)
            runs[tolerance] = {
                **rates(dets, first),
                "tolerance": tolerance,
                "seconds_per_shot": per_shot,
            }
        main, check = runs[ex.TOLERANCE], runs[CHECK_TOLERANCE]
        added = lambda arm: arm["detection_rate"] - base["detection_rate"]
        record = {
            "error": label,
            "kind": kind,
            "angle": angle,
            "signs": signs,
            "twirl_probability": 1 - ex.pauli_twirl(ex.error_gates(kind, angle)[1])["II"],
            "coherent": main,
            "check": check,
            "twirl": twirl,
            "all_rounds": ratio(main, twirl, "detection_rate"),
            "first_round": ratio(main, twirl, "first_round_rate"),
            "added_ratio": added(main) / added(twirl),  # over SI1000 alone
            "check_vs_coherent_z": z_score(
                (check["detection_rate"], check["detection_rate_err"]),
                (main["detection_rate"], main["detection_rate_err"]),
            ),
        }
        records.append(record)
        print(
            f"{label:<34} coherent/twirl {record['all_rounds']['ratio']:.3f} "
            f"(z {record['all_rounds']['z']:+.1f}); check z {record['check_vs_coherent_z']:+.1f}; "
            f"{main['seconds_per_shot']:.2f} s/shot",
            flush=True,
        )
    save("directional_errors", records, p=ex.P, tolerance=ex.TOLERANCE, si1000_alone=base)


PARTS = {"paper": part_paper, "errors": part_errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("parts", nargs="*", help=f"any of {', '.join(PARTS)} (default: all)")
    parts = parser.parse_args().parts or list(PARTS)
    unknown = set(parts) - set(PARTS)
    if unknown:
        parser.error(f"unknown parts {sorted(unknown)}; choose from {', '.join(PARTS)}")
    context = multiprocessing.get_context("spawn")  # Maestro runs threads: don't fork them.
    with cf.ProcessPoolExecutor(WORKERS, mp_context=context) as pool:
        for part in parts:
            print(f"\n=== {part} ({WORKERS} workers) ===", flush=True)
            PARTS[part](pool)


if __name__ == "__main__":
    main()
