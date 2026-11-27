# SPDX-FileCopyrightText: 2026 Qoro Quantum
# SPDX-License-Identifier: GPL-3.0-or-later

"""Fixed-sign coherent noise against random-sign coherent noise and the twirl.

``coherent.py`` draws each qubit's over-rotation direction once per shot, so its
shots average over many devices, each miscalibrated its own way. Here every
qubit over-rotates the same way in every shot (``coherent_signs='fixed'``), as
on one device whose gates all overshoot: the same circuits, strengths, χ and
decoder. The random-sign and twirl arms are ``coherent.py``'s, read from
``results/coherent_<part>.json``: they ran on the same Maestro, and fixing the
signs leaves the random-sign path as it was.

``repetition``
    Repetition codes, d rounds: d=3 to 15 at p=0.01, and d=3 to 9 at p=0.005,
    each to ``REPETITION_TARGET`` logical errors or ``REPETITION_CAP`` shots.
``surface``
    The rotated d=3 surface code, 3 rounds, at three strengths,
    ``SURFACE_SHOTS`` shots each.

The strongest point of each part also runs at χ=64, and on the surface code on
the exact statevector, to check χ=32 with fixed signs.

    OMP_NUM_THREADS=1 WORKERS=30 python benchmarks/coherent_signs.py
    OMP_NUM_THREADS=1 WORKERS=30 python benchmarks/coherent_signs.py surface

Needs a Maestro after 0.3.16 (``NoiseModel.set_coherent_signs_fixed``). Writes
benchmarks/results/coherent_signs_<part>.json.
"""

from coherent import (
    CHI,
    CHI_CHECK,
    REPETITION_CAP,
    REPETITION_CHUNK,
    REPETITION_TARGET,
    SEED,
    SURFACE_CHUNK,
    WORKERS,
    counts,
    ratios,
    until_errors,
)
from common import load, repetition_code, save, surface_code, z_score

# isort: split
import argparse
import concurrent.futures as cf
import multiprocessing
import time

import maestro
import stim

from deltakit_maestro import MaestroBackend

MPS = maestro.SimulationType.MatrixProductState
SV = maestro.SimulationType.Statevector

REPETITION_POINTS = [(0.01, d) for d in (3, 5, 7, 9, 11, 13, 15)] + [
    (0.005, d) for d in (3, 5, 7, 9)
]
SURFACE_P = [0.002, 0.005, 0.01]
SURFACE_SHOTS = 100_000
CHECK_SHOTS = {"surface": 50_000}


def fixed_chunk(
    circuit_text: str, dem_text: str, kind: str, chi: int, shots: int, seed: int
) -> dict:
    """``shots`` fixed-sign coherent shots on the MPS (``kind='mps'``) or statevector, counted."""
    simulation = MPS if kind == "mps" else SV
    backend = MaestroBackend(simulation_type=simulation, max_bond_dimension=chi)
    sampler = backend.compile_sampler(
        stim.Circuit(circuit_text),
        decoder=None,
        seed=seed,
        noise_type="coherent",
        coherent_signs="fixed",
    )
    t0 = time.perf_counter()
    dets, obs = sampler.sample_detection_events(shots)
    seconds = time.perf_counter() - t0
    return counts(dets, obs, stim.DetectorErrorModel(dem_text)) | {"seconds": seconds}


def dem_of(circuit: stim.Circuit) -> str:
    """The detector error model a coherent run's decoder gets: the twirl's, as in coherent.py."""
    backend = MaestroBackend(simulation_type=MPS, max_bond_dimension=CHI)
    return str(
        backend.compile_sampler(
            circuit, decoder=None, noise_type="coherent"
        ).task.detector_error_model
    )


def fixed_arm(pool, circuit, kind, chi, chunk, target, cap, seed) -> dict:
    circuit_text, dem_text = str(circuit), dem_of(circuit)
    return until_errors(
        pool,
        lambda p, n, i: p.submit(fixed_chunk, circuit_text, dem_text, kind, chi, n, seed + i),
        chunk,
        target,
        cap,
    )


def compare(fixed: dict, random: dict, twirl: dict) -> dict:
    """Fixed over twirl and fixed over random, for the detection rate and the LEP."""
    return {
        "fixed_over_twirl": ratios(fixed, twirl),
        "fixed_over_random": ratios(fixed, random),
        "random_over_twirl": ratios(random, twirl),
    }


def summary(arm: dict) -> dict:
    return {k: v for k, v in arm.items() if k != "per_detector"}


def line(label: str, r: dict) -> str:
    f, ft, fr = r["fixed"], r["fixed_over_twirl"], r["fixed_over_random"]
    return (
        f"{label:<24} fixed rate {f['detection_rate']:.4f} LEP {f['lep']:.5f} ({f['errors']} in {f['shots']:,}) │ "
        f"over twirl: rate {ft['detection_rate_ratio']:.3f} LEP {ft['lep_ratio']:.2f}±{ft['lep_ratio_err']:.2f} │ "
        f"over random: rate {fr['detection_rate_ratio']:.3f} LEP {fr['lep_ratio']:.2f}±{fr['lep_ratio_err']:.2f}"
    )


def check(pool, circuit, chunk, shots, seed, statevector: bool) -> dict:
    """Fixed signs at χ=32 against χ=64 (and the statevector), independent seeds, equal shots."""
    runs = {
        f"chi{CHI}": fixed_arm(pool, circuit, "mps", CHI, chunk, 10**12, shots, seed),
        f"chi{CHI_CHECK}": fixed_arm(
            pool, circuit, "mps", CHI_CHECK, chunk, 10**12, shots, seed + 500_000
        ),
    }
    if statevector:
        runs["statevector"] = fixed_arm(
            pool, circuit, "sv", CHI, chunk, 10**12, shots, seed + 900_000
        )
    base = runs[f"chi{CHI}"]
    out = {name: summary(run) for name, run in runs.items()}
    for name, run in runs.items():
        if run is base:
            continue
        out[f"z_{name}"] = {
            key: z_score((base[key], base[f"{key}_err"]), (run[key], run[f"{key}_err"]))
            for key in ("detection_rate", "lep")
        }
    return out


def published(part: str) -> dict:
    data = load(f"coherent_{part}")
    return {(r["d"], r["p"]): r for r in data["results"]}


def part_repetition(pool):
    random = published("repetition")
    meta = {
        "base_noise": "SI1000",
        "max_bond_dimension": CHI,
        "target_errors": REPETITION_TARGET,
        "shot_cap": REPETITION_CAP,
        "random_and_twirl_from": "coherent_repetition.json",
    }
    records = []
    for i, (p, d) in enumerate(REPETITION_POINTS):
        circuit = repetition_code(d, "SI1000", p)
        fixed = fixed_arm(
            pool,
            circuit,
            "mps",
            CHI,
            REPETITION_CHUNK[d],
            REPETITION_TARGET,
            REPETITION_CAP,
            SEED + 70_000_000 + 1_000_000 * i,
        )
        ref = random[(d, p)]
        r = {
            "d": d,
            "p": p,
            "qubits": circuit.num_qubits,
            "rounds": d,
            "fixed": fixed,
            "random": summary(ref["coherent"]),
            "twirl": summary(ref["twirl"]),
            **compare(fixed, ref["coherent"], ref["twirl"]),
        }
        records.append(r)
        print(line(f"repetition d={d} p={p}", r), flush=True)
        save("coherent_signs_repetition", records, **meta, complete=False)
    p, d = REPETITION_POINTS[6]  # d=15, p=0.01
    shots = 2 * REPETITION_CHUNK[d] * WORKERS
    chk = check(
        pool,
        repetition_code(d, "SI1000", p),
        REPETITION_CHUNK[d],
        shots,
        SEED + 71,
        statevector=False,
    )
    print(f"χ check, repetition d={d} p={p}: {chk['z_chi' + str(CHI_CHECK)]}", flush=True)
    save("coherent_signs_repetition", records, **meta, check={"d": d, "p": p, **chk}, complete=True)


def part_surface(pool):
    random = published("surface")
    meta = {
        "code": "rotated d=3, 3 rounds",
        "base_noise": "SI1000",
        "max_bond_dimension": CHI,
        "shots": SURFACE_SHOTS,
        "random_and_twirl_from": "coherent_surface.json",
    }
    records = []
    for i, p in enumerate(SURFACE_P):
        circuit = surface_code(3, "SI1000", p, rounds=3)
        fixed = fixed_arm(
            pool,
            circuit,
            "mps",
            CHI,
            SURFACE_CHUNK,
            10**12,
            SURFACE_SHOTS,
            SEED + 80_000_000 + 1_000_000 * i,
        )
        ref = random[(3, p)]
        r = {
            "d": 3,
            "p": p,
            "qubits": circuit.num_qubits,
            "rounds": 3,
            "fixed": fixed,
            "random": summary(ref["coherent"]),
            "twirl": summary(ref["twirl"]),
            **compare(fixed, ref["coherent"], ref["twirl"]),
        }
        records.append(r)
        print(line(f"rotated d=3 p={p}", r), flush=True)
        save("coherent_signs_surface", records, **meta, complete=False)
    p = max(SURFACE_P)
    chk = check(
        pool,
        surface_code(3, "SI1000", p, rounds=3),
        SURFACE_CHUNK,
        CHECK_SHOTS["surface"],
        SEED + 81,
        statevector=True,
    )
    print(
        f"check, rotated d=3 p={p}: χ={CHI_CHECK} {chk['z_chi' + str(CHI_CHECK)]}, "
        f"statevector {chk['z_statevector']}",
        flush=True,
    )
    save("coherent_signs_surface", records, **meta, check={"p": p, **chk}, complete=True)


PARTS = {"surface": part_surface, "repetition": part_repetition}


def main():
    if not hasattr(maestro.NoiseModel, "set_coherent_signs_fixed"):
        raise SystemExit(
            "coherent_signs.py needs a Maestro after 0.3.16 (NoiseModel.set_coherent_signs_fixed)"
        )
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
