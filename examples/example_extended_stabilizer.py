# SPDX-FileCopyrightText: 2026 Qoro Quantum
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Extended Stabilizer — Small Coherent Errors Beyond a Statevector
================================================================

Real hardware noise is usually dominated by stochastic Pauli errors with a
smaller coherent over-rotation component. A statevector stops around ~30 qubits,
and a 2D matrix product state (MPS) needs a bond dimension that grows
exponentially with code width.

Maestro's ``ExtendedStabilizer`` represents the state as a Clifford operator
acting on a sparse sum of stabilizer components: Clifford gates and Pauli errors
add no components, small coherent over-rotations branch new ones, and syndrome
measurements collapse them. Setting ``extended_stabilizer_amplitude_tolerance``
prunes small-amplitude branches, letting coherent noise run on codes far past
statevector or MPS limits (up to d=7 surface codes and 144-qubit qLDPC codes in
the Benchmarks).

Because pruning drops error branches, too loose a tolerance undercounts coherent
errors and biases results toward the Pauli twirl. Always validate the tolerance
on a smaller code or against a tighter tolerance.

Demonstrates:
    1. Validating ``extended_stabilizer_amplitude_tolerance`` against Maestro's
       exact ``Statevector`` on the 17-qubit d=3 rotated surface code.
    2. Simulating Pauli + weak coherent noise (``noise_type='full'``) on the
       49-qubit d=5 rotated surface code—well beyond statevector memory—and
       comparing against its matched Pauli twirl, both decoded with PyMatching.

Usage:
    pip install -e ".[examples]"    # from project root (deltakit-maestro/)
    python examples/example_extended_stabilizer.py
"""

# Deltakit must be imported before pymatching: with pymatching 2.4 loaded
# first, Deltakit's circuit builders fail with "Caught an unknown exception!".
from deltakit.circuit.gates import PauliBasis
from deltakit.explorer.codes import RotatedPlanarCode, css_code_memory_circuit
from deltakit.explorer.qpu import QPU, SI1000Noise

# isort: split
import time

import maestro
import numpy as np
import pymatching
import stim

from deltakit_maestro import MaestroBackend, to_stim

EXTENDED = maestro.SimulationType.ExtendedStabilizer
STATEVECTOR = maestro.SimulationType.Statevector

# =============================================================================
# EXPERIMENT CONFIGURATION
# =============================================================================

P = 0.002  # SI1000 physical error rate
COHERENT = 5e-4  # Small coherent over-rotation (p / 4) for d=5 mixed noise
ROUNDS = 3
TOLERANCES = [5e-2, 1e-2, 1e-3, 3e-4]
SHOTS_D3 = 1_200
SHOTS_D5 = 600
SHOTS_D5_CHECK = 80
SHOTS_TWIRL = 100_000
SEED = 1


# =============================================================================
# CIRCUIT BUILDER & STATISTICS HELPERS
# =============================================================================


def build_surface_code(distance: int, rounds: int = ROUNDS, p: float = P) -> stim.Circuit:
    """Build a Deltakit rotated surface code Z-memory circuit with SI1000(p) noise."""
    code = RotatedPlanarCode(width=distance, height=distance)
    circuit = css_code_memory_circuit(code, num_rounds=rounds, logical_basis=PauliBasis.Z)
    qpu = QPU(circuit.qubits, noise_model=SI1000Noise(p=p))
    return to_stim(qpu.compile_and_add_noise_to_circuit(circuit))


def detection_rate(dets: np.ndarray) -> tuple[float, float]:
    """Mean detection-event rate and its standard error across shots."""
    per_shot = dets.mean(axis=1)
    return float(per_shot.mean()), float(per_shot.std(ddof=1) / np.sqrt(len(per_shot)))


def decode_lep(
    dem: stim.DetectorErrorModel,
    dets: np.ndarray,
    obs: np.ndarray,
) -> tuple[float, float]:
    """Decode detection events with PyMatching and return (lep, standard_error)."""
    matcher = pymatching.Matching.from_detector_error_model(dem)
    fails = np.any(matcher.decode_batch(dets) != obs, axis=1)
    lep = float(fails.mean())
    err = float(np.sqrt(lep * (1 - lep) / len(fails)))
    return lep, err


def z_score(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Difference in units of combined standard error."""
    se = float(np.hypot(a[1], b[1]))
    return (a[0] - b[0]) / se if se > 0 else 0.0


# =============================================================================
# STEP DEMONSTRATIONS
# =============================================================================


def step_1_validate_tolerance_on_d3(circuit: stim.Circuit):
    """Compare pruned ExtendedStabilizer against exact Statevector on d=3."""
    print(f"\n{'─' * 78}")
    print("  1. Checking amplitude tolerance against exact Statevector (rotated d=3)")
    print(f"{'─' * 78}")
    print(
        f"  Full coherent gate noise (noise_type='coherent', p={P}, sin(ε/2) ≈ {np.sqrt(P):.3f})\n"
        f"  stresses pruning hardest. At tol=0.05 (> sin(ε/2)), even single-error branches\n"
        f"  are pruned; tightening the tolerance converges to exact Statevector ({SHOTS_D3:,} shots).\n"
    )

    sv_backend = MaestroBackend(simulation_type=STATEVECTOR)
    t0 = time.perf_counter()
    sv_sampler = sv_backend.compile_sampler(circuit, noise_type="coherent", decoder=None, seed=SEED)
    sv_dets, sv_obs = sv_sampler.sample_detection_events(SHOTS_D3)
    sv_ms = (time.perf_counter() - t0) / SHOTS_D3 * 1e3

    dem = sv_sampler.task.detector_error_model
    sv_rate = detection_rate(sv_dets)
    sv_lep = decode_lep(dem, sv_dets, sv_obs)

    print(
        f"  {'simulator':<22} │ {'det. rate':>17} │ {'z vs SV':>7} │ {'LEP':>15} │ {'ms/shot':>7}"
    )
    print(f"  {'─' * 76}")
    print(
        f"  {'Statevector (exact)':<22} │ "
        f"{sv_rate[0]:.5f} ± {sv_rate[1]:.5f} │ {'—':>7} │ "
        f"{sv_lep[0]:.4f} ± {sv_lep[1]:.4f} │ {sv_ms:>7.2f}"
    )

    for idx, tol in enumerate(TOLERANCES, start=1):
        ext = MaestroBackend(
            simulation_type=EXTENDED,
            extended_stabilizer_amplitude_tolerance=tol,
        )
        t0 = time.perf_counter()
        sampler = ext.compile_sampler(circuit, noise_type="coherent", decoder=None, seed=SEED + idx)
        dets, obs = sampler.sample_detection_events(SHOTS_D3)
        ms = (time.perf_counter() - t0) / SHOTS_D3 * 1e3
        rate = detection_rate(dets)
        lep = decode_lep(dem, dets, obs)
        z = z_score(rate, sv_rate)
        print(
            f"  {f'Extended, tol={tol:g}':<22} │ "
            f"{rate[0]:.5f} ± {rate[1]:.5f} │ {z:>+7.1f} │ "
            f"{lep[0]:.4f} ± {lep[1]:.4f} │ {ms:>7.2f}"
        )


def step_2_beyond_statevector_on_d5(circuit: stim.Circuit):
    """Run Pauli + weak coherent noise on a 49-qubit d=5 surface code."""
    print(f"\n{'─' * 78}")
    print("  2. Past statevector scale: rotated d=5 surface code (49 qubits)")
    print(f"{'─' * 78}")
    print(
        f"  A 49-qubit statevector needs 8 PiB of RAM. With SI1000(p={P}) plus a small\n"
        f"  coherent over-rotation (coherent={COHERENT:g}, i.e. p/4), ExtendedStabilizer\n"
        f"  samples the code directly and compares against its Pauli twirl, both decoded\n"
        f"  by PyMatching with the twirl's DEM.\n"
    )

    twirl_backend = MaestroBackend()
    twirl_circuit = twirl_backend.twirled_circuit(circuit, noise_type="full", coherent=COHERENT)
    twirl_sampler = twirl_backend.compile_sampler(twirl_circuit, decoder=None, seed=SEED)
    twirl_dets, twirl_obs = twirl_sampler.sample_detection_events(SHOTS_TWIRL)
    dem = twirl_sampler.task.detector_error_model
    twirl_rate = detection_rate(twirl_dets)
    twirl_lep = decode_lep(dem, twirl_dets, twirl_obs)

    print(
        f"  {'run':<24} │ {'shots':>7} │ {'det. rate':>17} │ {'vs twirl':>8} │ {'LEP':>15} │ {'ms/shot':>7}"
    )
    print(f"  {'─' * 90}")
    print(
        f"  {'Pauli twirl (Stabilizer)':<24} │ {SHOTS_TWIRL:>7,} │ "
        f"{twirl_rate[0]:.5f} ± {twirl_rate[1]:.5f} │ {'1.000×':>8} │ "
        f"{twirl_lep[0]:.4f} ± {twirl_lep[1]:.4f} │ {'<0.01':>7}"
    )

    for idx, (tol, shots) in enumerate(((1e-3, SHOTS_D5), (3e-4, SHOTS_D5_CHECK)), start=1):
        ext = MaestroBackend(
            simulation_type=EXTENDED,
            extended_stabilizer_amplitude_tolerance=tol,
        )
        t0 = time.perf_counter()
        sampler = ext.compile_sampler(
            circuit, noise_type="full", coherent=COHERENT, decoder=None, seed=SEED + idx
        )
        assert sampler.task.detector_error_model == dem
        dets, obs = sampler.sample_detection_events(shots)
        ms = (time.perf_counter() - t0) / shots * 1e3
        rate = detection_rate(dets)
        lep = decode_lep(dem, dets, obs)
        ratio = rate[0] / twirl_rate[0]
        print(
            f"  {f'Extended, tol={tol:g}':<24} │ {shots:>7,} │ "
            f"{rate[0]:.5f} ± {rate[1]:.5f} │ {ratio:>7.3f}× │ "
            f"{lep[0]:.4f} ± {lep[1]:.4f} │ {ms:>7.1f}"
        )


# =============================================================================
# MAIN ENTRYPOINT
# =============================================================================


def main():
    d3_circuit = build_surface_code(distance=3, rounds=ROUNDS)
    d5_circuit = build_surface_code(distance=5, rounds=ROUNDS)

    print("=" * 78)
    print("  Extended Stabilizer — small coherent errors beyond a statevector")
    print("=" * 78)
    print(
        f"  d=3 circuit: {d3_circuit.num_qubits} qubits, {ROUNDS} rounds, "
        f"{d3_circuit.num_detectors} detectors"
    )
    print(
        f"  d=5 circuit: {d5_circuit.num_qubits} qubits, {ROUNDS} rounds, "
        f"{d5_circuit.num_detectors} detectors"
    )

    step_1_validate_tolerance_on_d3(d3_circuit)
    step_2_beyond_statevector_on_d5(d5_circuit)

    print(f"\n{'=' * 78}")
    print("  Notes:")
    print("    - Tightening extended_stabilizer_amplitude_tolerance keeps more coherent")
    print("      error branches: always verify convergence at a tighter tolerance.")
    print("    - See the Extended stabilizer benchmark page for high-shot studies up to")
    print("      d=7 (97 qubits) and the [[72,12,6]] bivariate bicycle code (144 qubits).")
    print("=" * 78)


if __name__ == "__main__":
    main()
