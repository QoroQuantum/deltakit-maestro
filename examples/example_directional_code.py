# SPDX-FileCopyrightText: 2026 Qoro Quantum
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Directional Codes — a qLDPC code on a square grid of iSWAP couplers
===================================================================

Directional codes (Gehér, Byfield and Ruban, Nat. Commun. 2026,
https://doi.org/10.1038/s41467-026-79572-9) are qLDPC codes whose syndrome
extraction needs only a square grid of couplers. A CXSWAP or CZSWAP gate, an
iSWAP up to single-qubit Cliffords, entangles an ancilla with a data qubit and
swaps the two, so each layer moves every ancilla one step and the next layer
pairs it with a data qubit it has not met. Seven layers, north, north, east,
east, east, north, north, measure stabilisers of weight 7.

This example takes the smallest code the paper benchmarks, the rotated N2E3N2
code [[48,12,4]] on 96 qubits, and runs it on Maestro:

    1. The code, built from the paper's construction, checked against the
       authors' published check matrices.
    2. The authors' own iSWAP circuit, from the paper's data: Deltakit's SI1000
       noise on its gates gives back exactly the authors' noisy circuit.
    3. Pauli noise on Maestro's Pauli frames, against Stim as a correctness
       check. With the paper's decoder, these shots reproduce the paper's
       logical error rate (benchmarks/directional.py).
    4. Coherent iSWAP errors on every coupler, on Maestro's pruned
       ExtendedStabilizer, against their exact Pauli twirls on Stim: a
       conditional phase, and a leftover single-qubit phase with one sign and
       with random signs. Each has the same error rate per gate as its twirl;
       they differ only where the coherent errors of successive gates add up.

Usage:
    pip install -e ".[examples]"    # from the project root (deltakit-maestro/)
    python examples/example_directional_code.py
    python examples/example_directional_code.py --plot directional_code.png  # needs matplotlib
"""

# Deltakit must be imported before pymatching or ldpc's dependants load: with
# pymatching 2.4 loaded first, Deltakit's circuit builders fail.
try:  # Deltakit 0.9 on reads its own Stim fork
    from deltakit_stim import Circuit as DeltakitStimCircuit
except ImportError:  # Deltakit 0.8 reads Stim
    from stim import Circuit as DeltakitStimCircuit
import deltakit.circuit.gates as deltakit_gates
from deltakit.circuit import Circuit
from deltakit.explorer.qpu import QPU, NativeGateSetAndTimes, SI1000Noise

# isort: split
import argparse
import itertools
import math
import os
from collections import Counter
from pathlib import Path

import maestro
import networkx as nx
import numpy as np
import sinter
import stim
from maestro.sinter import MaestroCompiledSampler, NonCliffordTaskCircuit

from deltakit_maestro import MaestroBackend, to_stim

# =============================================================================
# CONFIGURATION
# =============================================================================

ALPHA, BETA, D = 2, 3, 4  # the rotated N2E3N2 code of distance 4: [[48,12,4]]
ROUNDS = D
P = 0.001  # SI1000 strength: the lowest physical error rate the paper benchmarks
# The authors' circuit and check matrices, from the paper's data (CC BY 4.0;
# see examples/data/directional_codes/README.md).
DATA = Path(__file__).resolve().parent / "data" / "directional_codes"
AUTHORS_CIRCUIT = DATA / "d4_r4_p-3_0_bX_v1=12_0_v2=6_8_LAYOUT1.stim"
AUTHORS_HX = DATA / "NNEEENN_d4_v1=12_0_v2=6_8_Hx.txt"
AUTHORS_HZ = DATA / "NNEEENN_d4_v1=12_0_v2=6_8_Hz.txt"
# Each coherent error is set so that its Pauli twirl has probability TWIRLED
# per iSWAP, as much as SI1000's two-qubit depolarizing noise.
TWIRLED = P
CPHASE = math.acos(1 - 8 * TWIRLED / 3)  # conditional phase: twirl (3/8)(1 - cos phi)
RESIDUAL = 2 * math.asin(math.sqrt(1 - math.sqrt(1 - TWIRLED)))  # Rz on each qubit
TOLERANCE = 1e-3  # ExtendedStabilizer amplitude pruning tolerance
SHOTS_PAULI = 100_000  # Pauli frames and Stim are fast
SHOTS_COHERENT = 60  # ExtendedStabilizer: about 0.2 to 1 s a shot here
SHOTS_TWIRL = 100_000
SEED = 1

# =============================================================================
# THE CODE
# =============================================================================


def directional_code(
    alpha: int, beta: int, d: int, rounds: int
) -> tuple[stim.Circuit, dict[bool, np.ndarray]]:
    """Z-basis memory of the rotated N^alpha E^beta N^alpha code, as a noiseless CPSWAP circuit.

    Data and ancilla qubits alternate like a chequerboard on the torus that
    v1 = (-beta*d/2, alpha*d) and v2 = (beta*d/2, alpha*d) wrap. X and Z
    ancillas alternate by row and column, as in the surface code. Each round
    resets the ancillas to |+>, applies the CPSWAP layers with the ancilla as
    control (CXSWAP from an X ancilla, CZSWAP from a Z ancilla) and measures the
    ancillas in X. The ancillas move with every layer and the data qubits the
    other way, so stabilisers are matched across rounds by the data they touch.

    Returns the circuit and the X (True) and Z (False) check matrices.
    """
    width, height = beta * d // 2, 2 * alpha * d  # (width, alpha*d), (0, height) span v1, v2

    def site(x: int, y: int) -> int:
        k = x // width
        return (x - k * width) * height + (y - k * alpha * d) % height

    coords = [(i // height, i % height) for i in range(width * height)]
    data = [i for i, (x, y) in enumerate(coords) if (x + y) % 2 == 0]
    ancillas = [i for i, (x, y) in enumerate(coords) if (x + y) % 2 == 1]
    x_type = {a: coords[a][0] % 2 == 0 for a in ancillas}
    layers = [(0, 1)] * alpha + [(1, 0)] * beta + [(0, 1)] * alpha
    where = list(range(len(coords)))  # state -> the qubit holding it
    held = list(range(len(coords)))  # qubit -> the state it holds

    circuit = stim.Circuit()
    for q, xy in enumerate(coords):
        circuit.append("QUBIT_COORDS", [q], xy)
    circuit.append("R", data)
    circuit.append("TICK")
    measured, previous, stabilisers = 0, {}, None
    for r in range(rounds):
        circuit.append("RX", sorted(where[a] for a in ancillas))
        circuit.append("TICK")
        support = {a: [] for a in ancillas}
        for dx, dy in layers:
            pairs = {True: [], False: []}
            moves = []
            for a in ancillas:
                q = where[a]
                partner = site(coords[q][0] + dx, coords[q][1] + dy)
                support[a].append(held[partner])
                pairs[x_type[a]] += [q, partner]
                moves.append((a, q, partner))
            circuit.append("CXSWAP", pairs[True])
            circuit.append("CZSWAP", pairs[False])
            circuit.append("TICK")
            # The SWAP part: the ancilla's state moves to the data qubit's site, and back.
            for a, q, partner in moves:
                state = held[partner]
                where[a], where[state], held[partner], held[q] = partner, q, a, state
        order = sorted(ancillas, key=lambda a: where[a])
        circuit.append("MX", [where[a] for a in order])
        keys = {}
        for j, a in enumerate(order):
            assert set(support[a]) <= set(data) and len(set(support[a])) == len(layers)
            keys[(x_type[a], frozenset(support[a]))] = (measured + j, coords[where[a]])
        measured += len(order)
        stabilisers = stabilisers or set(keys)
        assert set(keys) == stabilisers, "every round measures the same stabilisers"
        for key, (m, xy) in keys.items():
            if r or not key[0]:  # Z stabilisers are deterministic from the first round
                recs = [m] + ([previous[key][0]] if r else [])
                circuit.append("DETECTOR", [stim.target_rec(i - measured) for i in recs], [*xy, r])
        previous = keys
        circuit.append("TICK")

    order = sorted(data, key=lambda s: where[s])
    circuit.append("M", [where[s] for s in order])
    data_record = {s: measured + j for j, s in enumerate(order)}
    measured += len(order)
    for (is_x, support_set), (m, xy) in previous.items():
        if not is_x:
            recs = [m, *(data_record[s] for s in support_set)]
            circuit.append("DETECTOR", [stim.target_rec(i - measured) for i in recs], [*xy, rounds])

    checks = {
        kind: np.array(
            [[s in sup for s in data] for (is_x, sup) in stabilisers if is_x == kind], np.uint8
        )
        for kind in (True, False)
    }
    logicals = z_logicals(checks[True], checks[False])
    for i, v in enumerate(logicals):
        targets = [stim.target_rec(data_record[data[j]] - measured) for j in np.nonzero(v)[0]]
        circuit.append("OBSERVABLE_INCLUDE", targets, i)
    return circuit, checks


def row_reduce(m: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Reduced row echelon form over GF(2), and its pivot columns."""
    m = m.copy() % 2
    pivots = []
    for c in range(m.shape[1]):
        r = len(pivots)
        if r == m.shape[0]:
            break
        hits = np.nonzero(m[r:, c])[0]
        if not len(hits):
            continue
        m[[r, r + hits[0]]] = m[[r + hits[0], r]]
        for i in np.nonzero(m[:, c])[0]:
            if i != r:
                m[i] ^= m[r]
        pivots.append(c)
    return m, pivots


def z_logicals(x_checks: np.ndarray, z_checks: np.ndarray) -> list[np.ndarray]:
    """Independent Z logicals: they commute with every X stabiliser and are not
    products of Z stabilisers."""
    reduced, pivots = row_reduce(x_checks)
    n = x_checks.shape[1]
    span, logicals = z_checks, []
    for free in (c for c in range(n) if c not in pivots):
        v = np.zeros(n, np.uint8)
        v[free] = 1
        for i, p in enumerate(pivots):
            v[p] = reduced[i, free]
        grown = np.vstack([span, v])
        if len(row_reduce(grown)[1]) > len(row_reduce(span)[1]):
            span, logicals = grown, logicals + [v]
    return logicals


def tanner_graph(x_checks: np.ndarray, z_checks: np.ndarray) -> nx.Graph:
    """Data qubits joined to the X and Z checks that act on them."""
    graph = nx.Graph()
    graph.add_nodes_from((("data", j), {"kind": "data"}) for j in range(x_checks.shape[1]))
    for kind, checks in (("X", x_checks), ("Z", z_checks)):
        for i, row in enumerate(checks):
            graph.add_node((kind, i), kind=kind)
            graph.add_edges_from(((kind, i), ("data", j)) for j in np.nonzero(row)[0])
    return graph


def same_code(checks: dict[bool, np.ndarray], hx: np.ndarray, hz: np.ndarray) -> bool:
    """Whether two CSS codes are the same up to relabelling qubits and checks.

    VF2++ takes milliseconds here; networkx's default VF2 search doesn't finish
    on these symmetric graphs."""
    return nx.vf2pp_is_isomorphic(
        tanner_graph(checks[True], checks[False]), tanner_graph(hx, hz), node_label="kind"
    )


# =============================================================================
# THE AUTHORS' iSWAP CIRCUIT, WITH DELTAKIT'S NOISE
# =============================================================================


def with_si1000(circuit: stim.Circuit, p: float) -> stim.Circuit:
    """``circuit`` with Deltakit's SI1000(p) noise, on a QPU whose native gates
    are the circuit's own."""
    # From Deltakit 0.9, Circuit.from_stim_circuit reads Deltakit's Stim fork;
    # given a stim.Circuit it returns an empty circuit.
    deltakit_circuit = Circuit.from_stim_circuit(DeltakitStimCircuit(str(circuit)))
    used = {inst.name for inst in circuit.flattened() if stim.gate_data(inst.name).is_unitary}
    gates = NativeGateSetAndTimes(
        one_qubit_gates={
            getattr(deltakit_gates, g): 1.0 for g in used if stim.gate_data(g).is_single_qubit_gate
        },
        two_qubit_gates={
            getattr(deltakit_gates, g): 1.0 for g in used if stim.gate_data(g).is_two_qubit_gate
        },
    )
    qpu = QPU(deltakit_circuit.qubits, native_gates_and_times=gates, noise_model=SI1000Noise(p=p))
    return to_stim(qpu.add_noise_to_circuit(deltakit_circuit))


def load_matrix(path: Path) -> np.ndarray:
    return np.loadtxt(path, dtype=np.uint8, ndmin=2)


# =============================================================================
# COHERENT iSWAP ERRORS & THEIR EXACT PAULI TWIRLS
# =============================================================================

_I, _X, _Y, _Z = (
    np.eye(2),
    np.array([[0, 1], [1, 0]]),
    np.array([[0, -1j], [1j, 0]]),
    np.diag([1, -1]),
)
_ONE_QUBIT = {
    "H": np.array([[1, 1], [1, -1]]) / math.sqrt(2),
    "S": np.diag([1, 1j]),
    "S_DAG": np.diag([1, -1j]),
}


def _rz(angle: float) -> np.ndarray:
    return np.diag([np.exp(-0.5j * angle), np.exp(0.5j * angle)])


def error_gates(kind: str, angle: float) -> tuple[list[tuple[str, float | None, str]], np.ndarray]:
    """One coherent error after an iSWAP on qubits a and b: its gates, in time
    order, as ``(gate, angle, qubits)``, and its two-qubit unitary.

    ``conditional_phase``  diag(1, 1, 1, e^{-i angle}): the leftover phase on |11>
                           of a flux-tuned iSWAP (fSim's phi)
    ``residual_phase``     Rz(angle) on each qubit: a single-qubit phase the
                           iSWAP's calibration left uncorrected
    ``swap_angle``         exp(-i angle (XX + YY) / 2): an iSWAP that swaps a
                           little too far (fSim's theta)
    ``zz``                 exp(-i angle ZZ / 2): an always-on ZZ coupling over
                           one moment (benchmarks/directional.py places it)
    """
    zz = [("CX", None, "ab"), ("RZ", angle, "b"), ("CX", None, "ab")]
    if kind == "conditional_phase":
        gates = [
            ("RZ", -angle / 2, "ab"),
            ("CX", None, "ab"),
            ("RZ", angle / 2, "b"),
            ("CX", None, "ab"),
        ]
        unitary = np.diag([1, 1, 1, np.exp(-1j * angle)])
    elif kind == "residual_phase":
        gates = [("RZ", angle, "ab")]
        unitary = np.kron(_rz(angle), _rz(angle))
    elif kind == "swap_angle":  # XX then YY rotation, each a ZZ rotation in another basis
        gates = [("H", None, "ab"), *zz, ("H", None, "ab")] + [
            ("S_DAG", None, "ab"),
            ("H", None, "ab"),
            *zz,
            ("H", None, "ab"),
            ("S", None, "ab"),
        ]
        xx_yy = np.kron(_X, _X) + np.kron(_Y, _Y)  # eigenvalues 0, 0, ±2
        w, v = np.linalg.eigh(xx_yy)
        unitary = v @ np.diag(np.exp(-0.5j * angle * w)) @ v.conj().T
    elif kind == "zz":
        gates = zz
        unitary = np.diag(np.exp(-0.5j * angle * np.array([1, -1, -1, 1])))
    else:
        raise ValueError(kind)
    return gates, unitary


def gates_unitary(gates: list[tuple[str, float | None, str]]) -> np.ndarray:
    """The two-qubit unitary of ``error_gates``' gate list (qubit a first)."""
    cx = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])
    total = np.eye(4, dtype=complex)
    for name, angle, qubits in gates:
        if name == "CX":
            total = cx @ total
            continue
        one = _rz(angle) if name == "RZ" else _ONE_QUBIT[name]
        for q in qubits:
            total = (np.kron(one, _I) if q == "a" else np.kron(_I, one)) @ total
    return total


def pauli_twirl(unitary: np.ndarray) -> dict[str, float]:
    """The exact Pauli twirl of a two-qubit unitary: the probability of each
    two-qubit Pauli, |tr(P U)|^2 / 16."""
    paulis = {"I": _I, "X": _X, "Y": _Y, "Z": _Z}
    return {
        a + b: abs(np.trace(np.kron(paulis[a], paulis[b]).conj().T @ unitary) / 4) ** 2
        for a, b in itertools.product("IXYZ", repeat=2)
    }


# The decompositions are checked against their unitaries when the script loads,
# up to a global phase, and the twirls of the errors used here against TWIRLED.
for _kind in ("conditional_phase", "residual_phase", "swap_angle", "zz"):
    _gates, _target = error_gates(_kind, 0.1)
    _built = gates_unitary(_gates)
    _phase = np.vdot(_target.flatten(), _built.flatten())
    assert np.allclose(_built, _phase / abs(_phase) * _target), _kind
for _kind, _angle in (("conditional_phase", CPHASE), ("residual_phase", RESIDUAL)):
    assert math.isclose(1 - pauli_twirl(error_gates(_kind, _angle)[1])["II"], TWIRLED, rel_tol=1e-6)


def twirl_channel(kind: str, angle: float) -> list[float]:
    """``PAULI_CHANNEL_2`` arguments for the exact twirl of an ``error_gates`` error."""
    probabilities = pauli_twirl(error_gates(kind, angle)[1])
    return [probabilities[a + b] for a, b in itertools.product("IXYZ", repeat=2)][1:]


def error_text(kind: str, angle: float, a: int, b: int, flip: bool = False) -> list[str]:
    """Maestro extended-circuit lines for one ``error_gates`` error on (a, b);
    ``flip`` gives it ``-angle``. Its Clifford gates are noiseless: the circuit's
    noise is all in its Pauli channels, and no ``NoiseModel`` is passed."""
    lines = []
    for name, theta, qubits in error_gates(kind, -angle if flip else angle)[0]:
        if name == "CX":
            lines.append(f"CX {a} {b}")
        else:
            targets = " ".join(str(a if c == "a" else b) for c in qubits)
            lines.append(
                f"{name}({theta!r}) {targets}" if theta is not None else f"{name} {targets}"
            )
    return lines


def with_iswap_errors(
    circuit: stim.Circuit, kind: str, angle: float, signs: str = "same", seed: int = 0
) -> tuple[str, stim.Circuit]:
    """``circuit`` with a coherent error after every iSWAP, and with its twirl.

    Returns Maestro's extended circuit text, whose ``RZ(angle)`` gates are
    non-Clifford, and a Stim circuit with each error's exact Pauli twirl
    (``PAULI_CHANNEL_2``) in its place. ``signs='same'`` gives every error
    ``+angle``; ``'random'`` draws a fixed sign once per qubit
    (``residual_phase``) or per coupler (the two-qubit errors).
    """
    twirl_args = twirl_channel(kind, angle)
    rng = np.random.default_rng(seed)
    sign: dict = {}

    def flipped(key) -> bool:
        return signs == "random" and sign.setdefault(key, bool(rng.random() < 0.5))

    extended, twirled = [], stim.Circuit()
    for inst in circuit.flattened():
        extended.append(str(inst))
        twirled.append(inst)
        if inst.name == "ISWAP":
            for group in inst.target_groups():
                a, b = (t.value for t in group)
                if kind == "residual_phase":  # a sign of its own for each qubit
                    for q in (a, b):
                        extended += [f"RZ({-angle if flipped(q) else angle!r}) {q}"]
                else:
                    extended += error_text(kind, angle, a, b, flipped((min(a, b), max(a, b))))
                twirled.append("PAULI_CHANNEL_2", [a, b], twirl_args)
    return "\n".join(extended), twirled


def coherent_detection_events(
    extended: str, clifford: stim.Circuit, shots: int, tolerance: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Sample the extended circuit on Maestro's pruned ``ExtendedStabilizer``.

    The rotations are errors, so detection events are taken against the
    noiseless Clifford circuit, with Stim's converter for ``clifford``.
    """
    config = MaestroBackend(
        simulation_type=maestro.SimulationType.ExtendedStabilizer,
        extended_stabilizer_amplitude_tolerance=tolerance,
    ).config_for("coherent")
    sampler = MaestroCompiledSampler(
        sinter.Task(circuit=NonCliffordTaskCircuit(extended)),
        config=config,
        decoder="vacuous",
        seed=seed,
    )
    measurements = sampler.sample_measurements(shots)
    return clifford.compile_m2d_converter().convert(
        measurements=measurements, separate_observables=True
    )


# =============================================================================
# STATISTICS
# =============================================================================


def rate(values: np.ndarray) -> tuple[float, float]:
    """Mean of per-shot values and its standard error."""
    return values.mean(), values.std(ddof=1) / np.sqrt(len(values))


def z_score(a: tuple[float, float], b: tuple[float, float]) -> float:
    return (a[0] - b[0]) / np.hypot(a[1], b[1])


def by_round(circuit: stim.Circuit) -> dict[int, list[int]]:
    """Detector indices by detector time coordinate."""
    rounds: dict[int, list[int]] = {}
    for i, c in circuit.get_detector_coordinates().items():
        rounds.setdefault(int(c[-1]), []).append(i)
    return dict(sorted(rounds.items()))


# =============================================================================
# FIGURE (OPTIONAL: pass --plot PATH or set DIRECTIONAL_CODE_PLOT)
# =============================================================================


def _example_walk(
    alpha: int, beta: int, d: int, start: tuple[int, int] = (2, 9)
) -> tuple[int, int, list, list, list, dict, list, list]:
    """Lattice geometry, one N^alpha E^beta N^alpha ancilla trajectory, and its data support."""
    width, height = beta * d // 2, 2 * alpha * d

    def site(x: int, y: int) -> int:
        k = x // width
        return (x - k * width) * height + (y - k * alpha * d) % height

    coords = [(i // height, i % height) for i in range(width * height)]
    data = [i for i, (x, y) in enumerate(coords) if (x + y) % 2 == 0]
    ancillas = [i for i, (x, y) in enumerate(coords) if (x + y) % 2 == 1]
    x_type = {a: coords[a][0] % 2 == 0 for a in ancillas}
    layers = [(0, 1)] * alpha + [(1, 0)] * beta + [(0, 1)] * alpha
    where = list(range(len(coords)))
    held = list(range(len(coords)))
    target = coords.index(start)
    path = [start]
    support: list[int] = []

    for dx, dy in layers:
        moves = []
        for a in ancillas:
            q = where[a]
            partner = site(coords[q][0] + dx, coords[q][1] + dy)
            if a == target:
                support.append(held[partner])
            moves.append((a, q, partner))
        for a, q, partner in moves:
            state = held[partner]
            where[a], where[state], held[partner], held[q] = partner, q, a, state
            if a == target:
                path.append(coords[partner])
    return width, height, coords, data, ancillas, x_type, path, [coords[s] for s in support]


def save_figure(path: str, noisy: stim.Circuit, runs: dict) -> None:
    """Save the N2E3N2 grid walk and the coherent-to-twirl detection ratio by round."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, orange, aqua, ink_3 = "#2a78d6", "#eb6834", "#1baf7a", "#9e9c96"
    ink, ink_2, grid, surface = "#0b0b0b", "#52514e", "#e4e3de", "#fcfcfb"
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "figure.facecolor": surface,
            "axes.facecolor": surface,
            "savefig.facecolor": surface,
            "font.size": 10,
            "axes.edgecolor": ink_2,
            "axes.labelcolor": ink,
            "axes.titlecolor": ink,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": grid,
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "xtick.color": ink_2,
            "ytick.color": ink_2,
            "legend.frameon": False,
            "lines.linewidth": 2,
            "errorbar.capsize": 0,
        }
    )
    fig = plt.figure(figsize=(10.5, 4.8), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[0.78, 1.32])
    ax_grid = fig.add_subplot(gs[0, 0])
    ax_ratio = fig.add_subplot(gs[0, 1])

    # Left: the 6x16 grid (96 qubits), one N2E3N2 walk and its weight-7 support.
    width, height, coords, data, ancillas, x_type, walk, support_xy = _example_walk(ALPHA, BETA, D)
    ax_grid.grid(False)
    for x in range(width):
        ax_grid.plot([x, x], [0, height - 1], color=grid, linewidth=0.9, zorder=1)
    for y in range(height):
        ax_grid.plot([0, width - 1], [y, y], color=grid, linewidth=0.9, zorder=1)
    support_set = set(support_xy)
    other_data = [coords[q] for q in data if coords[q] not in support_set]
    ax_grid.scatter(
        *zip(*other_data),
        s=26,
        facecolors=surface,
        edgecolors=ink_3,
        linewidths=1.0,
        zorder=2,
        label="data qubit (48)",
    )
    for marker, kind in (("s", True), ("^", False)):
        ax_grid.scatter(
            *zip(*[coords[a] for a in ancillas if x_type[a] == kind]),
            s=22,
            marker=marker,
            facecolors="#d8d6cf",
            edgecolors="none",
            zorder=2,
            label="X / Z ancilla (48)" if kind else None,
        )
    ax_grid.scatter(
        *zip(*support_xy),
        s=68,
        facecolors=orange,
        edgecolors=surface,
        linewidths=1.2,
        zorder=4,
        label="weight-7 X check support",
    )
    for (x0, y0), (x1, y1) in itertools.pairwise(walk):
        ax_grid.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops={
                "arrowstyle": "-|>,head_width=0.22,head_length=0.35",
                "color": blue,
                "lw": 2.2,
                "shrinkA": 3,
                "shrinkB": 4,
            },
            zorder=5,
        )
    ax_grid.scatter(
        [walk[0][0]],
        [walk[0][1]],
        s=72,
        marker="s",
        facecolors=blue,
        edgecolors=surface,
        linewidths=1.2,
        zorder=6,
        label="ancilla N2E3N2 walk",
    )
    ax_grid.annotate(
        "start",
        walk[0],
        xytext=(-8, 0),
        textcoords="offset points",
        ha="right",
        va="center",
        fontsize=8.5,
        color=blue,
        weight="bold",
    )
    ax_grid.set(
        title="N2E3N2 grid (96 qubits)",
        xlabel="grid x",
        ylabel="grid y",
        xlim=(-0.6, width - 0.4),
        ylim=(-0.7, height - 0.3),
        xticks=range(width),
        yticks=range(0, height, 3),
    )
    ax_grid.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, -0.14),
        ncol=2,
        fontsize=8,
        columnspacing=0.9,
        handletextpad=0.35,
    )

    # Right: coherent / twirl detection rate in each round, for each error.
    rounds = by_round(noisy)
    times = np.array(list(rounds))
    ax_ratio.axhline(1.0, color=ink_2, linewidth=1.0, linestyle=":")
    colours = [blue, orange, aqua]
    for (label, (c_dets, t_dets)), colour, offset in zip(runs.items(), colours, (-0.08, 0.0, 0.08)):
        ratios, errors = [], []
        for idx in rounds.values():
            cm, ce = rate(c_dets[:, idx].mean(1))
            tm, te = rate(t_dets[:, idx].mean(1))
            ratios.append(cm / tm)
            errors.append(2 * cm / tm * float(np.hypot(ce / cm, te / tm)))
        ax_ratio.errorbar(
            times + offset,
            ratios,
            yerr=errors,
            color=colour,
            marker="o",
            markeredgecolor=surface,
            markeredgewidth=1.2,
            markersize=6.5,
            elinewidth=1.5,
            label=label,
        )
    ax_ratio.annotate(
        "twirl = coherent",
        (times[-1] - 1.5, 1.0),
        xytext=(0, -3),
        textcoords="offset points",
        ha="center",
        va="top",
        fontsize=8.5,
        color=ink_2,
    )
    ax_ratio.set(
        title=f"Coherent iSWAP errors ÷ their Pauli twirls, [[48,12,4]], SI1000 p={P:g}",
        xlabel="detector round",
        ylabel="detection rate, coherent ÷ twirl (±2σ)",
        xticks=times,
    )
    ax_ratio.legend(loc="upper left", fontsize=8.5)

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# MAIN
# =============================================================================


def main(plot_path: str | None = None):
    print("=" * 86)
    print("  Directional codes: the rotated N2E3N2 code [[48,12,4]] on a grid of iSWAP couplers")
    print("=" * 86)

    print("\n1. The code, from the paper's construction")
    circuit, checks = directional_code(ALPHA, BETA, D, ROUNDS)
    circuit.detector_error_model()  # raises if a detector or observable isn't deterministic
    n, k = checks[True].shape[1], circuit.num_observables
    print(f"  rotated N{ALPHA}E{BETA}N{ALPHA}, d={D}: [[{n},{k}]] on {circuit.num_qubits} qubits")
    print(f"  torus v1=({-BETA * D // 2}, {ALPHA * D}), v2=({BETA * D // 2}, {ALPHA * D})")
    print(f"  stabilisers of weight {2 * ALPHA + BETA}, {2 * ALPHA + BETA} CPSWAP layers a round")
    print(f"  {circuit.num_detectors} detectors and {k} observables, all deterministic")
    hx, hz = load_matrix(AUTHORS_HX), load_matrix(AUTHORS_HZ)
    print(f"  same code as the authors' check matrices: {same_code(checks, hx, hz)}")

    print(f"\n2. The authors' iSWAP circuit, with Deltakit's SI1000(p={P})")
    authors = stim.Circuit.from_file(AUTHORS_CIRCUIT)
    noisy = with_si1000(authors.without_noise(), P)
    identical = noisy.detector_error_model() == authors.detector_error_model()
    counts = Counter(inst.name for inst in noisy.flattened() for _ in inst.target_groups())
    print(
        f"  X-basis memory, {D} rounds, {authors.num_ticks} moments: "
        + "  ".join(f"{g}×{counts[g]}" for g in ("R", "SQRT_X", "S", "ISWAP", "M"))
    )
    print(f"  detector error model identical to the authors' noisy circuit: {identical}")

    print("\n3. Pauli noise: Maestro's Pauli frames against Stim")
    backend = MaestroBackend()
    maestro_dets = backend.simulate(noisy, shots=SHOTS_PAULI, seed=SEED).detection_events
    stim_dets, _ = noisy.compile_detector_sampler(seed=SEED + 1).sample(
        SHOTS_PAULI, separate_observables=True
    )
    m, s = rate(maestro_dets.mean(1)), rate(stim_dets.mean(1))
    print(f"  detection rate, {SHOTS_PAULI:,} shots each:")
    print(f"    Maestro {m[0]:.5f} ± {m[1]:.5f}")
    print(f"    Stim    {s[0]:.5f} ± {s[1]:.5f}   ratio {m[0] / s[0]:.4f}, z {z_score(m, s):+.2f}")

    print(
        f"\n4. Coherent iSWAP errors on every coupler against their Pauli twirls "
        f"(each {TWIRLED:g} per iSWAP)"
    )
    errors = {
        f"conditional phase {CPHASE:.4f}": ("conditional_phase", CPHASE, "same"),
        f"residual phase {RESIDUAL:.4f}, one sign": ("residual_phase", RESIDUAL, "same"),
        f"residual phase {RESIDUAL:.4f}, random signs": ("residual_phase", RESIDUAL, "random"),
    }
    first = by_round(noisy)[0]
    print(f"  detection rate:{'shots':>25}   {'first round':>15}   {'all rounds':>15}")
    runs = {}
    for label, (kind, angle, signs) in errors.items():
        extended, twirled = with_iswap_errors(noisy, kind, angle, signs, seed=SEED)
        c_dets, _ = coherent_detection_events(extended, noisy, SHOTS_COHERENT, TOLERANCE, SEED)
        t_dets, _ = twirled.compile_detector_sampler(seed=SEED).sample(
            SHOTS_TWIRL, separate_observables=True
        )
        runs[label] = (c_dets, t_dets)
        print(f"  {label}")
        rates = {}
        for arm, dets in (
            (f"ExtendedStabilizer (tol={TOLERANCE:g})", c_dets),
            ("Pauli twirl, Stim", t_dets),
        ):
            rates[arm] = (rate(dets[:, first].mean(1)), rate(dets.mean(1)))
            (f, ferr), (a, aerr) = rates[arm]
            print(f"    {arm:<28} {len(dets):>8,}   {f:.4f} ± {ferr:.4f}   {a:.4f} ± {aerr:.4f}")
        (cf, ca), (tf, ta) = rates.values()
        print(
            f"    {'coherent ÷ twirl':<28} {'':>8}   {cf[0] / tf[0]:.3f} (z {z_score(cf, tf):+.1f})"
            f"   {ca[0] / ta[0]:.3f} (z {z_score(ca, ta):+.1f})"
        )
    print(
        "  An iSWAP carries a Z rotation from one qubit to the other along with the state,\n"
        "  so over each run of iSWAPs in one direction the same rotation adds up in angle\n"
        "  on each state, while its twirl adds only probabilities. With random signs the\n"
        "  angles add like a random walk, as the twirl's probabilities do."
    )

    print(f"\n{'=' * 86}")

    out_plot = plot_path or os.environ.get("DIRECTIONAL_CODE_PLOT")
    if out_plot:
        save_figure(out_plot, noisy, runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument(
        "--plot", help="optional path to save a summary figure (requires matplotlib)"
    )
    main(plot_path=parser.parse_args().plot)
