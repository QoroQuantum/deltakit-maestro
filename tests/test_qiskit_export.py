# SPDX-FileCopyrightText: 2026 Qoro Quantum
# SPDX-License-Identifier: GPL-3.0-or-later

import sys

import maestro
import pytest
import stim
from qiskit import QuantumCircuit, qasm2
from qiskit.quantum_info import Operator

from deltakit_maestro import result_from_counts, to_qiskit, to_stim

# Unitary gates that to_qiskit translates: every one but the idles, which it drops, and
# the Pauli product rotations, which it rejects.
UNITARY_GATES = sorted(
    name
    for name, gate in stim.gate_data().items()
    if gate.is_unitary and name not in ("I", "II", "SPP", "SPP_DAG")
)


def ops(qc: QuantumCircuit) -> list[tuple]:
    """Each instruction as (name, qubit indices, clbit indices)."""
    return [
        (
            inst.operation.name,
            tuple(qc.find_bit(q).index for q in inst.qubits),
            tuple(qc.find_bit(c).index for c in inst.clbits),
        )
        for inst in qc.data
    ]


def names(qc: QuantumCircuit) -> list[str]:
    return [inst.operation.name for inst in qc.data]


@pytest.mark.parametrize("name", UNITARY_GATES)
def test_unitary_gate_matches_stims_matrix(name):
    gate = stim.gate_data(name)
    targets = "0 1" if gate.is_two_qubit_gate else "0"
    qc = to_qiskit(f"{name} {targets}", barriers="none")
    expected = Operator(gate.tableau.to_unitary_matrix(endian="little"))
    assert Operator(qc).equiv(expected)


def test_two_qubit_gate_keeps_its_target_order():
    qc = to_qiskit("CX 1 0\nCY 0 1", barriers="none")
    assert ops(qc) == [("cx", (1, 0), ()), ("cy", (0, 1), ())]


def test_classical_bit_k_is_measurement_record_k():
    qc = to_qiskit(
        """
        R 0 1 2
        H 0
        M 2 0
        MX 1
        MR 0
        MRX 2 1
        M 1
        """,
        barriers="none",
    )
    measured = [(qubits[0], clbits[0]) for name, qubits, clbits in ops(qc) if name == "measure"]
    assert measured == [(2, 0), (0, 1), (1, 2), (0, 3), (2, 4), (1, 5), (1, 6)]
    assert qc.num_clbits == 7


def test_qubits_are_renumbered_in_ascending_order():
    qc = to_qiskit("H 5\nCX 5 9\nM 9 2", barriers="none")
    assert qc.num_qubits == 3
    assert qc.metadata["stim_qubits"] == [2, 5, 9]
    assert ops(qc) == [
        ("h", (1,), ()),
        ("cx", (1, 2), ()),
        ("measure", (2,), (0,)),
        ("measure", (0,), (1,)),
    ]


def test_qubits_without_an_operation_get_no_wire():
    qc = to_qiskit("QUBIT_COORDS(0, 0) 7\nI 3\nX_ERROR(0.1) 4\nH 1\nM 1")
    assert qc.metadata["stim_qubits"] == [1]
    assert qc.num_qubits == 1


def test_noise_annotations_and_idles_leave_no_instruction():
    qc = to_qiskit(
        """
        QUBIT_COORDS(0, 0) 0
        R 0 1
        X_ERROR(0.1) 0
        H 0
        DEPOLARIZE1(0.01) 0
        I 1
        II 0 1
        CX 0 1
        DEPOLARIZE2(0.01) 0 1
        CORRELATED_ERROR(0.1) X0 Z1
        M(0.02) 0 1
        DETECTOR rec[-1] rec[-2]
        OBSERVABLE_INCLUDE(0) rec[-1]
        SHIFT_COORDS(0, 1)
        """,
        barriers="none",
    )
    assert names(qc) == ["reset", "reset", "h", "cx", "measure", "measure"]
    assert all(not inst.operation.params for inst in qc.data)


def test_repeat_blocks_are_unrolled():
    qc = to_qiskit("R 0\nREPEAT 3 {\n    H 0\n    M 0\n}", barriers="none")
    assert names(qc) == ["reset"] + ["h", "measure"] * 3
    assert qc.num_clbits == 3


def test_resets_prepare_their_basis():
    assert names(to_qiskit("R 0")) == ["reset"]
    assert names(to_qiskit("RX 0")) == ["reset", "h"]
    assert names(to_qiskit("RY 0")) == ["reset", "h", "s"]


def test_measure_resets_measure_then_prepare_their_basis():
    assert names(to_qiskit("MR 0")) == ["measure", "reset"]
    assert names(to_qiskit("MRX 0")) == ["h", "measure", "reset", "h"]
    assert names(to_qiskit("MRY 0")) == ["sdg", "h", "measure", "reset", "h", "s"]


@pytest.mark.parametrize(
    ("circuit", "expected"),
    [
        # Reused without a reset: the basis change is undone.
        ("MX 0\nH 0\nM 0", ["h", "measure", "h", "h", "measure"]),
        ("MY 0\nM 0", ["sdg", "h", "measure", "h", "s", "measure"]),
        ("MX 0\nMR 0", ["h", "measure", "h", "measure", "reset"]),
        ("MX 0 0", ["h", "measure", "h", "h", "measure"]),
        # Reset next, or never used again: undoing it could not change an outcome.
        ("MX 0\nR 0\nM 0", ["h", "measure", "reset", "measure"]),
        ("MX 0\nRX 0", ["h", "measure", "reset", "h"]),
        ("MX 0", ["h", "measure"]),
        ("MY 0", ["sdg", "h", "measure"]),
        # Noise and idles in between are not a use.
        ("MX 0\nX_ERROR(0.1) 0\nI 0\nTICK\nR 0", ["h", "measure", "reset"]),
    ],
)
def test_basis_is_restored_after_a_measurement_only_when_it_matters(circuit, expected):
    assert names(to_qiskit(circuit, barriers="none")) == expected


def test_restored_basis_reproduces_stims_outcomes():
    # MX leaves |+> or |->, so a second MX must repeat the first. Without the
    # restoring H the second measurement would be random.
    circuit = stim.Circuit("RX 0\nMX 0\nMX 0\nDETECTOR rec[-1] rec[-2]")
    result = _run_on_maestro(circuit, to_qiskit(circuit), shots=64)
    assert not result.detection_events.any()


@pytest.mark.parametrize("basis", ["", "X", "Y"])
def test_resets_and_measurements_agree_in_every_basis(basis):
    # Each measurement of a basis state prepared in the same basis is certain, so
    # every detector is silent only if all the basis changes are right. H on the
    # second qubit makes its Z measurement random, to tell runs apart.
    circuit = stim.Circuit(f"""
        R{basis} 0
        R 1
        H 1
        M{basis} 0
        DETECTOR rec[-1]
        M{basis} 0
        DETECTOR rec[-1]
        MR{basis} 0
        DETECTOR rec[-1]
        M{basis} 0
        DETECTOR rec[-1]
        M 1
        MR{basis} 0
        DETECTOR rec[-1]
        MR{basis} 0
        DETECTOR rec[-1]
    """)
    assert circuit.detector_error_model().num_detectors == 6  # Stim agrees they are certain.
    result = _run_on_maestro(circuit, to_qiskit(circuit, barriers="none"), shots=64)
    assert result.measurements[:, 4].any() and not result.measurements[:, 4].all()
    assert not result.detection_events.any()


def test_tick_barriers_separate_the_layers():
    qc = to_qiskit(
        """
        TICK
        R 0 1
        TICK
        TICK
        H 0
        TICK
        CX 0 1
        DEPOLARIZE2(0.01) 0 1
        TICK
        M 0 1
        TICK
        """,
        barriers="tick",
    )
    assert names(qc) == [
        "reset",
        "reset",
        "barrier",
        "h",
        "barrier",
        "cx",
        "barrier",
        "measure",
        "measure",
    ]
    assert all(len(inst.qubits) == 2 for inst in qc.data if inst.operation.name == "barrier")


def test_round_barriers_follow_each_readout_block():
    qc = to_qiskit(
        """
        R 0 1 2
        TICK
        H 1
        TICK
        CX 1 0
        TICK
        CX 1 2
        TICK
        H 1
        TICK
        M 1
        X_ERROR(0.01) 1
        TICK
        R 1
        TICK
        H 1
        TICK
        CX 1 0
        TICK
        CX 1 2
        TICK
        H 1
        TICK
        M 1
        TICK
        M 0 2
        DETECTOR rec[-1] rec[-2] rec[-3]
        """
    )
    round_gates = ["h", "cx", "cx", "h"]
    assert names(qc) == (
        ["reset"] * 3
        + ["barrier"]
        + round_gates
        + ["measure", "reset", "barrier"]
        + round_gates
        + ["measure"] * 3
    )
    assert all(len(inst.qubits) == 3 for inst in qc.data if inst.operation.name == "barrier")


def test_round_barrier_does_not_split_a_multi_target_basis_measurement():
    qc = to_qiskit("RX 0 1\nCX 0 1\nMX 0 1\nH 0")
    assert names(qc) == (
        ["reset", "h", "reset", "h", "barrier", "cx"]
        + ["h", "measure", "h", "h", "measure", "barrier", "h"]
    )


def test_gates_after_the_last_measurement_are_kept_behind_a_round_barrier():
    # Deltakit's compiled circuits end this way. The gates change no outcome, but
    # removing them would change the circuit that runs.
    qc = to_qiskit("R 0\nH 0\nM 0\nTICK\nH 0")
    assert names(qc) == ["reset", "barrier", "h", "measure", "barrier", "h"]


def test_round_is_the_default():
    circuit = "R 0\nH 0\nM 0"
    assert names(to_qiskit(circuit)) == names(to_qiskit(circuit, barriers="round"))
    assert names(to_qiskit(circuit)) == ["reset", "barrier", "h", "measure"]


def test_no_barriers_on_request(si1000):
    assert "barrier" in names(to_qiskit(si1000))
    assert "barrier" not in names(to_qiskit(si1000, barriers="none"))


def test_unknown_barriers_value_raises():
    with pytest.raises(ValueError, match="barriers"):
        to_qiskit("H 0", barriers="rounds")


@pytest.mark.parametrize(
    ("circuit", "named"),
    [
        ("MPP X0*X1", "MPP"),
        ("MXX 0 1", "MXX"),
        ("MYY 0 1", "MYY"),
        ("MZZ 0 1", "MZZ"),
        ("MPAD 0", "MPAD"),
        ("SPP X0*X1", "SPP"),
        ("HERALDED_ERASE(0.1) 0", "HERALDED_ERASE"),
        ("HERALDED_PAULI_CHANNEL_1(0.01, 0.01, 0.01, 0.01) 0", "HERALDED_PAULI_CHANNEL_1"),
        ("M 0\nCX rec[-1] 1", r"CX rec\[-1\] 1"),
        ("CZ sweep[0] 1", r"CZ sweep\[0\] 1"),
        ("M !0", "M !0"),
    ],
)
def test_untranslatable_instruction_raises_and_is_named(circuit, named):
    with pytest.raises(ValueError, match=named):
        to_qiskit(circuit)


def test_deltakit_circuit_converts(si1000):
    qc = to_qiskit(si1000)
    circuit = to_stim(si1000)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 17
    assert qc.num_clbits == circuit.num_measurements
    assert names(qc).count("measure") == circuit.num_measurements


def test_missing_qiskit_names_the_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "qiskit", None)
    with pytest.raises(ImportError, match=r'pip install "deltakit-maestro\[qiskit\]"'):
        to_qiskit("H 0")


def _run_on_maestro(circuit, qc: QuantumCircuit, shots: int):
    """Run the exported circuit noiselessly, as a device simulator would, and read it back."""
    parser = maestro.QasmToCirc()
    parsed = parser.parse_and_translate(qasm2.dumps(qc))
    assert not parser.failed(), parser.get_error_message()
    counts = parsed.execute(shots=shots)["counts"]
    return result_from_counts(circuit, counts, bit_order="maestro")


@pytest.mark.parametrize("fixture", ["si1000", "si1000_x"])
@pytest.mark.parametrize("barriers", ["round", "tick", "none"])
def test_noiseless_round_trip_fires_no_detector(fixture, barriers, request):
    # The first round's stabiliser outcomes are random, so a wrong record order,
    # basis change or bit order fires detectors.
    circuit = request.getfixturevalue(fixture)
    result = _run_on_maestro(circuit, to_qiskit(circuit, barriers=barriers), shots=32)
    assert result.measurements.shape == (32, to_stim(circuit).num_measurements)
    assert len({row.tobytes() for row in result.measurements}) > 1
    assert not result.detection_events.any()
    assert not result.observable_flips.any()
