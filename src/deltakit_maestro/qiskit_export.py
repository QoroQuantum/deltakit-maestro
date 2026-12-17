# SPDX-FileCopyrightText: 2026 Qoro Quantum
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Qiskit export
=============

Turns a Deltakit or Stim QEC circuit into the noiseless Qiskit circuit a device
simulator or hardware runs. The noise then comes from whatever runs it, and
:func:`~deltakit_maestro.result_from_counts` reads the counts back::

    deltakit Circuit ──to_qiskit()──▶ qiskit.QuantumCircuit ──▶ device simulator or hardware
                                                                        │ counts
    detection events, observable flips ◀──result_from_counts()──────────┘

Qiskit is an optional dependency: ``pip install "deltakit-maestro[qiskit]"``.
"""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING, Any

import stim

from .maestro_backend import to_stim

if TYPE_CHECKING:
    from qiskit import QuantumCircuit

_BARRIERS = ("round", "tick", "none")

# Stim gates with a Qiskit gate of their own, and the QuantumCircuit method that adds it.
# Every other Stim unitary is synthesised from Stim's matrix; see _decomposition.
_DIRECT = {
    "X": "x",
    "Y": "y",
    "Z": "z",
    "H": "h",
    "S": "s",
    "S_DAG": "sdg",
    "SQRT_X": "sx",
    "SQRT_X_DAG": "sxdg",
    "CX": "cx",
    "CY": "cy",
    "CZ": "cz",
    "SWAP": "swap",
    "ISWAP": "iswap",
}
_RESETS = {"R": "Z", "RX": "X", "RY": "Y"}
_MEASURES = {"M": "Z", "MX": "X", "MY": "Y"}
_MEASURE_RESETS = {"MR": "Z", "MRX": "X", "MRY": "Y"}
# Dropped: the idle time comes from the schedule of the circuit that runs.
_IDLES = ("I", "II")
_ANNOTATIONS = ("QUBIT_COORDS", "SHIFT_COORDS", "DETECTOR", "OBSERVABLE_INCLUDE")

# Gates that take a basis to Z before a measurement, and Z to the basis after a reset.
_TO_Z = {"Z": (), "X": ("h",), "Y": ("sdg", "h")}
_FROM_Z = {"Z": (), "X": ("h",), "Y": ("h", "s")}


def to_qiskit(circuit: Any, *, barriers: str = "round") -> QuantumCircuit:
    """Convert a Deltakit or Stim circuit into a noiseless Qiskit ``QuantumCircuit``.

    The result is the circuit to hand to a device simulator or to hardware: it
    keeps the gates, resets and measurements, and drops the noise, which then comes
    from whatever runs it. Classical bit ``k`` is Stim measurement record ``k``, so
    :func:`result_from_counts` turns the counts back into the detection events and
    observable flips of ``circuit``. Needs the ``qiskit`` extra:
    ``pip install "deltakit-maestro[qiskit]"``.

    What the circuit keeps:

    - **Qubits:** the Stim qubits that a gate, reset or measurement acts on,
      renumbered ``0..k-1`` in ascending order. ``metadata['stim_qubits']`` lists
      the Stim index of each wire.
    - **Gates:** every one- and two-qubit Clifford gate of Stim. Those Qiskit has a
      gate for (``X Y Z H S S_DAG SQRT_X SQRT_X_DAG CX CY CZ SWAP ISWAP``) become
      that gate; the others become an equivalent sequence of ``h``, ``s``, ``sdg``,
      Pauli and ``cx`` gates.
    - **Resets and measurements:** ``R``, ``M`` and ``MR`` in the Z, X and Y bases,
      with the basis change written as gates around a Z-basis ``reset`` or
      ``measure``. After ``MX`` or ``MY`` the gates that undo the basis change are
      left out when the qubit is reset next or never used again, where they cannot
      change an outcome.

    What it drops: every noise channel, the flip probability of ``M(p)``, the idles
    ``I`` and ``II`` (idle time comes from the schedule), ``QUBIT_COORDS``,
    ``SHIFT_COORDS``, ``DETECTOR`` and ``OBSERVABLE_INCLUDE``. ``REPEAT`` blocks are
    unrolled.

    Args:
        circuit: A Deltakit ``Circuit``, a ``stim.Circuit`` or a Stim circuit string.
        barriers: Where to put barriers across all qubits. A barrier makes every
            qubit wait for the slowest one and stops a transpiler merging gates
            across it, so this chooses the schedule that runs, and with it the idle
            noise:

            - ``'round'`` (default): one barrier after each readout block that more
              operations follow. A readout block is a run of consecutive Stim
              measurement and reset instructions; ``TICK``, noise and annotations
              between them don't end it. On a memory circuit that is one barrier
              after the first resets and one after each round's readout, with
              the layers inside a round free to be scheduled as soon as their
              qubits are. Gates that the circuit has after its last measurement
              are kept, so they get a barrier before them too. The rule is a
              heuristic for memory circuits.
            - ``'tick'``: one barrier for each Stim ``TICK`` that has operations
              before and after it. Every layer then starts on all qubits together,
              which is the schedule a layer-by-layer Stim noise model such as
              SI1000 assumes. On a circuit not yet in the device's native gates,
              single-qubit gates cannot merge across layers.
            - ``'none'``: no barriers. Every gate is scheduled as soon as its
              qubits are free.

    Returns:
        A ``qiskit.QuantumCircuit`` with one classical register of
        ``num_measurements`` bits.

    Raises:
        ImportError: If Qiskit is not installed.
        ValueError: If ``barriers`` is not one of the three above, or the circuit
            has an instruction without a translation: a measurement of a Pauli
            product (``MPP``, ``MXX``, ``MYY``, ``MZZ``), ``MPAD``, ``SPP`` or
            ``SPP_DAG``, a heralded channel, a gate controlled by a measurement
            record (``rec[-k]``) or a sweep bit, or an inverted measurement target
            (``M !0``).
    """
    if barriers not in _BARRIERS:
        raise ValueError(f"barriers must be one of {_BARRIERS}, got {barriers!r}")
    quantum_circuit, _ = _qiskit()
    stim_circuit = to_stim(circuit).flattened()
    steps = _steps(stim_circuit)

    stim_qubits = sorted({q for kind, _, qubits in steps if kind != "tick" for q in qubits})
    wire = {q: i for i, q in enumerate(stim_qubits)}
    qc = quantum_circuit(
        len(stim_qubits), stim_circuit.num_measurements, metadata={"stim_qubits": stim_qubits}
    )

    def apply(gates: tuple[str, ...], target: int) -> None:
        for gate in gates:
            getattr(qc, gate)(target)

    record = 0
    barrier_due = False
    layer_has_operations = False
    in_readout = False
    for (kind, name, qubits), restore in zip(steps, _restores(steps), strict=True):
        if kind == "tick":
            if barriers == "tick" and layer_has_operations:
                barrier_due, layer_has_operations = True, False
            continue
        is_readout = kind != "gate"
        if barriers == "round" and in_readout and not is_readout:
            barrier_due = True
        in_readout = is_readout
        # A barrier is added only once an operation follows it, so none is left at the end.
        if barrier_due:
            qc.barrier()
            barrier_due = False
        layer_has_operations = True

        wires = [wire[q] for q in qubits]
        if kind == "gate":
            for gate, operands in _decomposition(name):
                getattr(qc, gate)(*(wires[i] for i in operands))
        elif kind == "reset":
            qc.reset(wires[0])
            apply(_FROM_Z[_RESETS[name]], wires[0])
        else:
            basis = _MEASURES[name] if kind == "measure" else _MEASURE_RESETS[name]
            apply(_TO_Z[basis], wires[0])
            qc.measure(wires[0], record)
            record += 1
            if kind == "measure_reset":
                qc.reset(wires[0])
            if kind == "measure_reset" or restore:
                apply(_FROM_Z[basis], wires[0])
    return qc


def _qiskit():
    """Qiskit's ``QuantumCircuit`` and ``Clifford``, imported when first needed."""
    try:
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import Clifford
    except ImportError as error:
        raise ImportError(
            'to_qiskit needs Qiskit. Install it with: pip install "deltakit-maestro[qiskit]"'
        ) from error
    return QuantumCircuit, Clifford


def _steps(circuit: stim.Circuit) -> list[tuple[str, str, tuple[int, ...]]]:
    """The operations to translate, one per target group, as ``(kind, name, stim qubits)``.

    ``kind`` is ``'gate'``, ``'reset'``, ``'measure'``, ``'measure_reset'`` or
    ``'tick'``. Noise, idles and annotations are left out.
    """
    steps = []
    for instruction in circuit:
        name = instruction.name
        if name == "TICK":
            steps.append(("tick", name, ()))
            continue
        if name in _IDLES or name in _ANNOTATIONS:
            continue
        gate = stim.gate_data(name)
        if name in _RESETS:
            kind = "reset"
        elif name in _MEASURES:
            kind = "measure"
        elif name in _MEASURE_RESETS:
            kind = "measure_reset"
        elif gate.is_noisy_gate and not gate.produces_measurements:
            continue
        elif gate.is_unitary and (gate.is_single_qubit_gate or gate.is_two_qubit_gate):
            kind = "gate"
        else:
            raise _untranslatable(instruction)
        targets = instruction.targets_copy()
        if not all(t.is_qubit_target and not t.is_inverted_result_target for t in targets):
            raise _untranslatable(instruction)
        qubits = [t.value for t in targets]
        size = 2 if gate.is_two_qubit_gate else 1
        steps.extend((kind, name, tuple(qubits[i : i + size])) for i in range(0, len(qubits), size))
    return steps


def _untranslatable(instruction: stim.CircuitInstruction) -> ValueError:
    return ValueError(
        f"to_qiskit cannot translate the Stim instruction {str(instruction)!r}. It translates "
        "one- and two-qubit Clifford gates, and resets and measurements of single qubits, "
        "on plain qubit targets"
    )


def _restores(steps: list[tuple[str, str, tuple[int, ...]]]) -> list[bool]:
    """For each step, whether a measurement must be followed by undoing its basis change.

    It must when the qubit's next operation is anything but a reset. Before a reset,
    or when nothing follows, the qubit's state is never read.
    """
    restores = [False] * len(steps)
    next_is_reset: dict[int, bool] = {}
    for i in range(len(steps) - 1, -1, -1):
        kind, _, qubits = steps[i]
        if kind == "measure":
            restores[i] = next_is_reset.get(qubits[0]) is False
        for q in qubits:
            next_is_reset[q] = kind == "reset"
    return restores


@cache
def _decomposition(name: str) -> tuple[tuple[str, tuple[int, ...]], ...]:
    """The Qiskit gates for a Stim unitary, as ``(QuantumCircuit method, operand positions)``.

    A gate without a Qiskit gate of its own is synthesised from Stim's matrix.
    Stim's little-endian matrix has the gate's first target as its least
    significant qubit, as Qiskit's has qubit 0.
    """
    gate = stim.gate_data(name)
    if name in _DIRECT:
        return ((_DIRECT[name], (0, 1) if gate.is_two_qubit_gate else (0,)),)
    _, clifford = _qiskit()
    synthesised = clifford.from_matrix(gate.tableau.to_unitary_matrix(endian="little")).to_circuit()
    return tuple(
        (inst.operation.name, tuple(synthesised.find_bit(q).index for q in inst.qubits))
        for inst in synthesised.data
    )
