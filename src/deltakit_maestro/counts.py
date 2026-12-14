# SPDX-FileCopyrightText: 2026 Qoro Quantum
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Counts read-back
================

Turns the counts a device simulator or hardware returns for a circuit exported
with :func:`~deltakit_maestro.to_qiskit` back into Stim measurement records,
detection events and observable flips::

    qc = to_qiskit(circuit)
    counts = ...  # run qc on a device simulator or on hardware
    result = result_from_counts(circuit, counts, bit_order="qiskit")
    result.detection_events     # (shots, n_detectors) bool
"""

from __future__ import annotations

import numbers
from collections.abc import Mapping
from typing import Any

import numpy as np
from maestro.sinter import counts_to_measurements

from .maestro_backend import SimulationResult, to_stim

_BIT_ORDERS = ("maestro", "qiskit")


def result_from_counts(
    circuit: Any,
    counts: Mapping[str, int],
    *,
    bit_order: str,
) -> SimulationResult:
    """Read a counts histogram back into measurements, detection events and observable flips.

    The counts must come from running the circuit that
    :func:`~deltakit_maestro.to_qiskit` made from ``circuit``, or any circuit
    whose classical bit ``k`` holds Stim measurement record ``k``.

    Args:
        circuit: The Deltakit ``Circuit``, ``stim.Circuit`` or Stim circuit string
            whose detectors and observables define the result. Its measurements
            must be in the same order as in the circuit given to ``to_qiskit``.
        counts: Number of shots for each outcome, as ``{bitstring: shots}``. Each
            bitstring has one character, ``0`` or ``1``, per measurement. Spaces,
            which Qiskit puts between classical registers, are ignored.
        bit_order: Which end of a bitstring holds classical bit 0. It has no
            default, because the wrong value scrambles the record without an error:

            - ``'maestro'``: character ``k`` is classical bit ``k``. Maestro's
              counts are in this order. For a circuit with more qubits than
              measurements, Maestro pads each key with zeros on the right, up to
              the number of qubits. Such keys are rejected like any other of the
              wrong length: keep the first ``num_measurements`` characters.
            - ``'qiskit'``: classical bit 0 is the rightmost character. Qiskit's
              counts, and those of hardware run through Qiskit, are in this order.

    Returns:
        :class:`SimulationResult` with one row per shot. A histogram doesn't keep
        the order of the shots: the rows are grouped by outcome, in the order of
        ``counts``, so a slice of them is not a random sample. ``metadata`` holds
        ``backend='counts'``, the number of shots and ``bit_order``.

    Raises:
        ValueError: If ``bit_order`` is not one of the two above, ``counts`` is
            empty, a bitstring's length is not the circuit's number of
            measurements, a bitstring has a character other than ``0`` and ``1``,
            or a count is not a non-negative integer. Bitstrings are never
            truncated or padded.
    """
    if bit_order not in _BIT_ORDERS:
        raise ValueError(f"bit_order must be one of {_BIT_ORDERS}, got {bit_order!r}")
    stim_circuit = to_stim(circuit)
    num_measurements = stim_circuit.num_measurements
    if not counts:
        raise ValueError("counts is empty: there are no shots to read")

    merged: dict[str, int] = {}
    for key, count in counts.items():
        bits = key.replace(" ", "")
        if len(bits) != num_measurements:
            message = (
                f"The circuit has {num_measurements} measurements, "
                f"but the bitstring {key!r} has {len(bits)} bits"
            )
            if bit_order == "maestro" and len(bits) > num_measurements:
                message += (
                    ". For a circuit with more qubits than classical bits, Maestro pads "
                    "each key with zeros on the right, up to the number of qubits. If "
                    f"that is the cause, keep the first {num_measurements} characters of each key"
                )
            raise ValueError(message)
        if set(bits) - {"0", "1"}:
            raise ValueError(f"A bitstring may hold only 0 and 1, got {key!r}")
        if isinstance(count, bool) or not isinstance(count, numbers.Integral) or count < 0:
            raise ValueError(f"A count must be a non-negative integer, got {count!r} for {key!r}")
        if bit_order == "qiskit":
            bits = bits[::-1]
        merged[bits] = merged.get(bits, 0) + int(count)

    shots = sum(merged.values())
    measurements = counts_to_measurements(merged, num_measurements, shots)
    dets, obs = stim_circuit.compile_m2d_converter().convert(
        measurements=measurements, separate_observables=True
    )
    return SimulationResult(
        measurements=measurements.astype(np.uint8),
        detection_events=dets,
        observable_flips=obs,
        metadata={"backend": "counts", "shots": shots, "bit_order": bit_order},
    )
