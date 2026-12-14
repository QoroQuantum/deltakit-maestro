# SPDX-FileCopyrightText: 2026 Qoro Quantum
# SPDX-License-Identifier: GPL-3.0-or-later

from collections import Counter

import numpy as np
import pytest
import stim

from deltakit_maestro import SimulationResult, result_from_counts, to_stim

# Record 100: only the first measurement fires.
ONE_HOT = stim.Circuit("X 0\nM 0 1 2\nDETECTOR rec[-3]\nOBSERVABLE_INCLUDE(0) rec[-3]")


def histogram(measurements: np.ndarray, bit_order: str) -> dict[str, int]:
    """Counts as a simulator (``'maestro'``) or Qiskit (``'qiskit'``) would report them."""
    keys = ("".join("1" if bit else "0" for bit in row) for row in measurements)
    return dict(Counter(key if bit_order == "maestro" else key[::-1] for key in keys))


@pytest.mark.parametrize("bit_order", ["maestro", "qiskit"])
@pytest.mark.parametrize("fixture", ["si1000", "si1000_d2"])
def test_counts_come_back_as_stims_detection_events(fixture, bit_order, request):
    deltakit_circuit = request.getfixturevalue(fixture)
    circuit = to_stim(deltakit_circuit)
    sampled = circuit.compile_sampler(seed=7).sample(300)
    counts = histogram(sampled, bit_order)

    result = result_from_counts(deltakit_circuit, counts, bit_order=bit_order)

    # Rows come back grouped by outcome, in the order of the histogram.
    first_seen = list(dict.fromkeys(row.tobytes() for row in sampled))
    grouped = np.concatenate(
        [sampled[[row.tobytes() == key for row in sampled]] for key in first_seen]
    )
    dets, obs = circuit.compile_m2d_converter().convert(
        measurements=grouped, separate_observables=True
    )
    assert isinstance(result, SimulationResult)
    assert result.measurements.dtype == np.uint8
    np.testing.assert_array_equal(result.measurements, grouped)
    np.testing.assert_array_equal(result.detection_events, dets)
    np.testing.assert_array_equal(result.observable_flips, obs)
    assert dets.any()
    assert result.metadata == {"backend": "counts", "shots": 300, "bit_order": bit_order}


def test_maestro_order_reads_character_k_as_bit_k():
    result = result_from_counts(ONE_HOT, {"100": 2}, bit_order="maestro")
    np.testing.assert_array_equal(result.measurements, [[1, 0, 0], [1, 0, 0]])
    assert not result.detection_events.any()
    assert not result.observable_flips.any()


def test_qiskit_order_reads_bit_0_from_the_right():
    result = result_from_counts(ONE_HOT, {"001": 1}, bit_order="qiskit")
    np.testing.assert_array_equal(result.measurements, [[1, 0, 0]])


def test_wrong_bit_order_scrambles_the_record():
    result = result_from_counts(ONE_HOT, {"001": 1}, bit_order="maestro")
    np.testing.assert_array_equal(result.measurements, [[0, 0, 1]])
    assert result.detection_events.all()


def test_rows_are_grouped_by_outcome_in_histogram_order():
    result = result_from_counts(ONE_HOT, {"000": 1, "100": 2, "110": 1}, bit_order="maestro")
    np.testing.assert_array_equal(result.measurements, [[0, 0, 0], [1, 0, 0], [1, 0, 0], [1, 1, 0]])
    assert result.metadata["shots"] == 4


def test_spaces_between_registers_are_ignored():
    spaced = result_from_counts(ONE_HOT, {"1 00": 1, "0 10": 2}, bit_order="maestro")
    plain = result_from_counts(ONE_HOT, {"100": 1, "010": 2}, bit_order="maestro")
    np.testing.assert_array_equal(spaced.measurements, plain.measurements)


def test_keys_that_differ_only_in_spaces_are_merged():
    result = result_from_counts(ONE_HOT, {"1 00": 1, "010": 1, "100": 2}, bit_order="maestro")
    np.testing.assert_array_equal(result.measurements, [[1, 0, 0], [1, 0, 0], [1, 0, 0], [0, 1, 0]])


def test_numpy_integer_counts_are_accepted():
    result = result_from_counts(ONE_HOT, {"100": np.int64(3)}, bit_order="maestro")
    assert result.measurements.shape == (3, 3)


def test_circuit_without_detectors_gives_empty_columns(trivial_circuit):
    result = result_from_counts(trivial_circuit, {"00": 1, "11": 1}, bit_order="qiskit")
    assert result.measurements.shape == (2, 2)
    assert result.detection_events.shape == (2, 0)
    assert result.observable_flips.shape == (2, 0)


@pytest.mark.parametrize(
    ("counts", "message"),
    [
        ({}, "empty"),
        ({"10": 1}, "3 measurements"),
        ({"1000": 1}, "3 measurements"),
        ({"1a0": 1}, "0 and 1"),
        ({"102": 1}, "0 and 1"),
        ({"100": 1.5}, "integer"),
        ({"100": True}, "integer"),
        ({"100": -1}, "integer"),
    ],
)
def test_bad_histogram_raises(counts, message):
    with pytest.raises(ValueError, match=message):
        result_from_counts(ONE_HOT, counts, bit_order="maestro")


def test_maestro_keys_padded_to_the_qubit_count_are_rejected_with_the_reason():
    # Maestro pads a key with zeros up to the number of qubits. Cutting it silently
    # could hide a misaligned record, so the error says what happened instead.
    with pytest.raises(ValueError, match="pads each key with zeros"):
        result_from_counts("X 0\nM 0", {"100": 8}, bit_order="maestro")


def test_bit_order_is_required_and_checked():
    with pytest.raises(TypeError):
        result_from_counts(ONE_HOT, {"100": 1})
    with pytest.raises(ValueError, match="bit_order"):
        result_from_counts(ONE_HOT, {"100": 1}, bit_order="little")
