# SPDX-FileCopyrightText: 2026 Qoro Quantum
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Noise Translation
==================

Deltakit noise → ``maestro.NoiseModel``, and back to Stim for the decoder.

Maestro executes Stim's in-circuit Pauli noise (``DEPOLARIZE1/2``,
``X/Y/Z_ERROR``, ``PAULI_CHANNEL_1/2``) and measurement flips (``M(p)``)
natively. A ``maestro.NoiseModel`` supplies hardware noise layers (coherent
over-rotations, ``T1`` decay) or replaces the circuit's *gate* noise: the
depolarizing after gates, which ``strip_gate_noise`` takes out of the circuit.
Idle, reset and measurement noise stay in the circuit. The rates it finds map
onto the model:

    DEPOLARIZE2(p) after 2-qubit gates → ``set_2q_depolarizing`` per pair
    DEPOLARIZE1(p) after 1-qubit gates → ``set_all_1q_gate_depolarizing``
    M(p) measurement flips             → ``set_all_readout_error`` (overrides only)

``pauli_twirl_circuit`` goes the other way: it writes the Pauli twirl of
those layers back into the Stim circuit, so the decoder's detector error
model describes the noise Maestro actually simulates.
"""

from __future__ import annotations

import math
import warnings
from collections import Counter

import maestro
import stim

NOISE_TYPES = ("pauli", "coherent", "full", "none")
NOISE_KEYS = ("p_1q", "p_2q", "readout_error", "t1", "coherent", "coherent_signs")
COHERENT_SIGNS = ("random", "fixed")

_MEASUREMENTS = {"M", "MZ", "MX", "MY", "MR", "MRZ", "MRX", "MRY"}
# Stim's identities, which Maestro runs as idles: a NoiseModel adds no gate noise after them.
_IDLES = {"I", "II"}


def noise_params_from_stim(noisy: stim.Circuit) -> dict[str, float]:
    """Extract gate depolarizing and readout flip rates from a noisy ``stim.Circuit``.

    Gate error rates come from the after-gate ``DEPOLARIZE1`` and ``DEPOLARIZE2``
    targets identified by :func:`strip_gate_noise` (selecting the most frequent
    rate, breaking ties toward the larger rate). Readout error comes from the
    maximum ``M(p)``-family measurement flip argument. Emits a ``UserWarning`` if
    multiple distinct rates exist for the same category, since a single uniform
    rate replaces them.

    Args:
        noisy: Input ``stim.Circuit`` containing Stim noise instructions.

    Returns:
        Dictionary ``{'p_1q', 'p_2q', 'readout_error'}`` ready to unpack into
        :func:`build_noise_model`.
    """
    _, gate_rates = _split_gate_noise(noisy)
    readout = {
        inst.gate_args_copy()[0]
        for inst in noisy.flattened()
        if inst.name in _MEASUREMENTS and inst.gate_args_copy()
    }
    params = {
        "p_1q": _dominant(gate_rates[1]),
        "p_2q": _dominant(gate_rates[2]),
        "readout_error": max(readout, default=0.0),
    }
    for name, key, rates in (
        ("single-qubit gate", "p_1q", set(gate_rates[1])),
        ("two-qubit gate", "p_2q", set(gate_rates[2])),
        ("measurement flip", "readout_error", readout),
    ):
        if len(rates) > 1:
            warnings.warn(
                f"Circuit has several {name} rates {sorted(rates)}; using {params[key]} everywhere",
                stacklevel=2,
            )
    return params


def _dominant(rates: Counter) -> float:
    """The rate that follows the most gates, the larger on a tie, 0 if none."""
    return max(rates, key=lambda p: (rates[p], p), default=0.0)


def strip_gate_noise(noisy: stim.Circuit, readout: bool = False) -> stim.Circuit:
    """Return ``noisy`` without the ``DEPOLARIZE1``/``DEPOLARIZE2`` channels following gates.

    A ``DEPOLARIZE1`` or ``DEPOLARIZE2`` target is classified as gate noise if
    its qubit's most recent operation was a unitary gate (other than ``I`` or
    ``II``) of the same arity with no intervening noise. Deltakit places gate
    noise after the next ``TICK``, merged into the same instruction as idle noise
    on other qubits; ``strip_gate_noise`` splits each instruction's targets so
    gate noise is removed while idle, reset, measurement, and non-depolarizing
    channels stay intact. Returns a flattened circuit (``REPEAT`` blocks unrolled).

    Args:
        noisy: Input ``stim.Circuit``.
        readout: If ``True``, also strip measurement flip probabilities from
            ``M(p)``-family instructions so a ``maestro.NoiseModel`` can supply
            readout error instead.

    Returns:
        Flattened ``stim.Circuit`` with after-gate depolarizing targets removed.
    """
    return _split_gate_noise(noisy, readout)[0]


def _split_gate_noise(
    noisy: stim.Circuit,
    readout: bool = False,
) -> tuple[stim.Circuit, dict[int, Counter]]:
    """``strip_gate_noise``'s circuit, and the rates it stripped by arity."""
    out = stim.Circuit()
    rates: dict[int, Counter] = {1: Counter(), 2: Counter()}
    # qubit -> partner of its latest unfollowed gate (-1 for a 1-qubit gate)
    pending: dict[int, int] = {}
    for inst in noisy.flattened():
        name, targets = inst.name, inst.targets_copy()
        args = inst.gate_args_copy()
        gate = stim.gate_data(name)

        if name in ("DEPOLARIZE1", "DEPOLARIZE2"):
            arity = 1 if name == "DEPOLARIZE1" else 2
            kept = []
            for i in range(0, len(targets), arity):
                group = targets[i : i + arity]
                qubits = [t.value for t in group]
                partners = qubits[::-1] if arity == 2 else [-1]
                if all(pending.get(q) == partner for q, partner in zip(qubits, partners)):
                    for q in qubits:
                        del pending[q]
                    rates[arity][args[0]] += 1
                else:
                    kept += group
            if kept:
                out.append(name, kept, args)
            continue

        if name in _MEASUREMENTS and args and readout:
            out.append(name, targets)
        else:
            out.append(inst)

        if gate.is_unitary and name not in _IDLES:
            arity = 2 if gate.is_two_qubit_gate else 1
            for i in range(0, len(targets), arity):
                qubits = [t.value for t in targets[i : i + arity]]
                partners = qubits[::-1] if arity == 2 else [-1]
                pending.update(zip(qubits, partners))
        elif gate.is_unitary or gate.is_reset or gate.produces_measurements:
            for t in targets:
                if t.is_qubit_target:
                    pending.pop(t.value, None)
    return out, rates


def build_noise_model(
    circuit: stim.Circuit,
    noise_type: str = "pauli",
    *,
    p_1q: float = 0.0,
    p_2q: float = 0.0,
    readout_error: float = 0.0,
    t1: float = 0.0,
    coherent: float | None = None,
    coherent_signs: str = "random",
) -> maestro.NoiseModel:
    """Build a ``maestro.NoiseModel`` for ``circuit``.

    Args:
        circuit: ``stim.Circuit`` supplying the qubit count and the two-qubit
            gate pairs that receive two-qubit depolarizing noise.
        noise_type: How gate errors are realised: ``'pauli'`` (stochastic
            depolarizing), ``'coherent'`` (isotropic coherent over-rotations of
            angle ``2 * arcsin(sqrt(p))`` about a Bloch body diagonal after every
            gate), ``'full'`` (both Pauli and coherent), or ``'none'`` (empty model).
        p_1q: Depolarizing probability after single-qubit gates.
        p_2q: Two-qubit depolarizing probability after two-qubit gates.
        readout_error: Symmetric measurement flip probability.
        t1: Per-gate ``T1`` decay probability γ. ``DensityMatrix`` and
            ``MatrixProductOperator`` apply amplitude damping γ; ``Statevector``
            and ``MatrixProductState`` sample one trajectory branch per shot on
            the QCSim and Qiskit Aer engines; all other simulation types and
            engines reset the qubit to ``|0⟩`` with probability γ.
        coherent: Per-qubit infidelity of the coherent over-rotation applied
            after every one- and two-qubit gate. Defaults to ``p_2q``.
        coherent_signs: ``'random'`` (default) draws each qubit's body-diagonal
            axis once per shot; ``'fixed'`` rotates every qubit about
            ``(+1, +1, +1) / sqrt(3)`` in every shot (requires Maestro > 0.3.16).

    Returns:
        Configured ``maestro.NoiseModel`` instance.
    """
    if noise_type not in NOISE_TYPES:
        raise ValueError(f"noise_type must be one of {NOISE_TYPES}, got {noise_type!r}")
    _check_coherent_signs(coherent_signs)
    nm = maestro.NoiseModel()
    if noise_type == "none":
        return nm

    n = circuit.num_qubits
    if noise_type in ("pauli", "full"):
        if p_1q:
            nm.set_all_1q_gate_depolarizing(n, p_1q)
        if p_2q:
            for a, b in _two_qubit_pairs(circuit):
                nm.set_2q_depolarizing(a, b, p_2q)
    p_coh = _coherent_rate(noise_type, p_2q, coherent)
    if p_coh:
        nm.set_all_coherent_depolarizing(n, p_coh)
        if coherent_signs == "fixed":
            if not hasattr(nm, "set_coherent_signs_fixed"):
                raise RuntimeError(
                    "coherent_signs='fixed' needs a Maestro after 0.3.16, whose NoiseModel "
                    "has set_coherent_signs_fixed"
                )
            nm.set_coherent_signs_fixed(True)
    if readout_error:
        nm.set_all_readout_error(n, readout_error)
    if t1:
        nm.set_all_t1(n, t1)
    return nm


def pauli_twirl_circuit(
    circuit: stim.Circuit,
    noise_type: str = "pauli",
    *,
    p_1q: float = 0.0,
    p_2q: float = 0.0,
    readout_error: float = 0.0,
    t1: float = 0.0,
    coherent: float | None = None,
    coherent_signs: str = "random",
    amplitude_damping: bool = False,
) -> stim.Circuit:
    """Return ``circuit`` with the Pauli twirl of :func:`build_noise_model`'s layers inserted.

    Places each twirled Pauli channel immediately after every unitary gate
    (except ``I`` and ``II``, which Maestro treats as idles), matching where
    Maestro injects ``NoiseModel`` channels at runtime. Existing Stim noise in
    ``circuit`` is preserved (with ``readout_error`` composed onto ``M(p)``
    flips). Coherent over-rotations twirl to ``DEPOLARIZE1(coherent)``
    regardless of ``coherent_signs``.

    Args:
        circuit: Base ``stim.Circuit`` to augment.
        noise_type: One of ``'pauli'``, ``'coherent'``, ``'full'``, or ``'none'``.
        p_1q: Single-qubit gate depolarizing probability.
        p_2q: Two-qubit gate depolarizing probability.
        readout_error: Additional symmetric measurement flip probability.
        t1: Per-gate ``T1`` decay probability γ.
        coherent: Coherent over-rotation infidelity (defaults to ``p_2q``).
        coherent_signs: ``'random'`` or ``'fixed'`` (validated for consistency;
            both share the same Pauli twirl).
        amplitude_damping: If ``True``, twirl ``T1`` as amplitude damping
            ``PAULI_CHANNEL_1(γ/4, γ/4, (1-√(1-γ))²/4)`` (matching
            ``DensityMatrix``, ``MatrixProductOperator``, and QCSim/Qiskit Aer
            ``Statevector``/``MatrixProductState``). If ``False`` (default),
            twirl ``T1`` as a probabilistic reset ``PAULI_CHANNEL_1(γ/4, γ/4, γ/4)``
            (matching ``Stabilizer`` and other engines).

    Returns:
        A ``stim.Circuit`` whose detector error model matches the Pauli twirl of
        the simulated noise.
    """
    if noise_type not in NOISE_TYPES:
        raise ValueError(f"noise_type must be one of {NOISE_TYPES}, got {noise_type!r}")
    _check_coherent_signs(coherent_signs)
    pauli = noise_type in ("pauli", "full")
    p_coh = _coherent_rate(noise_type, p_2q, coherent)
    if noise_type == "none" or not (pauli and (p_1q or p_2q) or p_coh or readout_error or t1):
        return circuit.copy()
    if amplitude_damping:
        t1_channel = [t1 / 4, t1 / 4, (1 - math.sqrt(1 - t1)) ** 2 / 4]
    else:
        t1_channel = [t1 / 4] * 3

    out = stim.Circuit()
    for inst in circuit.flattened():
        name, targets, args = inst.name, inst.targets_copy(), inst.gate_args_copy()
        if name in _MEASUREMENTS and readout_error:
            # Maestro composes its readout flip after the measurement's own.
            own = args[0] if args else 0.0
            out.append(name, targets, own + readout_error - 2 * own * readout_error)
            continue
        gate = stim.gate_data(name)
        if not gate.is_unitary or name in _IDLES:
            out.append(inst)
            continue
        # Maestro injects noise after each gate, so split the instruction.
        arity = 2 if gate.is_two_qubit_gate else 1
        for i in range(0, len(targets), arity):
            group = targets[i : i + arity]
            out.append(name, group, args)
            if pauli and arity == 1 and p_1q:
                out.append("DEPOLARIZE1", group, p_1q)
            if pauli and arity == 2 and p_2q:
                out.append("DEPOLARIZE2", group, p_2q)
            if p_coh:
                out.append("DEPOLARIZE1", group, p_coh)
            if t1:
                out.append("PAULI_CHANNEL_1", group, t1_channel)
    return out


def _check_coherent_signs(coherent_signs: str) -> None:
    if coherent_signs not in COHERENT_SIGNS:
        raise ValueError(f"coherent_signs must be one of {COHERENT_SIGNS}, got {coherent_signs!r}")


def _coherent_rate(noise_type: str, p_2q: float, coherent: float | None) -> float:
    if noise_type not in ("coherent", "full"):
        return 0.0
    return p_2q if coherent is None else coherent


def _two_qubit_pairs(circuit: stim.Circuit) -> set[tuple[int, int]]:
    pairs = set()
    for inst in circuit.flattened():
        gate = stim.gate_data(inst.name)
        if gate.is_unitary and gate.is_two_qubit_gate and inst.name not in _IDLES:
            qubits = [t.value for t in inst.targets_copy()]
            pairs.update(zip(qubits[::2], qubits[1::2]))
    return pairs
