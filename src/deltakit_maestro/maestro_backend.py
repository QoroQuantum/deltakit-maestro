# SPDX-FileCopyrightText: 2026 Qoro Quantum
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Maestro Backend
================

Runs Deltakit QEC circuits on Qoro's Maestro simulator via ``maestro.sinter``.

Maestro executes Stim's in-circuit Pauli channels and measurement flips
directly, while ``maestro.NoiseModel`` supplies hardware noise layers
(isotropic coherent over-rotations, ``T1`` decay) or rate overrides. The
decoder gets the detector error model of the Pauli twirl of whatever is
simulated. A run without coherent noise is Clifford and runs on Maestro's
stabilizer simulator, which samples Pauli noise on Pauli frames; coherent
noise runs on a matrix product state:

    deltakit Circuit ──as_stim_circuit()──▶ noisy stim.Circuit
        ├─ noisy (or strip_gate_noise()) → executed by Maestro
        ├─ noise_params_from_stim()   → rates for maestro.NoiseModel layers
        └─ pauli_twirl_circuit()      → DEM for the decoder

Example::

    from deltakit_maestro import MaestroBackend

    backend = MaestroBackend(max_bond_dimension=32)
    result = backend.simulate(noisy_circuit, shots=1000, noise_type='coherent')
    result.detection_events     # (1000, n_detectors) bool

    sampler = backend.compile_sampler(noisy_circuit)
    dets, obs = sampler.sample_detection_events(1000)

    stats = sinter.collect(
        tasks=[backend.as_sinter_task(noisy_circuit)],
        custom_decoders=backend.sinter_decoders(),
        num_workers=4, max_shots=10_000,
    )
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import maestro
import numpy as np
import sinter
import stim
from maestro.sinter import MaestroCompiledSampler

from .noise import (
    NOISE_KEYS,
    NOISE_TYPES,
    build_noise_model,
    noise_params_from_stim,
    pauli_twirl_circuit,
    strip_gate_noise,
)

# Decoder name that ``as_sinter_task`` tasks carry; ``sinter_decoders()``
# maps it to the Maestro sampler.
SINTER_DECODER = "maestro"

_PAULI_KEYS = {"p_1q", "p_2q", "readout_error"}

# Simulation types that run T1 as amplitude damping on any engine.
_AMPLITUDE_DAMPING_TYPES = (
    maestro.SimulationType.DensityMatrix,
    maestro.SimulationType.MatrixProductOperator,
)
# Pure-state types that draw a branch of the damping from the state on these engines
# (Maestro 0.3.15 and later). Every other type and engine resets the qubit to |0>.
_TRAJECTORY_TYPES = (
    maestro.SimulationType.Statevector,
    maestro.SimulationType.MatrixProductState,
)
_TRAJECTORY_SIMULATORS = (
    maestro.SimulatorType.QCSim,
    maestro.SimulatorType.QiskitAer,
    maestro.SimulatorType.CompositeQCSim,
    maestro.SimulatorType.CompositeQiskitAer,
)

# A Maestro whose QCSim matrix product state takes a chain layout and keeps it
# (mps_initial_layout, mps_routing_strategy="fixed").
_CHAIN_LAYOUT_FIELDS = ("mps_initial_layout", "mps_routing_strategy")
_HAS_FIXED_LAYOUT = "mps_initial_layout" in getattr(maestro.SimulatorConfig, "_fields", ())
# Below this many qubits Maestro's own routing stays within the bond dimension
# and is faster: 3.1 ms a coherent d=3 shot against 7.6 ms with the layout kept.
_LAYOUT_FROM_QUBITS = 26

# Noise keywords that a noise_type never reads.
_UNUSED_KEYS = {
    "pauli": {"coherent", "coherent_signs"},
    "coherent": {"p_1q"},
    "full": set(),
    "none": set(NOISE_KEYS),
}


@dataclass
class SimulationResult:
    """Output of :meth:`MaestroBackend.simulate`.

    Attributes:
        measurements: ``(shots, num_measurements)`` ``uint8`` array in Stim record order.
        detection_events: ``(shots, num_detectors)`` ``bool`` array of fired detectors.
        observable_flips: ``(shots, num_observables)`` ``bool`` array of logical observable flips.
        metadata: Dictionary recording the backend name, shot count, and effective noise config.
    """

    measurements: np.ndarray
    detection_events: np.ndarray
    observable_flips: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def num_measurements(self) -> int:
        """Number of measurements in each shot's record."""
        return self.measurements.shape[1]


def to_stim(circuit: Any) -> stim.Circuit:
    """Convert a Deltakit ``Circuit`` or Stim-compatible object into a native ``stim.Circuit``.

    Args:
        circuit: A Deltakit ``Circuit`` (converted via ``as_stim_circuit()``), a
            ``stim.Circuit``, or a Stim circuit string.

    Returns:
        A native ``stim.Circuit`` instance.
    """
    if hasattr(circuit, "as_stim_circuit"):
        circuit = circuit.as_stim_circuit()
    # Deltakit hands back its own Stim polyfill; round-trip through text.
    return circuit if isinstance(circuit, stim.Circuit) else stim.Circuit(str(circuit))


class MaestroBackend:
    """Maestro simulator backend for Deltakit and Stim QEC circuits.

    Args:
        simulator_type: Maestro execution engine (default ``SimulatorType.QCSim``;
            pass ``SimulatorType.Gpu`` for GPU simulation).
        simulation_type: Explicit ``maestro.SimulationType`` (``Stabilizer``,
            ``MatrixProductState``, ``Statevector``, ``ExtendedStabilizer``, ...).
            When ``None`` (default), the backend chooses per run: ``Stabilizer``
            unless the run includes nonzero coherent noise, in which case it selects
            ``MatrixProductState``. ``Stabilizer`` samples Pauli noise on Pauli
            frames and runs ``T1`` decay shot by shot.
        max_bond_dimension: Maximum MPS/TTN bond dimension χ (default ``32``).
        **config: Additional ``maestro.SimulatorConfig`` fields, except ``seed``
            (pass ``seed=`` to :meth:`simulate` or :meth:`compile_sampler` instead,
            so multi-process ``sinter.collect`` workers do not share a seed).
            ``fixed_backend`` defaults to ``True`` so Maestro honours the chosen
            simulation type rather than redirecting Clifford circuits to Pauli frames.
            On QCSim's CPU MPS, circuits with 26 or more qubits whose active qubits
            all define ``QUBIT_COORDS`` are laid out column by column with
            ``mps_routing_strategy='fixed'`` unless ``mps_initial_layout`` or
            ``mps_routing_strategy`` is explicitly provided here.

    Noise keyword arguments (``p_1q``, ``p_2q``, ``readout_error``, ``t1``,
    ``coherent``, ``coherent_signs``) on the sampling methods below override or
    extend the rates extracted from the input circuit; see :func:`build_noise_model`.
    """

    def __init__(
        self,
        simulator_type: maestro.SimulatorType = maestro.SimulatorType.QCSim,
        simulation_type: maestro.SimulationType | None = None,
        max_bond_dimension: int = 32,
        **config,
    ):
        if "seed" in config:
            raise ValueError(
                "Pass seed= to simulate() or compile_sampler(), not to "
                "MaestroBackend: every sinter.collect worker would share it"
            )
        self.simulator_type = simulator_type
        self.simulation_type = simulation_type
        self.max_bond_dimension = max_bond_dimension
        self.extra_config = config
        self.config_for("pauli")  # Reject bad SimulatorConfig fields now.

    def config_for(self, noise_type: str = "pauli", **noise) -> maestro.SimulatorConfig:
        """Return the ``maestro.SimulatorConfig`` used for a run with the given noise.

        When ``self.simulation_type`` is ``None``, a run selects ``Stabilizer``
        unless ``noise_type`` is ``'coherent'`` or ``'full'`` with nonzero coherent
        strength. Because ``config_for`` does not inspect a circuit, when neither
        ``coherent`` nor ``p_2q`` is passed it assumes the circuit's ``p_2q`` is
        nonzero and returns ``MatrixProductState``; compiled samplers inspect the
        actual circuit and resolve ``p_2q == 0`` to ``Stabilizer``.

        ``fixed_backend`` defaults to ``True`` unless overridden on the backend,
        ensuring noiseless MPS truncation checks actually run on the MPS rather
        than Maestro's Clifford Pauli-frame fast path.

        Args:
            noise_type: One of ``'pauli'``, ``'coherent'``, ``'full'``, or ``'none'``.
            **noise: Optional noise keyword overrides (such as ``coherent`` or ``p_2q``).

        Returns:
            Configured ``maestro.SimulatorConfig`` instance.
        """
        simulation_type = self.simulation_type
        if simulation_type is None:
            strength = noise.get("coherent", noise.get("p_2q"))
            clifford = noise_type not in ("coherent", "full") or strength == 0
            simulation_type = (
                maestro.SimulationType.Stabilizer
                if clifford
                else maestro.SimulationType.MatrixProductState
            )
        return maestro.SimulatorConfig(
            simulator_type=self.simulator_type,
            simulation_type=simulation_type,
            max_bond_dimension=self.max_bond_dimension,
            **{"fixed_backend": True, **self.extra_config},
        )

    def as_sinter_task(
        self,
        circuit: Any,
        noise_type: str = "pauli",
        json_metadata: dict | None = None,
        **noise,
    ) -> sinter.Task:
        """Package a circuit and its matched Detector Error Model as a ``sinter.Task``.

        For ``'pauli'`` and ``'full'`` without Pauli overrides (``p_1q``, ``p_2q``,
        ``readout_error``), the noisy Stim circuit is kept intact so Maestro executes
        its in-circuit Pauli channels and measurement flips directly. Otherwise, gate
        depolarizing noise is stripped via :func:`strip_gate_noise` (preserving idle,
        reset, and un-overridden readout noise) and replaced by ``maestro.NoiseModel``
        layers stored in ``json_metadata['noise']`` for Sinter workers.

        The task's DEM comes from :meth:`twirled_circuit` (or from the input circuit
        itself when ``noise_type='none'``). Graphlike decomposition is enabled when
        supported (for matching decoders) and skipped automatically for non-graphlike
        codes such as bivariate bicycle qLDPC codes.

        Args:
            circuit: Deltakit ``Circuit`` or ``stim.Circuit`` to package.
            noise_type: One of ``'pauli'``, ``'coherent'``, ``'full'``, or ``'none'``.
            json_metadata: Optional user metadata dictionary merged into the task
                alongside ``'noise'``.
            **noise: Optional noise overrides (``p_1q``, ``p_2q``, ``readout_error``,
                ``t1``, ``coherent``, ``coherent_signs``).

        Returns:
            A ``sinter.Task`` configured with ``decoder='maestro'`` for use with
            :meth:`sinter_decoders` in ``sinter.collect``.
        """
        noisy = to_stim(circuit)
        task_circuit, params = _plan(noisy, noise_type, noise)
        dem_circuit = noisy if noise_type == "none" else self._twirl(task_circuit, params)
        try:
            dem = dem_circuit.detector_error_model(decompose_errors=True)
        except ValueError:
            dem = dem_circuit.detector_error_model()
        return sinter.Task(
            circuit=task_circuit,
            detector_error_model=dem if len(dem) else None,
            decoder=SINTER_DECODER,
            json_metadata={**(json_metadata or {}), "noise": params},
        )

    def twirled_circuit(
        self,
        circuit: Any,
        noise_type: str = "pauli",
        **noise,
    ) -> stim.Circuit:
        """Return a ``stim.Circuit`` containing the exact Pauli twirl of the simulated noise.

        Its detector error model is the one :meth:`as_sinter_task` supplies to the
        decoder. Sampling this circuit with the default ``noise_type='pauli'`` gives
        the Pauli-twirled baseline to compare a coherent or ``T1`` simulation against.
        For ``'pauli'`` without overrides, this returns a copy of the input circuit.

        Args:
            circuit: Deltakit ``Circuit`` or ``stim.Circuit``.
            noise_type: One of ``'pauli'``, ``'coherent'``, ``'full'``, or ``'none'``.
            **noise: Optional noise overrides matching those passed to :meth:`simulate`,
                :meth:`compile_sampler`, or :meth:`as_sinter_task`.

        Returns:
            A ``stim.Circuit`` with Pauli-twirled noise channels inserted.
        """
        task_circuit, params = _plan(to_stim(circuit), noise_type, noise)
        return self._twirl(task_circuit, params)

    def compile_sampler(
        self,
        circuit: Any,
        noise_type: str = "pauli",
        decoder: str | sinter.Decoder | None = "pymatching",
        seed: int | None = None,
        **noise,
    ) -> MaestroCompiledSampler:
        """Compile a reusable ``MaestroCompiledSampler`` for repeated sampling.

        ``decoder`` is compiled against ``sampler.task.detector_error_model`` and
        used only by ``sampler.sample()``; ``sampler.sample_detection_events()`` and
        ``sampler.sample_measurements()`` do not invoke the decoder. Pass
        ``decoder='vacuous'`` or ``None`` for undecoded statistics or when decoding
        detection events externally. Returned shots are randomly ordered so any
        slice is an unbiased sample.

        Args:
            circuit: Deltakit ``Circuit`` or ``stim.Circuit``.
            noise_type: One of ``'pauli'``, ``'coherent'``, ``'full'``, or ``'none'``.
            decoder: Decoder name (e.g. ``'pymatching'``, ``'vacuous'``), a
                ``sinter.Decoder`` implementing ``compile_decoder_for_dem``, or ``None``.
            seed: Optional integer random seed for reproducible sampling.
            **noise: Optional noise overrides (``p_1q``, ``p_2q``, ``readout_error``,
                ``t1``, ``coherent``, ``coherent_signs``).

        Returns:
            Compiled ``maestro.sinter.MaestroCompiledSampler``.
        """
        task = self.as_sinter_task(circuit, noise_type, **noise)
        return self._sampler(task, decoder, seed)

    def simulate(
        self,
        circuit: Any,
        shots: int,
        noise_type: str = "pauli",
        seed: int | None = None,
        **noise,
    ) -> SimulationResult:
        """Simulate ``shots`` and return measurements, detection events, and observable flips.

        Args:
            circuit: Deltakit ``Circuit`` or ``stim.Circuit``.
            shots: Number of circuit shots to sample.
            noise_type: One of ``'pauli'``, ``'coherent'``, ``'full'``, or ``'none'``.
            seed: Optional integer random seed for reproducible sampling.
            **noise: Optional noise overrides (``p_1q``, ``p_2q``, ``readout_error``,
                ``t1``, ``coherent``, ``coherent_signs``).

        Returns:
            :class:`SimulationResult` containing ``measurements``,
            ``detection_events``, ``observable_flips``, and ``metadata``.
        """
        task = self.as_sinter_task(circuit, noise_type, **noise)
        measurements = self._sampler(task, None, seed).sample_measurements(shots)
        dets, obs = task.circuit.compile_m2d_converter().convert(
            measurements=measurements, separate_observables=True
        )
        return SimulationResult(
            measurements=measurements.astype(np.uint8),
            detection_events=dets,
            observable_flips=obs,
            metadata={
                "backend": type(self).__name__,
                "shots": shots,
                "noise": task.json_metadata["noise"],
            },
        )

    def sinter_decoders(
        self,
        decoder: str | sinter.Decoder | None = "pymatching",
    ) -> dict[str, sinter.Sampler]:
        """Build the ``custom_decoders`` mapping for ``sinter.collect``.

        Args:
            decoder: Underlying decoder name (default ``'pymatching'``), a
                ``sinter.Decoder`` implementing ``compile_decoder_for_dem``, or ``None``.

        Returns:
            Dictionary ``{'maestro': sampler}`` to pass as ``custom_decoders=`` to
            ``sinter.collect`` when running tasks from :meth:`as_sinter_task`.
        """
        return {SINTER_DECODER: _SinterSampler(self, decoder)}

    def _sampler(
        self,
        task: sinter.Task,
        decoder: str | sinter.Decoder | None,
        seed: int | None,
    ) -> MaestroCompiledSampler:
        meta = task.json_metadata
        params = meta.get("noise", {}) if isinstance(meta, dict) else {}
        config = self.config_for(**_layers(params))
        self._lay_out_chain(config, task.circuit)
        return MaestroCompiledSampler(
            task,
            noise_model=_noise_model_for_task(task),
            config=config,
            decoder="vacuous" if decoder is None else decoder,
            seed=seed,
        )

    def _lay_out_chain(self, config: maestro.SimulatorConfig, circuit: stim.Circuit) -> None:
        """Lay a matrix product state out by the circuit's qubit coordinates.

        A surface code in column order needs a bond dimension that grows with
        its width only: χ=64 for a noiseless rotated d=5 memory. Maestro's
        own layout search and routing leave qubits where a gate moved them;
        the order drifts, and d=5 in Deltakit's numbering still truncates at
        χ=256. So on QCSim's CPU MPS, for a circuit on more than 25 qubits
        whose every qubit in use has coordinates, the qubits go on the chain
        column by column (``mps_initial_layout``) and stay there
        (``mps_routing_strategy='fixed'``). Smaller circuits keep Maestro's
        routing, which is faster there. Either field passed to the backend
        leaves both to the caller.
        """
        if (
            not _HAS_FIXED_LAYOUT
            or config.simulation_type != maestro.SimulationType.MatrixProductState
            or config.simulator_type != maestro.SimulatorType.QCSim
            or any(name in self.extra_config for name in _CHAIN_LAYOUT_FIELDS)
            or circuit.num_qubits < _LAYOUT_FROM_QUBITS
        ):
            return
        layout = _column_layout(circuit)
        if layout is not None:
            config.mps_initial_layout = layout
            config.mps_routing_strategy = "fixed"

    def _twirl(self, task_circuit: stim.Circuit, params: dict[str, Any]) -> stim.Circuit:
        # Twirl T1 as the type that runs applies it: the automatic choice too.
        layers = _layers(params)
        amplitude_damping = _runs_amplitude_damping(self.config_for(**layers))
        return pauli_twirl_circuit(task_circuit, **layers, amplitude_damping=amplitude_damping)

    def __repr__(self) -> str:
        simulation_type = "auto" if self.simulation_type is None else repr(self.simulation_type)
        return (
            f"MaestroBackend(simulator_type={self.simulator_type!r}, "
            f"simulation_type={simulation_type}, "
            f"max_bond_dimension={self.max_bond_dimension})"
        )


class _SinterSampler(sinter.Sampler):
    """Builds each task's sampler the way ``compile_sampler`` does, per worker."""

    def __init__(self, backend: MaestroBackend, decoder: str | sinter.Decoder | None):
        self.backend = backend
        self.decoder = decoder

    def compiled_sampler_for_task(self, task: sinter.Task) -> sinter.CompiledSampler:
        # Seeded sinter.collect is unsupported: workers can't split seed streams.
        return self.backend._sampler(task, self.decoder, None)


def _plan(
    noisy: stim.Circuit,
    noise_type: str,
    noise: dict[str, float],
) -> tuple[stim.Circuit, dict[str, Any]]:
    """The circuit Maestro runs and the ``NoiseModel`` layers added to it.

    ``params['stim_noise']`` says whether the circuit keeps all of its own
    Stim noise; the other entries are ``build_noise_model`` arguments. When it
    doesn't, only the gate noise (and an overridden readout error) is removed
    and the ``NoiseModel`` supplies its replacement; idle, reset and
    measurement noise stay in the circuit.
    """
    if noise_type not in NOISE_TYPES:
        raise ValueError(f"noise_type must be one of {NOISE_TYPES}, got {noise_type!r}")
    unknown = noise.keys() - set(NOISE_KEYS)
    if unknown:
        raise TypeError(f"Unknown noise keywords {sorted(unknown)}; expected {NOISE_KEYS}")
    unused = noise.keys() & _UNUSED_KEYS[noise_type]
    if unused:
        raise ValueError(f"{sorted(unused)} have no effect with noise_type={noise_type!r}")

    keep = noise_type in ("pauli", "full") and not (_PAULI_KEYS & noise.keys())
    if noise_type == "none":
        layers, task_circuit = {}, noisy.without_noise()
    elif keep:
        # The circuit's Stim noise is the Pauli layer; the NoiseModel only adds
        # coherent and T1 noise on top, the coherent strength defaulting to p_2q.
        layers, task_circuit = dict(noise), noisy
        if noise_type == "full" and "coherent" not in noise:
            layers["coherent"] = noise_params_from_stim(noisy)["p_2q"]
    else:
        # The NoiseModel replaces the gate noise, and the readout error only if
        # overridden; the circuit's M(p) already carries it otherwise.
        rates = noise_params_from_stim(noisy)
        layers = {"p_1q": rates["p_1q"], "p_2q": rates["p_2q"], **noise}
        task_circuit = strip_gate_noise(noisy, readout="readout_error" in noise)
    return task_circuit, {"noise_type": noise_type, "stim_noise": keep, **layers}


def _column_layout(circuit: stim.Circuit) -> list[int] | None:
    """The circuit's qubits in chain order: by (x, y, ...) coordinate, column by
    column, then the indices no instruction uses. ``None`` when a qubit that is
    used has no coordinates, or there is nothing to lay out."""
    coords = circuit.get_final_qubit_coordinates()
    if len(coords) < 2:
        return None
    used = set()
    for instruction in circuit.flattened():
        if instruction.name in (
            "QUBIT_COORDS",
            "DETECTOR",
            "OBSERVABLE_INCLUDE",
            "SHIFT_COORDS",
            "TICK",
        ):
            continue
        used.update(t.qubit_value for t in instruction.targets_copy() if t.qubit_value is not None)
    if not used <= coords.keys():
        return None
    placed = sorted(coords, key=lambda q: tuple(coords[q]))
    return placed + [q for q in range(circuit.num_qubits) if q not in coords]


def _layers(params: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in params.items() if k != "stim_noise"}


def _runs_amplitude_damping(config: maestro.SimulatorConfig) -> bool:
    """Whether a run with ``config`` applies ``T1`` as amplitude damping, not a reset."""
    if config.simulation_type in _AMPLITUDE_DAMPING_TYPES:
        return True
    return (
        config.simulation_type in _TRAJECTORY_TYPES
        and config.simulator_type in _TRAJECTORY_SIMULATORS
    )


def _noise_model_for_task(task: sinter.Task) -> maestro.NoiseModel | None:
    """Build the supplementary ``maestro.NoiseModel`` for a ``sinter.Task``."""
    meta = task.json_metadata
    if not isinstance(meta, dict) or "noise" not in meta:
        return None
    nm = build_noise_model(task.circuit, **_layers(meta["noise"]))
    return nm if nm.has_any() else None
