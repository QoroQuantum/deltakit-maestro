API reference
=============

.. module:: deltakit_maestro

Everything below is imported directly from ``deltakit_maestro``. Most workflows
need only :class:`MaestroBackend`; see the :doc:`guide` for conceptual details
and :doc:`examples/index` for complete runnable scripts.

Backend
-------

.. autoclass:: MaestroBackend

   .. automethod:: simulate
   .. automethod:: compile_sampler
   .. automethod:: as_sinter_task
   .. automethod:: sinter_decoders
   .. automethod:: twirled_circuit
   .. automethod:: config_for

.. autoclass:: SimulationResult
   :members: num_measurements

.. data:: SINTER_DECODER
   :value: 'maestro'

   The custom decoder key assigned to tasks returned by
   :meth:`MaestroBackend.as_sinter_task`. :meth:`MaestroBackend.sinter_decoders`
   maps this key to a Maestro-backed Sinter sampler.

Noise translation
-----------------

Low-level helpers used internally by :class:`MaestroBackend` to convert circuits,
separate gate noise from idle/reset/readout noise, build a
:class:`maestro.NoiseModel`, and construct its Pauli twirl. Use these directly
when building custom per-qubit or per-coupler noise models (see
:doc:`guide/noise` and :doc:`examples/custom_noise_model`).

.. autofunction:: to_stim
.. autofunction:: noise_params_from_stim
.. autofunction:: strip_gate_noise
.. autofunction:: build_noise_model
.. autofunction:: pauli_twirl_circuit

.. data:: NOISE_TYPES
   :value: ('pauli', 'coherent', 'full', 'none')

   Valid ``noise_type`` mode names accepted by :class:`MaestroBackend`,
   :func:`build_noise_model`, and :func:`pauli_twirl_circuit`.

.. data:: NOISE_KEYS
   :value: ('p_1q', 'p_2q', 'readout_error', 't1', 'coherent')

   Valid noise keyword arguments accepted by :class:`MaestroBackend` methods to
   override or extend rates extracted from a circuit.

Qiskit export and read-back
---------------------------

For noise that belongs to whatever runs the circuit, a device simulator or
hardware: :func:`to_qiskit` exports the noiseless circuit, and
:func:`result_from_counts` reads the counts back (see :doc:`guide/qiskit`).
``to_qiskit`` needs the optional ``qiskit`` extra.

.. autofunction:: to_qiskit
.. autofunction:: result_from_counts
