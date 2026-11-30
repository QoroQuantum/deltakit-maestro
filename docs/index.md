# deltakit-maestro

```{include} ../README.md
:start-after: <!-- start-docs -->
:end-before: <!-- end-docs -->
```

```{toctree}
:hidden:

guide
benchmarks
examples/index
api
changelog
```

## Explore the documentation

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} Guide
:link: guide
:link-type: doc

Understand when to use Maestro, how to sample and sweep circuits with Sinter,
how noise layers and Pauli-twirled DEMs are built, and how to validate MPS bond
dimensions.
:::

:::{grid-item-card} Examples
:link: examples/index
:link-type: doc

Follow step-by-step runnable tutorials—from a plain Stim repetition code to
custom per-qubit noise models, qLDPC BP-OSD decoding, and a visual coherent
noise notebook.
:::

:::{grid-item-card} Benchmarks
:link: benchmarks
:link-type: doc

Explore accuracy and scaling studies comparing coherent noise and `T1` decay
against their Pauli twirls, exact statevectors, and Stim across surface,
repetition, and bivariate bicycle codes.
:::

:::{grid-item-card} API reference
:link: api
:link-type: doc

Complete class, method, and helper documentation for `MaestroBackend`,
`SimulationResult`, and the Stim/Maestro noise translation utilities.
:::

::::

`deltakit-maestro` is open source under GPL-3.0-or-later at
[github.com/QoroQuantum/deltakit-maestro](https://github.com/QoroQuantum/deltakit-maestro)
([CITATION.cff](https://github.com/QoroQuantum/deltakit-maestro/blob/main/CITATION.cff)).
For the underlying simulator and circuit framework, see the
[Maestro documentation](https://qoroquantum.github.io/maestro/) and the
[Deltakit documentation](https://deltakit.riverlane.com/).
