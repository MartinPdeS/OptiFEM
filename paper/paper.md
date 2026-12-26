---
title: "OptiFEM: Finite element workflows for photonics and coupled physics in Python"
tags: [Python, finite elements, photonics, multiphysics]
authors:
  - name: Martin Poinsinet de Sivry-Houle
bibliography: paper.bib
---

**Working draft for author review.** Confirm authorship, affiliations, identifiers,
software version, public development history and independent research use before
submission. Replace the development results with an archived, reproducible run.

# Summary

OptiFEM is an open-source finite element engine for studying optical devices
and their electrical, thermal and mechanical environments. A Python program
can define a waveguide, resolve its material interfaces, compute vector modes
and follow an observable as the grid changes. A separate application, OptiFEM
Studio, provides interactive geometry and field inspection. Researchers can
repeat engine calculations without running a graphical interface.

# Statement of need

A small difference between two large quantities can set a device's response.
In a birefringent fiber the accumulated phase difference is proportional to the
difference between the effective indices of two polarization modes. Agreement
in either index alone says little about the reliability of that difference.
A researcher needs to select the same physical pair across grids, measure the
sensitivity of the difference, and inspect how a second discretization treats
material interfaces. OptiFEM exposes these steps through the same programming
interface used to construct the model.

# State of the field

Researchers can assemble finite element forms in Python with packages such as
scikit-fem [@Gustafsson2020]. OptiFEM targets workflows in which the user also
needs optical mode selection, wavelength sweeps, material models and checks on
device observables. A separate benchmark repository allows a researcher to
inspect the reference calculation and rerun it against an installed engine.
No performance ranking follows from the examples here.

# Software design

The Python interface connects geometry, material data, function spaces and
solvers. Native kernels handle numerical operations. In the inclusion-fiber
example, a fitted triangular mesh follows the material boundary. The mapping
of the interface and the order of the vector field can be varied separately.
Using a shared curved mesh for two field orders isolates sensitivity to the
field approximation at fixed geometry. A second calculation samples the
permittivity on a staggered Cartesian grid, changing the representation of the
same interfaces. Both calculations retain a finite computational window.

# Sensitivity and validation

A material study can ask how the temperature at a sensor changes when
conductivity varies away from the heat source. For a fixed load and a
linear measurement, the implementation solves a second system with the
measurement weights as its right-hand side. It reuses the constrained
factorization and contracts the two local gradients to obtain one
derivative per element. A separate elasticity implementation contracts
stress and strain at fixed Poisson ratio. The tests compare directional
derivatives with centered perturbations, including measurements distinct
from the applied loads.

In the development example `examples/material_gradient.py`, a 1 W source
heats a plate of unit depth with a fixed-temperature left edge. The
calculated mean rise at a remote sensor is 0.13445 K. An increase in
conductivity confined to the upper half has a local slope of
−0.006154 K per W/(m K). Halving the conductivity perturbation from
0.01 to 0.005 W/(m K) reduces the absolute difference between the
centered and adjoint slopes from 1.47 × 10⁻⁹ to 3.69 × 10⁻¹⁰ in
the same slope units. This tests differentiation of the discrete
problem. Mesh error and uncertainty in conductivity require separate
experiments.

The [validation checklist](https://github.com/MartinPdeS/OptiFEM-Benchmarks/blob/fc5fc05/STATUS.md)
reports 92 development studies. Only three of these compare against
measured devices. For instance, B01 compares five acoustic resonances
with the measurements in [Table 3 of Chen and Chen](https://msvlab.ntou.edu.tw/paper/eabe/eabe-01.pdf).
The largest discrepancy falls from 5.44% at 48 intervals to 4.97% at
192 intervals. The latter just meets the 5% screening criterion.
The second comparison on this geometry uses boundary elements and
provides no additional experimental sample.

# Research impact statement

The [OptiFEM benchmark library](https://github.com/MartinPdeS/OptiFEM-Benchmarks)
documents a reproducible question about polarization splitting. The original
F05 comparison found a discrepancy of approximately 28% in the index gap.
The development study P01 changes both the finite element approximation and
the Cartesian reference. On its finest level the cubic gap was 0.000178983
and the Cartesian gap was 0.000175676. Their relative difference was 1.88%.
The quadratic and cubic values differed by only 0.0013%. Agreement between
orders alone would therefore understate the discrepancy between methods.
Neither calculation measures the physical uncertainty in a fabricated fiber.

These results demonstrate an internal research workflow. Evidence of external
use, including a citable study and the software version used, remains to be
documented by the authors.

# AI usage disclosure

OpenAI Codex assisted with implementation, test design, benchmark execution,
interpretation and drafting. Before submission the authors must confirm the
model identifiers and scope of use, independently review the code, numerical
claims and citations, and document their verification. This draft records no
author approval.

# References
