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
