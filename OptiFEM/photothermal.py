"""Self-consistent absorption, thermal expansion and index feedback."""

from dataclasses import dataclass
import numpy as np
from .coupling import CoupledSystem
from .forms import AffineElements
from .mechanics import ElasticSolid, ElasticResult
from .multiphysics import StaticField, ThermalSolver
from .scattering import FreeSpaceResult, solve_scattering_3d
from .space import FunctionSpace
from .core.arrays import _magnitude, _real, _numeric


@dataclass(frozen=True)
class PhotothermalResult:
    """Full optical mesh fields, physical-domain temperature, mechanics and index defects."""

    optical: FreeSpaceResult
    temperature: StaticField
    deformation: ElasticResult | None
    physical: np.ndarray
    index: np.ndarray
    defects: tuple
    optical_mesh: FunctionSpace | None = None


def solve_photothermal(
    *, mesh, wavelength, index, pml_depth, conductivity, irradiance, bath=293.15, thermo_optic=0, expansion=0, strain_optic=0, young=70e9, poisson=0.2, clamp="z_min", thermal_slope=0, tolerance=1e-7, relaxation=1.0, iterations=25, moving_mesh=False, progress=None, **options
) -> PhotothermalResult:
    """Solve optical heating with optional strain and optical mesh feedback.

    Parameters
    ----------
    moving_mesh : bool
        Recompute the field on elastically displaced nodes, fixing the
        absorber and its interface. Thermal and mechanical solves use the
        reference mesh, with absorbed watts conserved per material cell.
        Mesh updates are normalized by the vacuum wavelength.
    mesh : FunctionSpace
        Tetrahedral box including conforming PML layers.
    wavelength, pml_depth : float or array_like
        Vacuum wavelength and PML thicknesses in metres.
    index : array_like
        Passive complex refractive index at the bath temperature.
    conductivity : array_like
        Thermal conductivity in W/(m K) at the bath temperature.
    irradiance, bath : float
        Incident W/m² and temperature in K imposed on all six physical faces.
    thermo_optic, expansion, thermal_slope : array_like
        dn/dT, linear expansion and fractional conductivity slope in 1/K.
    strain_optic : array_like
        Real index change per unit volumetric strain. No moving interfaces.
    young, poisson, clamp : array_like or str
        Elastic modulus in Pa, Poisson ratio and clamped plane. Mechanics
        covers the entire physical solid whenever expansion is nonzero.
    tolerance, relaxation, iterations : float or int
        Absolute index and relative conductivity defect target, damping and budget.
    progress : callable, optional
        Receives the one-based optical solve number.
    **options
        Remaining solve_scattering_3d options including background_index.
        Cellwise inputs must include the PML cells.

    Returns
    -------
    PhotothermalResult
        Cell mask maps physical cells to the full mesh. Defects are maximum
        absolute index and fractional conductivity updates per iteration.
    """
    wavelength = _magnitude(wavelength, "m")
    index = _magnitude(index, "dimensionless")
    pml_depth = _magnitude(pml_depth, "m")
    conductivity = _magnitude(conductivity, "W/(m*K)")
    irradiance = _magnitude(irradiance, "W/m**2")
    bath = _magnitude(bath, "K")
    thermo_optic = _magnitude(thermo_optic, "1/K")
    expansion = _magnitude(expansion, "1/K")
    strain_optic = _magnitude(strain_optic, "dimensionless")
    young = _magnitude(young, "Pa")
    poisson = _magnitude(poisson, "dimensionless")
    thermal_slope = _magnitude(thermal_slope, "1/K")
    if not (0 <= irradiance < np.inf and 0 < bath < np.inf and 0 < tolerance < 1):
        raise ValueError("Check irradiance, bath temperature and coupling tolerance")
    size = len(mesh.cells)
    points = mesh.points
    depth = np.broadcast_to(_real(values=pml_depth, name="pml_depth"), (3,))
    distance = np.minimum(points - points.min(axis=0), points.max(axis=0) - points)
    physical = np.all(distance[mesh.cells] >= depth * (1 - 1e-9), axis=(1, 2))
    if not physical.any() or np.any(depth <= 0):
        raise ValueError("Leave a physical domain inside the PML")
    nodes, cells = np.unique(mesh.cells[physical], return_inverse=True)
    space = FunctionSpace(points=points[nodes], cells=cells.reshape(-1, 4))
    if not np.allclose(np.ptp(space.points, axis=0), np.ptp(points, axis=0) - 2 * depth, rtol=1e-8, atol=0) or not np.isclose(space.measures.sum(), np.prod(np.ptp(space.points, axis=0)), rtol=1e-8, atol=0):
        raise ValueError("Fit the mesh to all six inner PML planes")

    def material(values):
        """Restrict one coefficient to the solid domain."""
        return np.broadcast_to(_real(values=values, name="material"), (size,))[physical]

    cold = np.broadcast_to(_numeric(values=index, name="index"), (size,)).astype(complex)
    slope = material(thermal_slope)
    base = material(conductivity)
    alpha = material(expansion)
    dn = material(thermo_optic)
    photoelastic = material(strain_optic)
    solid = None
    if np.any(alpha):
        solid = ElasticSolid(space=space, young=material(young), poisson=material(poisson), clamp=clamp, method="cg" if len(nodes) > 5000 else "direct")
        elements = AffineElements(space=space)
    heat = ThermalSolver(mesh=space, conductivity=base)
    for axis in "xyz":
        for side in ("min", "max"):
            heat.set_temperature(boundary=axis + "_" + side, temperature=bath)
    defects = []
    deformation = None
    optical = temperature = updated = None
    optical_mesh = mesh
    if moving_mesh:
        if solid is None:
            raise ValueError("Moving mesh requires nonzero thermal expansion")
        fixed = np.unique(space.boundary_facets)
        reference = np.linalg.det(points[mesh.cells[:, 1:]] - points[mesh.cells[:, :1]])

    def response(fields, previous, time, dt):
        """Close the loop in index shift and relative conductivity."""
        nonlocal optical, temperature, deformation, updated, optical_mesh
        if progress:
            progress(len(defects) + 1)
        state = fields["material"]
        shift, ratio = state[: 2 * len(base)].reshape(2, -1)
        if moving_mesh:
            moved = points.copy()
            moved[nodes] += state[2 * len(base) :].reshape(-1, 3) * wavelength
            volume_ratio = np.linalg.det(moved[mesh.cells[:, 1:]] - moved[mesh.cells[:, :1]]) / reference
            if not np.all(volume_ratio > 0.1):
                raise ValueError("Thermal deformation collapses a cell. Reduce the load or remesh.")
            optical_mesh = FunctionSpace(points=moved, cells=mesh.cells)
        updated = cold.copy()
        updated[physical] += shift
        if np.any(updated.real < 0) or np.any(ratio <= 0):
            raise ValueError("Material law outside the passive range")
        optical = solve_scattering_3d(mesh=optical_mesh, wavelength=wavelength, permittivity=updated**2, pml_depth=depth, **options)
        heat.coefficient = base * ratio
        heat.source = optical.cell_absorption[physical] * irradiance / space.measures
        temperature = heat.solve(backend="cpu", reuse=True)
        rise = temperature.cell_values - bath
        correction = dn * rise
        if solid is not None:
            deformation = solid.solve(temperature_change=rise, expansion=alpha)
            correction += photoelastic * elements.divergence(values=deformation.displacement)
        target = np.concatenate((correction, 1 + slope * rise))
        if moving_mesh:
            motion = deformation.displacement.copy()
            motion[fixed] = 0
            target = np.concatenate((target, motion.ravel() / wavelength))
        defects.append(float(np.max(abs(target - fields["material"]))))
        return target

    system = CoupledSystem(responses={"material": response})
    initial = np.concatenate((np.zeros_like(base), np.ones_like(base), np.zeros(3 * len(nodes) if moving_mesh else 0)))
    system.solve(initial={"material": initial}, atol=tolerance, rtol=1e-14, iterations=iterations, relaxation=relaxation)
    return PhotothermalResult(optical, temperature, deformation, physical, updated, tuple(defects), optical_mesh)
