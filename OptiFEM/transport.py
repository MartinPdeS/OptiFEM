"""Reduced steady transport models in SI units."""

import numpy as np
from .forms import AffineElements
from .mixed import ConstrainedSystem
from .space import FunctionSpace
from .core.arrays import _magnitude, _coefficient, _real


def duct_flow(*, space: FunctionSpace, viscosity, pressure_drop_per_length: float) -> tuple[np.ndarray, float]:
    """Solve fully developed laminar flow in a straight no-slip duct.

    Parameters
    ----------
    space : FunctionSpace
        Linear triangular cross section in metres.
    viscosity : array_like
        Positive dynamic viscosity in Pa s, scalar or per triangle.
    pressure_drop_per_length : float
        Negative axial pressure derivative in Pa/m.

    Returns
    -------
    tuple
        Nodal axial velocity (m/s) and volume flow rate (m³/s).
        No entrance effects or transverse flow are represented.
    """
    viscosity = _magnitude(viscosity, "Pa*s")
    pressure_drop_per_length = _magnitude(pressure_drop_per_length, "Pa/m")
    if space.points.shape[1] != 2 or space.cells.shape[1] != 3:
        raise ValueError("Provide a linear triangular duct cross section")
    mu = _coefficient(values=viscosity, count=len(space.cells), name="viscosity")
    drop = _real(values=pressure_drop_per_length, name="pressure_drop_per_length")
    if np.any(mu <= 0) or drop.ndim:
        raise ValueError("Use positive viscosity and a scalar pressure gradient")
    weights = space.integral_weights()
    system = ConstrainedSystem(matrix=space.stiffness(coefficient=mu), dofs=np.unique(space.boundary_facets))
    velocity = system.solve(rhs=weights * drop).values
    return velocity, float(weights @ velocity)


def carrier_transport(*, space: FunctionSpace, potential, mobility, contacts: dict, thermal_voltage: float, species: str = "electron") -> tuple[np.ndarray, np.ndarray]:
    """Solve steady single-carrier drift diffusion at a prescribed bias.

    Parameters
    ----------
    space : FunctionSpace
        Linear triangles or tetrahedra in metres.
    potential : array_like
        Nodal electrostatic potential (V). Restricted to 30 thermal volts of variation.
    mobility : array_like
        Positive mobility (m²/V/s), scalar or per cell.
    contacts : dict
        Boundary plane names mapped to positive carrier densities (1/m³).
        Other faces are insulating.
    thermal_voltage : float
        Positive kT/q in V, uniform throughout the device.
    species : str
        Electron or hole, lowercase. No recombination or Poisson feedback.

    Returns
    -------
    tuple
        Nodal concentration (1/m³) and cell particle flux (1/m²/s).
        The Slotboom coefficient is sampled at cell centroids.
    """
    potential = _magnitude(potential, "V")
    mobility = _magnitude(mobility, "m**2/(V*s)")
    thermal_voltage = _magnitude(thermal_voltage, "V")
    voltage = _real(values=potential, name="potential")
    mu = _coefficient(values=mobility, count=len(space.cells), name="mobility")
    if voltage.shape != (len(space.points),) or np.any(mu <= 0) or not np.isfinite(thermal_voltage) or thermal_voltage <= 0:
        raise ValueError("Check voltage shape, mobility and thermal voltage")
    if species not in ("electron", "hole") or not contacts or np.ptp(voltage) > 30 * thermal_voltage:
        raise ValueError("Check carrier type, contacts and voltage span (maximum 30 thermal volts)")
    exponent = (voltage - voltage.min()) / thermal_voltage * (1 if species == "electron" else -1)
    factor = np.exp(exponent)
    diffusivity = thermal_voltage * mu * np.exp(exponent[space.cells].mean(axis=1))
    fixed = np.zeros(len(voltage))
    for face, density in contacts.items():
        density = _magnitude(density, "1/m**3")
        nodes = np.unique(space.boundary_facets[space.face_indices(name=face)])
        if not len(nodes) or not np.isfinite(density) or density <= 0 or np.any((fixed[nodes] != 0) & (fixed[nodes] != density)):
            raise ValueError("Check contact densities and shared nodes")
        fixed[nodes] = density
    nodes = np.flatnonzero(fixed)
    system = ConstrainedSystem(matrix=space.stiffness(coefficient=diffusivity), dofs=nodes, values=fixed[nodes] / factor[nodes])
    transformed = system.solve(rhs=np.zeros_like(voltage)).values
    flux = -diffusivity[:, None] * AffineElements(space=space).gradient(values=transformed)
    return factor * transformed, flux
