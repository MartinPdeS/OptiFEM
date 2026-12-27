"""Adjoint responses to cellwise transport coefficients and elastic moduli."""

from dataclasses import dataclass
import numpy as np
from .core.arrays import _coefficient, _real
from .forms import AffineElements
from .mechanics import ElasticSolid
from .mixed import ConstrainedSystem


@dataclass(frozen=True)
class MaterialResponse:
    """Linear measurement, cell derivatives, nodal state and dual in mesh order."""

    value: float
    gradient: np.ndarray
    state: np.ndarray
    dual: np.ndarray


def material_response(*, space, coefficient, load, fixed="x_min", observation=None, poisson=None) -> MaterialResponse:
    """Differentiate a linear measurement on a fixed first-order mesh.

    Parameters
    ----------
    space : FunctionSpace
        Linear triangles or tetrahedra, in metres. Elasticity requires tetrahedra.
    coefficient : float or ndarray
        Positive transport coefficient or Young modulus in Pa, per cell.
    load : ndarray
        Assembled nodal heat flow (W), current (A), scalar load (N,) or
        nodal forces in N (N,3) for elasticity. In 2D use unit depth.
    fixed : str or sequence
        Bounding plane name or names with zero state. Elasticity takes one clamp.
    observation : ndarray, optional
        Fixed weights on the state, shaped like load. Defaults to the load
        for compliance. A different measurement reuses the same factorization.
    poisson : float, optional
        Select linear elasticity with this fixed Poisson ratio.

    Returns
    -------
    MaterialResponse
        Measurement and total derivatives with respect to individual cell
        coefficients. Both loads and measurement weights must be independent
        of the coefficient. Other exterior faces have natural conditions.
    """
    values = _coefficient(values=coefficient, count=len(space.cells), name="coefficient")
    force = _real(values=load, name="load")
    weights = force if observation is None else _real(values=observation, name="observation")
    shape = (len(space.points),) if poisson is None else (len(space.points), 3)
    if np.any(values <= 0) or force.shape != shape or weights.shape != shape:
        raise ValueError("Check positive coefficients, nodal load and measurement shapes.")
    elements = AffineElements(space=space)
    if poisson is None:
        faces = [fixed] if isinstance(fixed, str) else list(fixed)
        if not faces:
            raise ValueError("Specify a fixed boundary.")
        boundaries = [space.face_indices(name=face) for face in faces]
        if any(not len(indices) for indices in boundaries):
            raise ValueError("Missing fixed boundary.")
        nodes = np.unique(space.boundary_facets[np.concatenate(boundaries)])
        system = ConstrainedSystem(matrix=space.stiffness(coefficient=values), dofs=nodes)
        state = system.solve(rhs=force).values
        dual = state if observation is None else system.solve(rhs=weights).values
        contraction = np.sum(elements.gradient(values=state) * elements.gradient(values=dual), axis=1)
    else:
        if not isinstance(fixed, str):
            raise ValueError("Elasticity requires one clamp plane.")
        solid = ElasticSolid(space=space, young=values, poisson=poisson, clamp=fixed)
        rhs = np.empty(force.size)
        rhs[solid.indices] = force
        state = solid.system.solve(rhs=rhs).values[solid.indices]
        if observation is None:
            dual = state
        else:
            rhs[solid.indices] = weights
            dual = solid.system.solve(rhs=rhs).values[solid.indices]
        g = elements.gradient(values=state)
        strain = (g + g.swapaxes(1, 2)) / 2
        # The isotropic tensor is linear in E at fixed Poisson ratio.
        stress = solid._stress(strain=strain)
        contraction = np.einsum("tij,tij->t", stress, elements.gradient(values=dual)) / values
    return MaterialResponse(float(np.sum(weights * state)), -space.measures * contraction, state, dual)
