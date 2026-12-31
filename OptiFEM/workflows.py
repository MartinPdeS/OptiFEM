"""Named physics plugins, repeated CAD builds and observable verification."""

from dataclasses import dataclass, field
from types import MappingProxyType
from collections.abc import Callable, Mapping
from copy import deepcopy
import numpy as np
from .cad import CAD
from .coupling import CoupledSystem
from .verification import refinement_estimate


@dataclass(frozen=True)
class PhysicsBlock:
    """A trusted Python response with typed local ports.

    The response receives (current, previous, time, dt). The block's own
    field is available as "state". Other keys are local port names. Declare
    output and input units with identical strings for compatible fields.
    Conservative ports transfer volumetric densities between distinct meshes.
    """

    response: Callable
    unit: str
    inputs: Mapping[str, str] = field(default_factory=dict)
    conservative: tuple[str, ...] = ()

    def __post_init__(self):
        if not callable(self.response) or not isinstance(self.unit, str) or not self.unit.strip():
            raise ValueError("Provide a response callback and a unit.")
        ports = dict(self.inputs)
        if "state" in ports or any(not isinstance(s, str) or not s.strip() for s in (*ports, *ports.values())) or set(self.conservative) - ports.keys():
            raise ValueError("Check input names, units and conservative ports.")
        object.__setattr__(self, "inputs", MappingProxyType(ports))
        object.__setattr__(self, "conservative", tuple(self.conservative))


@dataclass(frozen=True)
class _BoundBlock:
    block: PhysicsBlock
    bindings: dict

    def __call__(self, current, previous, time, dt):
        states = [MappingProxyType({port: fields[name] for port, name in self.bindings.items()}) for fields in (current, previous)]
        return self.block.response(*states, time, dt)


def connect_physics(*, blocks, links, meshes=None, workers=1) -> CoupledSystem:
    """Wire reusable blocks by name and validate all connections before solving.

    Links maps each receiving field to a mapping of local port to producer.
    Unconnected blocks can omit the entry. Meshes use global field names.
    The returned system supports segregated, Anderson and Newton iteration
    plus adaptive implicit time stepping. Only application code supplies
    callbacks. Loaded project data only needs named connections.
    """
    if set(links) - blocks.keys() or not all(isinstance(k, str) and k.strip() and isinstance(v, PhysicsBlock) for k, v in blocks.items()):
        raise ValueError("Check field names and registered physics blocks.")
    responses = {}
    dependencies = {}
    units = {name: b.unit for name, b in blocks.items()}
    conservative = set()
    for name, b in blocks.items():
        inputs = dict(links.get(name, {}))
        if inputs.keys() != b.inputs.keys():
            raise ValueError(f"Connect exactly the declared ports for {name}.")
        dependencies[name] = {}
        policies = {}
        for port, source in inputs.items():
            if source not in units or units[source] != b.inputs[port]:
                raise ValueError(f"Missing field or incompatible unit on {name}.{port}.")
            transfer = port in b.conservative
            if source in policies and policies[source] != transfer:
                raise ValueError("One source cannot have two transfer rules on a single block.")
            policies[source] = transfer
            if transfer:
                conservative.add((source, name))
            dependencies[name][source] = units[source]
        responses[name] = _BoundBlock(b, dict(inputs, state=name))
    return CoupledSystem(responses=responses, units=units, dependencies=dependencies, meshes=meshes, workers=workers, conservative=conservative)


class AssemblyTemplate:
    """Replay named solids and preserve material and terminal identities.

    Each live feature must yield exactly one solid. Assign a scalar
    coefficient by feature name and a pair (feature, signed axis) per
    terminal. Coordinates, parameters and spacing use the specified model
    unit in metres. Call build once at the reference dimensions before edits.
    Uses Gmsh on the main thread.
    """

    def __init__(self, *, features, parameters, materials, terminals, unit):
        self.features = deepcopy(features)
        self.parameters = dict(parameters)
        self.materials = dict(materials)
        self.terminals = deepcopy(terminals)
        self.unit = unit
        self._supports = None
        if not np.isfinite(unit) or unit <= 0 or any(type(v) not in (int, float) or not np.isfinite(v) for v in self.materials.values()):
            raise ValueError("Provide finite coefficients and a positive model unit.")

    def build(self, *, spacing, changes=None):
        """Return SI mesh, cell coefficients and named terminal facet indices."""
        changes = dict(changes or {})
        if changes.keys() - self.parameters.keys() or (changes and self._supports is None):
            raise ValueError("Build the reference first and change only named dimensions.")
        with CAD(unit=self.unit) as cad:
            groups, faces = cad.replay(features=self.features, parameters=self.parameters | changes, faces=self.terminals)
            if groups.keys() != self.materials.keys() or any(len(solids) != 1 for solids in groups.values()):
                raise ValueError("Each final solid needs a unique name and one material.")
            parts = {name: solids[0] for name, solids in groups.items()}
            bindings = self._supports
            if bindings is None:
                bindings = {name: (part, axis, cad.face_signature(solid=parts[part], face=faces[name])) for name, (part, axis) in self.terminals.items()}
            mesh, boundaries = cad.assembly_mesh(parts=parts, boundaries=bindings, spacing=spacing)
        # Gmsh registers a background label even when every cell is assigned.
        ids, inverse = np.unique(mesh.cell_labels, return_inverse=True)
        names = [mesh.region_names[i] for i in ids]
        if set(names) != self.materials.keys() or np.any(ids < 0):
            raise ValueError("The mesh did not preserve the named regions.")
        values = np.array([self.materials[k] for k in names], dtype=float)[inverse]
        self._supports = bindings
        return mesh, values, boundaries


def verify_observables(*, levels, solve, targets, spacings=None) -> dict:
    """Check all named real observables on each refinement of a fixed problem.

    Each target is (absolute tolerance in quantity units, relative fraction).
    Pass a callback solve(level) returning a mapping of scalar results. All
    targets must pass twice in a row. Optional physical spacings must belong
    to a uniform geometric refinement family. When possible, report a
    Richardson correction separately from the acceptance decision.
    """
    levels = list(levels)
    if len(levels) < 3 or not targets:
        raise ValueError("Use at least three levels and a nonempty target mapping.")
    for name, (atol, rtol) in targets.items():
        if not isinstance(name, str) or not name or not np.isfinite([atol, rtol]).all() or min(atol, rtol) < 0 or max(atol, rtol) == 0:
            raise ValueError("Use nonnegative finite tolerances with at least one positive term.")
    if spacings is not None:
        if len(spacings) != len(levels):
            raise ValueError("Each grid needs a spacing.")
        refinement_estimate(spacings=spacings, values=np.ones(len(levels)))
    history = []
    for level in levels:
        values = solve(level)
        if not isinstance(values, Mapping) or targets.keys() - values.keys():
            raise ValueError("Missing monitored quantity.")
        row = {}
        for name, (atol, rtol) in targets.items():
            value = values[name]
            if np.ndim(value) != 0 or np.iscomplexobj(value) or not np.isfinite(value):
                raise ValueError(f"Expected a finite real observable for {name}.")
            value = float(value)
            change = abs(value - history[-1][name]["value"]) if history else None
            limit = float(atol + rtol * abs(value))
            row[name] = dict(value=value, change=change, limit=limit, passed=change is not None and change <= limit)
        history.append(row)
    missed = [name for name in targets if not all(row[name]["passed"] for row in history[-2:])]
    estimates = {}
    if spacings is not None:
        estimates = {name: refinement_estimate(spacings=spacings, values=[r[name]["value"] for r in history]) for name in targets}
    return dict(passed=not missed, unresolved=missed, levels=levels, history=history, estimates=estimates)


@dataclass(frozen=True)
class CoupledDerivative:
    """Total design gradient, steady dual fields and scaled dual defects."""

    gradient: np.ndarray
    dual: dict
    history: tuple


def coupled_adjoint(*, system, state, objectives, direct, pullbacks, method="anderson", rtol=1e-9, atol=1e-12, iterations=100, relaxation=1.0):
    """Differentiate the simultaneous real steady equations of connect_physics.

    Supply a converged steady state at the same parameters as the callbacks.
    Each pullback(local_fields, output_dual) returns a mapping of local port
    names (including optional "state") to cotangents, and a vector of explicit
    design derivatives of that response contracted with output_dual. Omitted
    ports have zero derivative. objectives maps global fields to dJ/du.
    The steady blocks must not depend on previous fields. Transient and
    complex adjoints are unsupported. No global Jacobian is formed.
    """
    from .core.arrays import _real

    names = system.responses.keys()
    if state.fields.keys() != names or pullbacks.keys() != names or objectives.keys() - names or not all(isinstance(b, _BoundBlock) for b in system.responses.values()):
        raise ValueError("Provide connected physics blocks, matching fields and one pullback per block")
    gradient = _real(values=direct, name="direct").copy()
    if gradient.ndim != 1 or not gradient.size:
        raise ValueError("Provide a nonempty direct derivative vector")
    fields = {k: _real(values=v, name=k).view() for k, v in state.fields.items()}
    for value in fields.values():
        value.flags.writeable = False
    sources = {}
    local = {}
    for key, block in system.responses.items():
        inputs = system._inputs(fields=fields, key=key)
        local[key] = MappingProxyType({port: inputs[source] for port, source in block.bindings.items()})
        sources[key] = _real(values=objectives.get(key, np.zeros_like(fields[key])), name=key)
        if sources[key].shape != fields[key].shape:
            raise ValueError("Objective derivative shape mismatch")

    # Evaluate all transposed blocks once per simultaneous iteration.
    # Cache only while all responses see the same dual array objects.
    cached = {}
    outputs = {}

    def reverse(duals, key):
        if not cached or any(cached[k] is not duals[k] for k in names):
            cached.update(duals)
            outputs.update({k: v.copy() for k, v in sources.items()})
            for receiver, block in system.responses.items():
                ports, _ = pullbacks[receiver](local[receiver], duals[receiver])
                for port, load in ports.items():
                    v = _real(values=load, name=port)
                    if port not in block.bindings or v.shape != local[receiver][port].shape:
                        raise ValueError(f"Invalid pullback for {receiver}.{port}")
                    producer = block.bindings[port]
                    transfer = system.transfers.get(receiver, {}).get(producer)
                    if transfer is not None:
                        if (producer, receiver) in system.conservative:
                            shape = (-1,) + (1,) * (v.ndim - 1)
                            v = transfer.apply(values=v / transfer._source_mass.reshape(shape)) * transfer._target_mass.reshape(shape)
                        else:
                            v = transfer.transpose(loads=v)
                    outputs[producer] += v
        return outputs[key]

    if method not in ("anderson", "segregated", "newton_krylov"):
        raise ValueError("Choose anderson, newton_krylov or segregated adjoint iteration")
    responses = {k: (lambda f, old, t, dt, key=k: reverse(f, key)) for k in names}
    dual = CoupledSystem(responses=responses).solve(initial={k: np.zeros_like(v) for k, v in fields.items()}, method=method, rtol=rtol, atol=atol, iterations=iterations, relaxation=relaxation)
    for k in names:
        _, contribution = pullbacks[k](local[k], dual.fields[k])
        derivative = _real(values=contribution, name=k)
        if derivative.shape != gradient.shape:
            raise ValueError("Design derivative shape mismatch")
        gradient += derivative
    return CoupledDerivative(gradient, dual.fields, dual.history)
