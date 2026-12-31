"""Outgoing cylindrical TE0 modes for loss qualification of concentric hollow fibers."""

import numpy as np
from .core.arrays import _magnitude, _real


def hollow_core_reference(*, wavelength, radius, layers, exterior, target_index, digits=40) -> dict:
    """Find a leaky TE0 resonance of a vacuum bore surrounded by lossless rings.

    Lengths in metres. Layers are (thickness, real index) from inside out.
    Use decimal strings for layer indices to preserve decimal input precision.
    The external field is outgoing H1 for exp(-i omega t). This reference
    excludes surface scattering, gas absorption and noncircular capillaries.
    """
    from mpmath import mp

    if type(digits) != int or not 24 <= digits <= 200:
        raise ValueError("Choose 24 to 200 decimal digits")
    ctx = mp.clone()
    ctx.dps = digits
    wave = ctx.mpf(str(_magnitude(wavelength, "m")))
    bore = ctx.mpf(str(_magnitude(radius, "m")))
    rings = [(ctx.mpf(str(_magnitude(t, "m"))), ctx.mpf(str(n))) for t, n in layers]
    outer = ctx.mpf(str(exterior))
    if not rings or not all(ctx.isfinite(v) and v > 0 for v in [wave, bore, outer, *[x for pair in rings for x in pair]]):
        raise ValueError("Require positive lengths and real refractive indices")
    k = 2 * ctx.pi / wave
    guess = ctx.mpc(target_index)
    if not 0 < guess.real < min(1, outer) or guess.imag < 0:
        raise ValueError("Target a forward radiating bore mode")

    # E_phi and (1/r) d(r E_phi)/dr are continuous for common permeability.
    def mismatch(beta):
        r = bore
        q = k * ctx.sqrt(1 - beta**2)
        e, h = ctx.besselj(1, q * r), q * ctx.besselj(0, q * r)
        for width, index in rings:
            q = k * ctx.sqrt(index**2 - beta**2)
            z = q * r
            # Invert the J1,Y1 trace matrix using its exact Wronskian.
            a = (q * ctx.bessely(0, z) * e - ctx.bessely(1, z) * h) * ctx.pi * r / 2
            b = (ctx.besselj(1, z) * h - q * ctx.besselj(0, z) * e) * ctx.pi * r / 2
            r += width
            z = q * r
            e = a * ctx.besselj(1, z) + b * ctx.bessely(1, z)
            h = q * (a * ctx.besselj(0, z) + b * ctx.bessely(0, z))
        q = k * ctx.sqrt(outer**2 - beta**2)
        return (h * ctx.hankel1(1, q * r) - e * q * ctx.hankel1(0, q * r)) / k

    root = ctx.findroot(mismatch, (guess, guess + min((1 - guess.real) / 100, ctx.mpf("1e-6"))), tol=ctx.eps * 100, maxsteps=40, verify=False)
    residual = abs(mismatch(root))
    if not (0 < root.real < min(1, outer) and root.imag > 0 and residual < ctx.power(10, -digits // 2)):
        raise ArithmeticError("Unresolved outgoing root. Increase precision or adjust the target.")
    return dict(
        geometry=(str(wave), str(bore), tuple((str(t), str(n)) for t, n in rings), str(outer)),
        wavelength=float(wave),
        index=complex(root),
        real=ctx.nstr(root.real, digits),
        imaginary=ctx.nstr(root.imag, digits),
        loss_db_per_km=float(20000 * k * root.imag / ctx.log(10)),
        residual=float(residual),
        digits=digits,
    )


def qualify_hollow_core(*, reference, refined_reference, mesh_indices, pml_indices, wavelength, relative_tolerance=0.05, index_tolerance=1e-6) -> dict:
    """Compare one tracked TE0 branch with two precision levels of the same reference.

    Supply at least three mesh levels (coarse to fine) and two independent
    PML perturbations on the finest mesh. Compare signed loss in dB/km.
    A passing result applies only to this branch and this tested geometry.
    """
    wave = _real(values=_magnitude(wavelength, "m"), name="wavelength")
    mesh = np.asarray(mesh_indices, complex)
    pml = np.asarray(pml_indices, complex)
    if wave.ndim or wave <= 0 or not 0 < relative_tolerance < 1 or not 0 < index_tolerance < 1 or mesh.ndim != 1 or pml.ndim != 1 or len(mesh) < 3 or len(pml) < 2 or not np.isfinite(np.r_[mesh, pml]).all():
        raise ValueError("Supply finite mesh and PML sweeps and positive tolerances")
    from decimal import Decimal

    if reference["geometry"] != refined_reference["geometry"] or refined_reference["wavelength"] != float(wave):
        raise ValueError("Use the same geometry and wavelength at both precisions")
    if refined_reference["digits"] <= reference["digits"]:
        raise ValueError("Recompute the reference with higher precision")
    scale = 40000 * np.pi / (float(wave) * np.log(10))
    goal = refined_reference["loss_db_per_km"]
    if not np.isfinite(goal) or goal <= 0:
        raise ValueError("Require a resolved positive loss")
    loss = mesh.imag * scale
    perturbed = pml.imag * scale
    real = refined_reference["index"].real
    errors = dict(precision=float(abs(Decimal(reference["imaginary"]) - Decimal(refined_reference["imaginary"])) / Decimal(refined_reference["imaginary"])), mesh=abs(loss[-1] - loss[-2]) / goal, pml=max(abs(perturbed - loss[-1])) / goal, reference=abs(loss[-1] - goal) / goal)
    index_error = max(abs(np.r_[mesh[-2:], pml, reference["index"]].real - real))
    passed = bool(index_error <= index_tolerance and errors["precision"] <= relative_tolerance / 10 and max(errors.values()) <= relative_tolerance and min(*loss[-2:], *perturbed) > 0)
    return dict(passed=passed, expected_db_per_km=goal, mesh_db_per_km=loss.tolist(), pml_db_per_km=perturbed.tolist(), index_error=float(index_error), relative_errors={k: float(v) for k, v in errors.items()})


def hollow_core_mode(*, wavelength, radius, layers, exterior, target_index, resolution=8, pml_waves=3.0, strength=3.0) -> dict:
    """Radial quadratic FEM for TE0 in a lossless concentric hollow fiber.

    Resolution counts elements per ring. A complex coordinate stretch
    terminates the exterior after one unmodified exterior wavelength.
    Measure loss from outward flux at the final physical interface to
    avoid subtracting nearly real eigenvalues. Return the raw root too.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import LinearOperator, splu, eigs

    wave = float(_magnitude(wavelength, "m"))
    bore = float(_magnitude(radius, "m"))
    rings = [(float(_magnitude(t, "m")), float(n)) for t, n in layers]
    outer = float(exterior)
    if type(resolution) != int or resolution < 2 or not rings or not 0 < target_index < min(1, outer) or not all(np.isfinite(v) and v > 0 for v in [wave, bore, outer, pml_waves, strength, *[x for pair in rings for x in pair]]):
        raise ValueError("Check geometry, resolution, outward medium and target")
    # Use vacuum wavelengths as length units.
    radial = 1 / np.sqrt(outer**2 - target_index**2)
    start = (bore + sum(t for t, _ in rings)) / wave + radial
    width = pml_waves * radial
    steps = [(bore / wave, 1, 4 * resolution), *[(t / wave, n, resolution) for t, n in rings], (radial, outer, 4 * resolution), (width, outer, int(np.ceil(4 * pml_waves * resolution)))]
    length = np.concatenate([np.full(count, t / count) for t, _, count in steps])
    indices = np.concatenate([np.full(count, n) for _, n, count in steps])
    edge = np.r_[0, np.cumsum(length)]
    interface = sum(count for _, _, count in steps[:-2])
    ids = 2 * np.arange(len(length))[:, None] + np.arange(3)
    k = 2 * np.pi
    a = np.zeros((len(length), 3, 3), complex)
    b = np.zeros_like(a)
    for x, w in zip(*np.polynomial.legendre.leggauss(6), strict=True):
        shape = np.array([x * (x - 1) / 2, 1 - x * x, x * (x + 1) / 2])
        dshape = np.array([x - 0.5, -2 * x, x + 0.5])
        r = edge[:-1] + (x + 1) * length / 2
        u = np.maximum(0, (r - start) / width)
        z = r + 1j * strength * width * u**3 / 3
        jac = length / 2 * (1 + 1j * strength * u**2)
        mass = (w * z * jac)[:, None, None] * np.outer(shape, shape)
        a += mass * (indices**2 - 1 / (k * z) ** 2)[:, None, None] - (w * z / (jac * k * k))[:, None, None] * np.outer(dshape, dshape)
        b += mass
    matrices = []
    for local in (a, b):
        rows, cols = np.broadcast_arrays(ids[:, :, None], ids[:, None, :])
        matrices.append(coo_matrix((local.ravel(), (rows.ravel(), cols.ravel()))).tocsc()[1:-1, 1:-1])
    stiffness, mass = matrices
    shift = target_index**2
    lu = splu(stiffness - shift * mass)
    inverse = LinearOperator(mass.shape, matvec=lambda v: lu.solve(mass @ v), dtype=complex)
    val, v = eigs(inverse, k=1, which="LM", v0=np.ones(mass.shape[0]), tol=1e-13)
    root = np.sqrt(shift + 1 / val[0])
    field = np.r_[0, v[:, 0], 0][ids[:interface]]
    energy = np.einsum("ei,eij,ej->", field.conj(), b[:interface], field).real
    # The outer nodal reaction equals -r E'/k² in these units.
    reaction = (a[interface - 1, -1] - root**2 * b[interface - 1, -1]) @ field[-1]
    leakage = -(field[-1, -1].conj() * reaction).imag / (2 * root.real * energy)
    index = complex(root.real, leakage)
    return dict(index=index, raw_index=complex(root), loss_db_per_km=float(40000 * np.pi * leakage / (wave * np.log(10))), elements=len(length))
