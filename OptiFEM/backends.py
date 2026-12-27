"""Optional, lazily loaded array runtimes for sparse conjugate gradients."""

from importlib import import_module
from importlib.util import find_spec
import sys
import numpy as np
from ._native import ConvergenceError


def _runtime(*, backend):
    """Load a usable device runtime or raise an actionable exception."""
    if backend == "cpu":
        return np
    if backend == "metal" and sys.platform != "darwin":
        raise RuntimeError("Metal requires macOS and an Apple GPU.")
    package = "mlx" if backend == "metal" else "cupy"
    try:
        if find_spec(package) is not None:
            if backend == "metal":
                runtime = import_module("mlx.core")
                if runtime.metal.is_available() and runtime.default_device() == runtime.gpu:
                    return runtime
            else:
                runtime = import_module("cupy")
                if runtime.cuda.runtime.getDeviceCount() > 0:
                    return runtime
    except (ImportError, OSError, RuntimeError, AttributeError) as error:
        raise RuntimeError(f"Unable to initialize {backend}: {error}") from error
    raise RuntimeError(f"{backend} unavailable. Install {package} for a compatible GPU and enable its device.")


def available_backends() -> tuple[str, ...]:
    """Probe optional runtimes.

    Returns
    -------
    tuple of str
        Usable CG devices. Metal requires float32 or mixed precision.
    """
    devices = ["cpu"]
    for name in ("metal", "cuda"):
        try:
            _runtime(backend=name)
        except RuntimeError:
            continue
        devices.append(name)
    return tuple(devices)


def select_backend(*, backend, precision, size, compatible):
    """Resolve the requested device without reducing precision."""
    if backend not in ("cpu", "auto", "metal", "cuda") or precision not in ("float32", "float64", "mixed"):
        raise ValueError("Expected cpu, auto, metal or cuda and float32, float64 or mixed precision")
    if not compatible and (backend not in ("cpu", "auto") or precision != "float64"):
        raise ValueError("GPU and reduced precision require assembled CG with Jacobi or no preconditioner")
    if backend == "metal" and precision == "float64":
        raise ValueError("Metal requires mixed or float32 precision")
    if backend != "auto":
        return backend
    # Conservative initial threshold to amortize device setup and synchronization.
    if compatible and size >= 100_000:
        for device in ("cuda", "metal"):
            if device == "metal" and precision == "float64":
                continue
            try:
                _runtime(backend=device)
                return device
            except RuntimeError:
                continue
    return "cpu"


class BatchedCG:
    """Advance independent CG columns using one sparse product per iteration."""

    def __init__(self, *, matrix, backend, precision, preconditioner, matrix_free=False):
        self.matrix = matrix
        self.backend = backend
        self.precision = precision
        self.dtype = np.float64 if precision == "float64" else np.float32
        self.xp = xp = _runtime(backend=backend)
        self.absolute_csr = None
        if matrix_free:
            self.operator = matrix
            diagonal = matrix.diagonal() if preconditioner != "none" else np.ones(matrix.shape[0])
            if not np.all(np.isfinite(diagonal) & (diagonal > 0)):
                raise ValueError("CG requires a positive finite diagonal")
            self.scale = 1 / np.sqrt(diagonal)
            return
        values, columns, offsets = matrix._operator.csr()
        diagonal = matrix._operator.diagonal()
        if np.any(diagonal <= 0):
            raise ValueError("CG requires a positive diagonal")
        # Symmetric equilibration keeps very small SI coefficients in range.
        self.scale = 1 / np.sqrt(diagonal) if preconditioner != "none" else np.ones_like(diagonal)
        # A small global residual can hide large errors in weakly weighted rows.
        self.absolute_csr = np.abs(values), columns, offsets
        values *= np.repeat(self.scale, np.diff(offsets)) * self.scale[columns]
        values = values.astype(self.dtype)
        if not np.all(np.isfinite(values)):
            raise ValueError("Operator exceeds device precision")
        if backend == "cuda":
            sparse = import_module("cupyx.scipy.sparse")
            self.operator = sparse.csr_matrix(tuple(xp.asarray(a) for a in (values, columns, offsets)), shape=matrix.shape)
        elif backend == "metal":
            self.csr = [xp.array(a) for a in (values, columns, offsets)]
            self.kernel = xp.fast.metal_kernel(
                name="optifem_csr",
                input_names=["values", "columns", "offsets", "field"],
                output_names=["product"],
                source="""
                    uint index = thread_position_in_grid.x;
                    uint row = index / width;
                    uint source = index % width;
                    float total = 0;
                    for (int k = offsets[row]; k < offsets[row + 1]; ++k)
                        total += values[k] * field[columns[k] * width + source];
                    product[index] = total;
                """,
            )
        else:
            self.csr = values, columns, offsets

    def product(self, *, vector):
        """Apply the resident scaled matrix to one search direction."""
        if self.absolute_csr is None:
            scale = self.scale[:, None]
            return scale * (self.operator @ (scale * vector))
        if self.backend == "cuda":
            return self.operator @ vector
        if self.backend == "metal":
            return self.kernel(inputs=[*self.csr, vector], template=[("width", vector.shape[1])], grid=(vector.size, 1, 1), threadgroup=(min(256, vector.size), 1, 1), output_shapes=[vector.shape], output_dtypes=[vector.dtype])[0]
        values, columns, offsets = self.csr
        return np.add.reduceat(values[:, None] * vector[columns], offsets[:-1], axis=0)

    def solve(self, *, loads, guess, rtol, limit):
        """Refine using device CG corrections and verify each original FP64 residual."""
        xp = self.xp
        fields = np.zeros_like(loads) if guess is None else guess.copy()
        if self.precision == "float32" and guess is not None:
            fields[:] = guess.astype(np.float32)
        counts = np.zeros(loads.shape[1], dtype=int)
        errors = np.zeros(loads.shape[1])
        magnitude = np.max(np.abs(loads), axis=0)
        fields[:, magnitude == 0] = 0
        magnitude[magnitude == 0] = 1
        norms = np.linalg.norm(loads / magnitude, axis=0)
        norms[norms == 0] = 1
        # Keep host scratch bounded on large source sweeps.
        batch_size = max(1, min(32, 2_000_000 // len(loads)))
        for start in range(0, loads.shape[1], batch_size):
            columns = np.arange(start, min(start + batch_size, loads.shape[1]))
            while columns.size:
                rhs = loads[:, columns]
                field = fields[:, columns]
                residual = rhs - self.matrix @ field
                errors[columns] = np.linalg.norm(residual / magnitude[columns], axis=0) / norms[columns]
                done = errors[columns] <= rtol
                if self.absolute_csr is not None:
                    absolute, indices, offsets = self.absolute_csr
                    for index in np.flatnonzero(done):
                        row_scale = np.abs(rhs[:, index]) + np.add.reduceat(absolute * np.abs(field[indices, index]), offsets[:-1])
                        done[index] = np.all(np.abs(residual[:, index]) <= rtol * row_scale)
                columns = columns[~done]
                if not columns.size:
                    break
                if np.any(counts[columns] >= limit) or not np.all(np.isfinite(errors[columns])):
                    raise ConvergenceError(f"CG did not converge within {limit} iterations")
                scaled = self.scale[:, None] * residual[:, ~done]
                amplitude = np.max(np.abs(scaled), axis=0)
                if not np.all(np.isfinite(amplitude)) or np.any(amplitude == 0):
                    raise RuntimeError("Residual outside correction range")
                remainder = xp.array(np.ascontiguousarray(scaled / amplitude, dtype=self.dtype))
                direction = remainder
                correction = xp.zeros_like(direction)
                squared = xp.sum(remainder * remainder, axis=0)
                target = squared * (min(1e-3, rtol**0.25) if self.precision == "mixed" else rtol) ** 2
                steps = xp.zeros_like(squared, dtype=xp.int32)
                remaining = int(limit - counts[columns].max())
                for iteration in range(remaining):
                    active = squared > target
                    product = self.product(vector=direction)
                    curvature = xp.sum(direction * product, axis=0)
                    # Freeze finished columns between device synchronization points.
                    valid = active & (curvature > 0)
                    alpha = xp.where(valid, squared / xp.where(valid, curvature, 1), 0)
                    correction = correction + alpha * direction
                    remainder = remainder - alpha * product
                    updated = xp.sum(remainder * remainder, axis=0)
                    steps = steps + active.astype(xp.int32)
                    direction = remainder + (updated / xp.where(active, squared, 1)) * direction
                    squared = updated
                    if self.backend == "cpu" or (iteration + 1) % 8 == 0 or iteration + 1 == remaining:
                        if xp.any(active & ~valid).item():
                            raise RuntimeError("CG breakdown: check scaling and positive definiteness")
                        if not xp.any(squared > target).item():
                            break
                if self.backend == "cuda":
                    correction, steps = correction.get(), steps.get()
                counts[columns] += np.asarray(steps)
                candidate = fields[:, columns] + amplitude * self.scale[:, None] * np.asarray(correction)
                if self.precision == "float32":
                    candidate = candidate.astype(np.float32)
                if not np.all(np.isfinite(candidate)) or np.any(np.all(candidate == fields[:, columns], axis=0)):
                    raise RuntimeError("CG stagnated at the requested precision. Use mixed or float64.")
                fields[:, columns] = candidate
        return fields, counts, errors
