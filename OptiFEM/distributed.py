"""Distributed scalar finite elements and restartable case datasets."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import json
import os
from uuid import uuid4
import numpy as np
from .core.arrays import _workers, _real


class SweepDataset:
    """Keep independent numeric fields in a directory of memory-mapped arrays.

    Parameters
    ----------
    directory : path-like
        Existing dataset on a filesystem shared by all ranks. Use create
        once before starting workers. Open completed cases by integer index.
    """

    def __init__(self, *, directory):
        self.directory = Path(directory)
        self.cases = json.loads((self.directory / "cases.json").read_text())
        if not isinstance(self.cases, list) or not self.cases or not all(isinstance(case, dict) for case in self.cases):
            raise ValueError("Expected a nonempty case table.")

    @classmethod
    def create(cls, *, directory, cases):
        """Create a new dataset with a finite JSON list of keyword argument dictionaries."""
        records = list(cases)
        if not records or not all(isinstance(case, dict) and all(isinstance(k, str) for k in case) for case in records):
            raise ValueError("Supply nonempty keyword cases.")
        encoded = json.dumps(records, allow_nan=False)
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=False)
        (path / "cases.json").write_text(encoded)
        return cls(directory=path)

    def _path(self, index):
        """Resolve the stable global case number independent of worker count."""
        if type(index) is not int or not 0 <= index < len(self.cases):
            raise IndexError(index)
        return self.directory / f"case-{index:09d}.npy"

    def __getitem__(self, index):
        """Map one completed case read-only without retaining other fields."""
        return np.load(self._path(index), mmap_mode="r", allow_pickle=False)

    def run(self, *, solve, jobs=1, rank=0, ranks=1, memory_bytes=None, case_bytes=None, monitor=None):
        """Compute only missing cases of one partition.

        Parameters
        ----------
        solve : callable
            Thread-safe callback returning one finite numeric array per case.
            Always resume with the same model, units and solver settings.
        jobs : int
            Maximum concurrent cases on this rank.
        rank, ranks : int
            Zero-based rank and world size. Launch each rank once.
        memory_bytes, case_bytes : int, optional
            Available worker memory per rank and conservative peak per case.
            Bounds concurrency using caller estimates, without enforcing OS quotas.
        monitor : callable, optional
            Thread-safe callback receiving index, seconds and output_bytes
            for each newly completed case.

        Returns
        -------
        int
            Number of newly published cases on this rank.
        """
        jobs = _workers(workers=jobs)
        if memory_bytes is not None or case_bytes is not None:
            if any(type(v) is not int or v <= 0 for v in (case_bytes, memory_bytes)):
                raise ValueError("Provide positive memory and per-case byte estimates.")
            jobs = min(jobs, memory_bytes // case_bytes)
            if jobs < 1:
                raise MemoryError("A single case exceeds the rank memory budget.")
        if type(rank) is not int or type(ranks) is not int or not 0 <= rank < ranks:
            raise ValueError("Invalid rank or world size.")

        def compute(worker):
            """Bound in-flight futures and publish only complete files."""
            written = 0
            for index in range(rank + worker * ranks, len(self.cases), jobs * ranks):
                path = self._path(index)
                if path.exists():
                    self[index]
                    continue
                start = perf_counter()
                field = np.asarray(solve(**self.cases[index]))
                if field.dtype.kind not in "iufc" or not field.size:
                    raise ValueError("Provide nonempty numeric fields.")
                for chunk in np.nditer(field, flags=["external_loop", "buffered"], buffersize=65536):
                    if not np.isfinite(chunk).all():
                        raise ValueError("Nonfinite case output.")
                temporary = path.with_suffix("." + uuid4().hex + ".tmp")
                try:
                    with temporary.open("xb") as stream:
                        np.save(stream, field, allow_pickle=False)
                    os.link(temporary, path)
                finally:
                    temporary.unlink(missing_ok=True)
                if monitor is not None:
                    monitor(index=index, seconds=perf_counter() - start, output_bytes=field.nbytes)
                del field
                written += 1
            return written

        if jobs == 1:
            return compute(0)
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            return sum(pool.map(compute, range(jobs)))


def distributed_cg(*, comm, operator, global_nodes, rhs, rtol=1e-9, max_iterations=500, initial=None, checkpoint=None, interval=50, monitor=None) -> np.ndarray:
    """Solve a partitioned real SPD scalar system using MPI Jacobi CG.

    Parameters
    ----------
    comm : mpi4py.MPI.Comm
        All ranks participate in the same order. No MPI import at package load.
    operator : ElementOperator
        Rank-local matrix-free form on disjoint cells. Set artificial
        interface boundary coefficients to zero. Use no local elimination.
    global_nodes : integer array, shape (N,)
        Unique global vertex IDs in local node order. Shared nodes must
        coincide physically and carry the same ID on each incident rank.
    rhs : array_like, shape (N,)
        Local integrated load contributions before interface summation.
    rtol, max_iterations : float, int
        Identical global relative residual tolerance and step budget.
    initial : array_like or path, optional
        Local initial values or checkpoint directory. Restart recomputes
        the true residual. Preserve rank layout and global node numbering.
    checkpoint : path, optional
        Directory for atomic rank snapshots. Use one directory per job.
    interval : int
        Iterations between snapshots, also written on convergence.
    monitor : callable, optional
        Receives iteration and relative_residual on every rank. Residuals
        are recursive estimates until checked at convergence.

    Returns
    -------
    ndarray, shape (N,)
        Local solution including shared nodes in the input order.
    """
    error = None
    try:
        ids = np.asarray(global_nodes)
        load = _real(values=rhs, name="rhs")
        if ids.ndim != 1 or ids.dtype.kind not in "iu" or not ids.size or ids.min() < 0 or int(ids.max()) > np.iinfo(np.int64).max or np.unique(ids).size != len(ids):
            raise ValueError("Provide distinct nonnegative 64-bit node IDs.")
        if load.shape != ids.shape or operator.shape != (len(ids), len(ids)) or operator._fixed is not None:
            raise ValueError("Check local operator and load.")
        if type(max_iterations) is not int or max_iterations < 1 or not 0 < rtol < 1:
            raise ValueError("Check iteration controls.")
        diagonal = operator.diagonal()
        if type(interval) is not int or interval < 1:
            raise ValueError("Check snapshot interval.")
        filename = f"rank-{comm.Get_rank()}.npz"
        if isinstance(initial, (str, os.PathLike)):
            with np.load(Path(initial) / filename, allow_pickle=False) as saved:
                if not np.array_equal(saved["ids"], ids) or int(saved["size"]) != comm.Get_size():
                    raise ValueError("Checkpoint partition mismatch.")
                initial = saved["solution"]
        guess = np.zeros_like(load) if initial is None else _real(values=initial, name="initial").copy()
        if guess.shape != load.shape:
            raise ValueError("Check initial vector.")
        if checkpoint is not None:
            Path(checkpoint).mkdir(parents=True, exist_ok=True)
    except Exception as exc:
        error = str(exc)
    controls = (max_iterations, interval, initial is None, checkpoint is None, monitor is None)
    checks = comm.allgather((error, rtol, controls))
    for message, tolerance, limit in checks:
        if message is not None:
            raise ValueError(message)
        if tolerance != rtol or limit != controls:
            raise ValueError("All ranks must use identical tolerances and limits.")
    # Hash ownership for discovery only. No rank needs a global node vector.
    size = comm.Get_size()
    rank = comm.Get_rank()
    buckets = [[] for _ in range(size)]
    for node in ids.tolist():
        buckets[node % size].append(node)
    owners = {}
    for sender, nodes in enumerate(comm.alltoall(buckets)):
        for node in nodes:
            owners.setdefault(node, []).append(sender)
    replies = [[] for _ in range(size)]
    for node, participants in owners.items():
        if len(participants) > 1:
            for peer in participants:
                replies[peer].append((node, participants))
    lookup = {int(node): i for i, node in enumerate(ids)}
    shared = {}
    owned = np.ones(len(ids), bool)
    for records in comm.alltoall(replies):
        for node, participants in records:
            owned[lookup[node]] = rank == participants[0]
            for peer in participants:
                if peer != rank:
                    shared.setdefault(peer, []).append(node)
    neighbors = {peer: np.array([lookup[node] for node in sorted(nodes)]) for peer, nodes in shared.items()}
    interface = np.unique(np.concatenate(list(neighbors.values()))) if neighbors else np.empty(0, dtype=int)
    del buckets, owners, replies, shared, lookup
    incoming = {peer: np.empty(len(nodes)) for peer, nodes in neighbors.items()}

    def dot(left, right):
        """Count each interface vertex once in the global inner product."""
        return comm.allreduce(float(left[owned] @ right[owned]))

    channel = comm.Dup()
    try:

        def accumulate(local):
            """Exchange only halo entries and sum in the same order on every rank."""
            result = local.copy()
            outgoing = {peer: np.ascontiguousarray(local[nodes]) for peer, nodes in neighbors.items()}
            requests = [channel.Irecv(buffer, source=peer) for peer, buffer in incoming.items()]
            requests.extend(channel.Isend(buffer, dest=peer) for peer, buffer in outgoing.items())
            for request in requests:
                request.Wait()
            for nodes in neighbors.values():
                result[nodes] = 0.0
            for peer in sorted([*neighbors, rank]):
                if peer == rank:
                    result[interface] += local[interface]
                else:
                    result[neighbors[peer]] += incoming[peer]
            return result

        diagonal = accumulate(diagonal)
        if comm.allreduce(int(np.any(diagonal <= 0) or not np.isfinite(diagonal).all())):
            raise ValueError("CG requires a positive finite diagonal.")
        load = accumulate(load)
        solution = guess
        if initial is not None:
            # Resolve stale duplicate interface entries using the owning rank.
            solution = accumulate(np.where(owned, guess, 0.0))

        def publish(iteration, relative, done):
            """Propagate output failures collectively before the next exchange."""
            write = checkpoint is not None and (done or iteration % interval == 0)
            if monitor is None and not write:
                return
            failure = None
            try:
                if write:
                    target = Path(checkpoint) / filename
                    temporary = target.with_suffix("." + uuid4().hex + ".tmp")
                    try:
                        with temporary.open("xb") as stream:
                            np.savez(stream, ids=ids, solution=solution, size=size, iteration=iteration)
                        os.replace(temporary, target)
                    finally:
                        temporary.unlink(missing_ok=True)
                if monitor is not None:
                    monitor(iteration=iteration, relative_residual=relative)
            except Exception as exc:
                failure = str(exc)
            for problem in comm.allgather(failure):
                if problem is not None:
                    raise RuntimeError(problem)

        residual = load.copy() if initial is None else load - accumulate(operator @ solution)
        norm = dot(load, load)
        if not np.isfinite(norm):
            raise ValueError("Nonfinite global load norm.")
        if norm == 0:
            solution.fill(0)
            publish(0, 0.0, True)
            return solution
        if initial is not None:
            relative = np.sqrt(dot(residual, residual) / norm)
            if relative <= rtol:
                publish(0, relative, True)
                return solution
        direction = None
        previous = 0.0
        for iteration in range(1, max_iterations + 1):
            correction = residual / diagonal
            energy = dot(correction, residual)
            direction = correction if direction is None else correction + (energy / previous) * direction
            product = accumulate(operator @ direction)
            curvature = dot(direction, product)
            if curvature <= 0 or not np.isfinite(curvature) or not np.isfinite(energy):
                raise RuntimeError("CG requires a positive definite operator.")
            solution += (energy / curvature) * direction
            residual -= (energy / curvature) * product
            previous = energy
            relative = np.sqrt(dot(residual, residual) / norm)
            if relative <= rtol:
                residual = load - accumulate(operator @ solution)
                relative = np.sqrt(dot(residual, residual) / norm)
                direction = None
            publish(iteration, relative, relative <= rtol or iteration == max_iterations)
            if relative <= rtol:
                return solution
        raise RuntimeError("Distributed CG failed the global residual check.")
    finally:
        channel.Free()
