"""Launch with mpiexec -n 4 python validation/distributed.py."""

from tempfile import TemporaryDirectory
from time import perf_counter
from mpi4py import MPI
import numpy as np
import OptiFEM as fem

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()
# Slabs of the unit cube. Physical and artificial faces have no Robin terms.
if 24 % size:
    raise ValueError("Choose a rank count dividing 24.")
mesh = fem.box_mesh(size=(1 / size, 1, 1), shape=(24 // size + 1, 13, 13))
x, y, z = mesh.points.T
ids = (np.rint(x * 24).astype(int) + (24 // size) * rank) * 169 + np.rint(y * 12).astype(int) * 13 + np.rint(z * 12).astype(int)
operator = mesh.matrix_free(diffusion=1, reaction=2)
# Manufacture the load from an independent assembled matrix. The solution
# has a nonzero normal derivative across each artificial partition.
exact = 1 + x + rank / size + 0.25 * y * z
load = mesh.assembly_plan().assemble(reaction=2) @ exact
durations = []
for repeat in range(6):
    comm.Barrier()
    start = perf_counter()
    solution = fem.distributed_cg(comm=comm, operator=operator, global_nodes=ids, rhs=load, rtol=1e-10)
    durations.append(comm.allreduce(perf_counter() - start, op=MPI.MAX))
    error = comm.allreduce(float(np.max(abs(solution - exact))), op=MPI.MAX)
    assert error < 1e-7
if rank == 0:
    print(f"{size} ranks, {size * len(mesh.cells)} tetrahedra, warm quartiles (s) {np.percentile(durations[1:], [25, 50, 75])}, max error {error:.3g}", flush=True)
with TemporaryDirectory() as folder:
    options = dict(comm=comm, operator=operator, global_nodes=ids, rhs=load, rtol=1e-10, checkpoint=folder)
    try:
        fem.distributed_cg(**options, max_iterations=3)
    except RuntimeError as exc:
        assert "global residual" in str(exc)
    else:
        raise AssertionError("Expected incomplete solve")
    resumed = fem.distributed_cg(**options, initial=folder)
    np.testing.assert_allclose(resumed, exact, atol=1e-7, rtol=0)
    history = []
    fem.distributed_cg(**options, initial=folder, monitor=lambda **record: history.append(record))
    assert len(history) == 1 and history[0]["iteration"] == 0
# An invalid ID on a single rank must fail collectively.
if rank == 0:
    ids[0] = -1
try:
    fem.distributed_cg(comm=comm, operator=operator, global_nodes=ids, rhs=load)
except ValueError:
    pass
else:
    raise AssertionError("Invalid partition accepted")
