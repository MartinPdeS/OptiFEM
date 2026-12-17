"""Per-job memory and runtime estimates for Studio scattering studies."""

from dataclasses import dataclass
from math import ceil
from pathlib import Path
import sys
from .builder import _number

_MIB = 1024**2


def available_memory():
    """Return available MiB and whether a conservative fallback was needed.

    Returns
    -------
    tuple[int, bool]
        The GUI extra provides psutil. Standalone builder users without
        psutil get a fixed 2 GiB planning allowance before applying limits.
    """
    try:
        import psutil

        available = psutil.virtual_memory().available
    except (ImportError, OSError, NotImplementedError):
        available = 2048 * _MIB
        fallback = True
    else:
        fallback = False
    if sys.platform.startswith("linux"):
        # Container limits may be smaller than the host's available pages.
        for folder, limit, usage in (("/sys/fs/cgroup", "memory.max", "memory.current"), ("/sys/fs/cgroup/memory", "memory.limit_in_bytes", "memory.usage_in_bytes")):
            try:
                remaining = int((Path(folder) / limit).read_text()) - int((Path(folder) / usage).read_text())
                available = min(available, max(0, remaining))
            except (OSError, ValueError):
                continue
    return int(available // _MIB), fallback


@dataclass(frozen=True, kw_only=True)
class ScatteringBudget:
    """Snapshot of the host resources for one mesh or solve request.

    Parameters
    ----------
    available, limit : int
        Available and allowed memory in MiB.
    fallback : bool
        True if the available memory could not be measured.
    minutes : float
        Maximum estimated solve duration, zero for no time filter.
    order : int
        Nédélec element order. Local enrichment still needs 20 by 20
        element matrices before restriction to the active unknowns.
    """

    available: int
    limit: int
    fallback: bool
    minutes: float
    order: int

    @classmethod
    def from_project(cls, *, project, order):
        """Apply project settings to a fresh memory measurement.

        Parameters
        ----------
        project : dict
            Studio inputs with optional RAM percentage and duration filter.
        order : int
            One or two.

        Returns
        -------
        ScatteringBudget
            Per-job planning limits, independent of the mesh definition.
        """
        percent = _number(value=project.get("ramPercent", 40), low=5, high=80)
        minutes = _number(value=project.get("maxMinutes", 0), low=0, high=1440)
        available, fallback = available_memory()
        return cls(available=available, limit=int(available * percent / 100), fallback=fallback, minutes=minutes, order=order)

    @property
    def mesh_capacity(self):
        """Maximum tetrahedra for meshing and topology inspection under the RAM budget."""
        # Reserve native mesh, NumPy topology and boundary arrays before
        # exact numbering. Never send zero (unlimited) to the native mesher.
        return max(0, min((self.limit - 96) * 1024 // (4 if self.order == 1 else 8), (2**31 - 1) // 16))

    def estimate(self, *, cells, unknowns, solver):
        """Estimate the peak working set and per-solve wall time.

        Parameters
        ----------
        cells, unknowns : int
            Fitted tetrahedra including the PML and unconstrained DOFs.
        solver : str
            Automatic, direct or iterative solver selection.

        Returns
        -------
        dict
            Memory in MiB, rough seconds and an actionable blocking reason.
            Estimates are planning heuristics, not allocator or runtime caps.
        """
        if solver not in ("auto", "direct", "iterative"):
            raise ValueError("Choose automatic, direct or iterative Maxwell solution.")
        iterative = solver == "iterative" or (solver == "auto" and unknowns >= 10000)
        # Native geometry, element matrices, COO conversion and result arrays.
        # GMRES stores a 140-vector complex basis and vertex patch inverses.
        # LU fill grows superlinearly on three-dimensional boxes.
        base = 128 + cells * (4 if self.order == 1 else 24) / 1024
        krylov = unknowns * (6 if self.order == 1 else 13) / 1024
        factor = 240 * (unknowns / 10000) ** 1.55
        work = krylov if iterative else factor
        if solver == "auto" and 10000 <= unknowns < 16000:
            work = max(work, factor)
        peak = ceil(base + work)
        # Local CPU observations for roughly cubic first-order sphere meshes.
        # Conditioning and fill can vary substantially even at fixed size.
        seconds = 0.4 + (5 * (unknowns / 25000) ** 1.65 if iterative else 4 * (unknowns / 10000) ** 2.1)
        if self.order == 2:
            seconds *= 1.8
        reason = None
        if peak > self.limit:
            advice = "Choose GMRES or coarsen the mesh." if not iterative and factor > krylov else "Coarsen the mesh or raise the RAM share."
            reason = f"RAM estimate {peak:,} MiB exceeds the {self.limit:,} MiB budget. {advice}"
        elif self.minutes and seconds > 60 * self.minutes:
            reason = f"Estimated solve {ceil(seconds):,} s exceeds the {self.minutes:g} min budget. Coarsen the mesh or increase the time budget."
        return dict(availableMiB=self.available, budgetMiB=self.limit, fallback=self.fallback, peakMiB=peak, seconds=seconds, unknowns=unknowns, method="GMRES" if iterative else "LU", warning=reason)
