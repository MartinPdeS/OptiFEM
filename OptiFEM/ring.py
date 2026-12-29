"""Heated single-bus microrings with a fitted annular thermal mesh."""

from dataclasses import dataclass, asdict
import numpy as np
from .space import FunctionSpace
from .core.arrays import _magnitude, _real
from .multiphysics import ThermalSolver


@dataclass(frozen=True, kw_only=True)
class Microring:
    """Single-mode all-pass ring with a locally linear phase dispersion.

    Parameters
    ----------
    radius, width, height, gap, buried : float
        Centre-line radius, rectangular guide dimensions, edge separation
        and oxide thickness in metres.
    index, group : float
        Effective and group indices at reference wavelength.
    reference : float
        Reference vacuum wavelength in metres.
    loss : float
        Internal power attenuation in dB per metre.
    coupling, decay : float
        Extrapolated power coupling at zero gap and exponential decay
        length in metres. Calibrate these against the actual coupler.
    thermo_optic, expansion : float
        Effective index slope and free expansion coefficient in 1/K.
    """

    radius: float = 5e-6
    width: float = 450e-9
    height: float = 220e-9
    gap: float = 200e-9
    buried: float = 2e-6
    index: float = 2.45
    group: float = 4.2
    reference: float = 1550e-9
    loss: float = 3000
    coupling: float = 0.36
    decay: float = 80e-9
    thermo_optic: float = 1.86e-4
    expansion: float = 2.6e-6

    def __post_init__(self):
        for key in ("radius", "width", "height", "gap", "buried", "reference", "decay"):
            object.__setattr__(self, key, _magnitude(getattr(self, key), "m"))
        for key in ("thermo_optic", "expansion"):
            object.__setattr__(self, key, _magnitude(getattr(self, key), "1/K"))
        for key in ("index", "group", "coupling"):
            object.__setattr__(self, key, _magnitude(getattr(self, key), "dimensionless"))
        if (
            not all(np.isfinite(value) for value in asdict(self).values())
            or min(self.width, self.height, self.gap, self.buried, self.index, self.group, self.reference, self.loss, self.decay) <= 0
            or not 0 < self.coupling < 1
            or self.radius <= self.width / 2
            or self.index * 2 * np.pi * self.radius / self.reference < 1
        ):
            raise ValueError("Check ring dimensions, loss and coupler coefficients")

    def thermal_mesh(self, *, sectors=96, radial=3, vertical=6):
        """Return periodic P1 tetrahedra in the guide and oxide directly beneath it.

        Parameters
        ----------
        sectors, radial, vertical : int
            Circumferential, radial and oxide subdivisions. Two extra
            intervals resolve the core. The angular seam shares nodes.

        Returns
        -------
        FunctionSpace
            Annular column with z=0 at the oxide/core interface.
        """
        if any(type(n) is not int or n < 1 for n in (sectors, radial, vertical)) or sectors < 8 or sectors * radial * (vertical + 2) > 300000:
            raise ValueError("Use at least eight sectors and at most 300000 bricks")
        theta, r, z = np.meshgrid(np.arange(sectors) * 2 * np.pi / sectors, np.linspace(self.radius - self.width / 2, self.radius + self.width / 2, radial + 1), np.r_[np.linspace(-self.buried, 0, vertical + 1), self.height / 2, self.height], indexing="ij")
        points = np.column_stack(((r * np.cos(theta)).ravel(), (r * np.sin(theta)).ravel(), z.ravel()))
        grid = np.arange(len(points)).reshape(z.shape)
        grid = np.concatenate([grid, grid[:1]])
        corners = np.stack([grid[i : i + sectors, j : j + radial, k : k + vertical + 2].ravel() for i in range(2) for j in range(2) for k in range(2)], axis=1)
        cells = corners[:, [[0, 1, 3, 7], [0, 5, 1, 7], [0, 3, 2, 7], [0, 2, 6, 7], [0, 4, 5, 7], [0, 6, 4, 7]]].reshape(-1, 4)
        return FunctionSpace(points=points, cells=cells)

    def transfer(self, *, wavelengths, rise=0.0, gap=None):
        """Return complex through amplitudes for vacuum wavelengths (m) and rise (K).

        Array arguments broadcast. The bus and ring carry one mode each.
        Only the round-trip phase changes with uniform heating.
        """
        wavelengths = _magnitude(wavelengths, "m")
        gap = _magnitude(gap, "m")
        return self.add_drop(wavelengths=wavelengths, rise=rise, gap=gap, drop_coupling=0)[0]

    @property
    def free_spectral_range(self):
        """Return local wavelength spacing in metres at the reference wavelength."""
        return self.reference**2 / (2 * np.pi * self.radius * self.group)

    def add_drop(self, *, wavelengths, drop_coupling, rise=0.0, gap=None):
        """Evaluate complex through and drop amplitudes for opposite couplers.

        Parameters
        ----------
        wavelengths, gap : array_like
            Vacuum wavelength and input gap in metres.
        drop_coupling : array_like
            Fraction of power coupled into the second bus per pass, in [0,1].
        rise : array_like
            Uniform temperature increment in K.

        Returns
        -------
        tuple of ndarray
            Broadcast through and drop phasors for unit input. Each ideal
            coupler contributes a positive imaginary cross amplitude.
        """
        wavelengths = _magnitude(wavelengths, "m")
        gap = _magnitude(gap, "m")
        drop_coupling = _magnitude(drop_coupling, "dimensionless")
        power = _real(values=drop_coupling, name="drop_coupling")
        if np.any((power < 0) | (power > 1)):
            raise ValueError("Drop coupling must be a power fraction.")
        wavelength = _real(values=wavelengths, name="wavelengths")
        delta = _real(values=_magnitude(rise, "K", difference=True), name="rise")
        spacing = _real(values=self.gap if gap is None else gap, name="gap")
        if np.any(wavelength <= 0) or np.any(spacing <= 0):
            raise ValueError("Use positive wavelengths and gaps")
        length = 2 * np.pi * self.radius
        through = np.sqrt(1 - self.coupling * np.exp(-spacing / self.decay))
        phase = length * ((self.index - self.group) / self.reference + self.group / wavelength + (self.thermo_optic + self.index * self.expansion) * delta / self.reference)
        half = 10 ** (-self.loss * length / 40) * np.exp(1j * np.pi * phase)
        loop = half * half
        second = np.sqrt(1 - power)
        denominator = 1 - through * second * loop
        return (through - second * loop) / denominator, -np.sqrt(self.coupling * np.exp(-spacing / self.decay) * power) * half / denominator

    def study(self, *, power=1e-3, oxide=1.4, core=130.0, tolerance=10e-9, gap_bounds=(50e-9, 600e-9), sectors=96, refine=False):
        """Predict thermal tuning and minimize worst resonant leakage over gap errors.

        Parameters
        ----------
        power : float
            Total externally deposited heat in the core in watts.
        oxide, core : float
            Positive thermal conductivities in W/(m K).
        tolerance : float
            Symmetric fabrication error in metres. Only gap varies.
        gap_bounds : pair
            Search interval in metres. Must exceed tolerance.
        sectors : int
            Angular intervals of the thermal model.
        refine : bool
            Double radial and vertical subdivisions.

        Returns
        -------
        dict
            JSON-compatible SI report. Intrinsic loss is held fixed.
            The bottom is isothermal and sidewalls are insulated.
            The linewidth is the half-depth width relative to unity.
        """
        power = _magnitude(power, "W")
        oxide = _magnitude(oxide, "W/(m*K)")
        core = _magnitude(core, "W/(m*K)")
        tolerance = _magnitude(tolerance, "m")
        gap_bounds = _magnitude(gap_bounds, "m")
        low, high = gap_bounds
        if not (0 <= power < np.inf and 0 < oxide < np.inf and 0 < core < np.inf and 0 <= tolerance < low < high < np.inf and type(refine) is bool):
            raise ValueError("Check power, conductivities and fabrication limits")
        mesh = self.thermal_mesh(sectors=sectors, radial=6 if refine else 3, vertical=12 if refine else 6)
        silicon = mesh.points[mesh.cells, 2].mean(1) > 0
        volume = mesh.measures[silicon]
        heat = ThermalSolver(mesh=mesh, conductivity=np.where(silicon, core, oxide))
        heat.set_temperature(boundary="z_min", temperature=0)
        heat.add_heat_source(power_density=silicon * (power / volume.sum()))
        temperature = heat.solve()
        rise = float(np.average(temperature.cell_values[silicon], weights=volume))
        length = 2 * np.pi * self.radius
        order = round(length * self.index / self.reference)
        inverse = ((order / length) - (self.index - self.group) / self.reference) / self.group
        shift = (self.thermo_optic + self.index * self.expansion) * rise / (self.reference * self.group)
        if min(inverse, inverse - shift) <= 0 or abs(shift) > 0.05 / self.reference:
            raise ValueError("Heating exceeds the local dispersion range")
        cold = 1 / inverse
        hot = 1 / (inverse - shift)
        attenuation = 10 ** (-self.loss * length / 20)
        product = attenuation * np.sqrt(1 - self.coupling * np.exp(-self.gap / self.decay))
        if not 0 < product < 1 or (1 - product) > 2 * np.sqrt(product):
            raise ValueError("No resolved half-depth linewidth for these losses")
        half = np.arcsin((1 - product) / (2 * np.sqrt(product))) / (np.pi * length * self.group)
        linewidth = 1 / (inverse - shift - half) - 1 / (inverse - shift + half)
        # Through power increases away from critical coupling on either side.
        # The worst fabrication error is always one of the endpoints.
        for _ in range(48):
            middle = (low + high) / 2
            left, right = abs(self.transfer(wavelengths=hot, rise=rise, gap=np.array([middle - tolerance, middle + tolerance]))) ** 2
            if left > right or (tolerance == 0 and self.coupling * np.exp(-middle / self.decay) > 1 - attenuation**2):
                low = middle
            else:
                high = middle
        gap = (low + high) / 2
        span = max(6 * linewidth, abs(hot - cold) * 0.25)
        wavelengths = np.unique(np.r_[np.linspace(min(cold, hot) - span, max(cold, hot) + span, 401), cold, hot, hot + linewidth * np.linspace(-2, 2, 81)])
        transmission = abs(self.transfer(wavelengths=wavelengths, rise=rise)) ** 2
        # At theta=0 the first and third tetrahedra of each brick share
        # triangular faces with the last angular sector.
        count = len(mesh.points) // sectors
        faces = mesh.cells[: len(mesh.cells) // sectors].reshape(-1, 6, 4)[:, [0, 2], :3]
        report = dict(
            section=dict(r=mesh.points[:count, 0].tolist(), z=mesh.points[:count, 2].tolist(), rise=temperature.values[:count].tolist(), triangles=faces.reshape(-1, 3).tolist()),
            parameters=asdict(self),
            power=power,
            oxide=oxide,
            core=core,
            gap_bounds=list(gap_bounds),
            tolerance=tolerance,
            sectors=sectors,
            refine=refine,
            model="P1 annular heat conduction and single-mode all-pass transfer with linear dispersion",
            tetrahedra=len(mesh.cells),
            thermal_balance=float(abs(temperature.reactions.sum() + power)),
            rise=rise,
            radial_expansion=float(self.radius * self.expansion * rise),
            cold=float(cold),
            hot=float(hot),
            linewidth=float(linewidth),
            quality=float(hot / linewidth),
            order=order,
            optimal_gap=gap,
            worst_power=float(max(abs(self.transfer(wavelengths=hot, rise=rise, gap=np.array([gap - tolerance, gap + tolerance]))) ** 2)),
            wavelength=wavelengths.tolist(),
            transmission=transmission.tolist(),
            baseline=(abs(self.transfer(wavelengths=wavelengths)) ** 2).tolist(),
        )
        return report
