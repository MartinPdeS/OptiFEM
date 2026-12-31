"""Measure numerical uncertainty for a nested hollow-core design with the cad extra."""

import OptiFEM as fem

# Six 44 µm tubes with 22 µm nested tubes surrounding a 55 µm air core.
study = fem.qualify_nested_fiber(wavelength=2e-6, glass_index=1.44, core_radius=27.5e-6, tube_radius=22e-6, nested_radius=11e-6, wall=0.6e-6, spacing=3e-6, pml_thickness=6e-6, relative_tolerance=0.1)
print("Case          Cells   Core (%)   Loss (dB/km)   Relative drift")
for row in study["runs"]:
    print(f"{row['case']:10} {row['cells']:8} {100 * row['core_fraction']:10.3f} {row['loss_db_per_km']:14.6g} {row['relative_change']:16.2%}")
print("Numerically stable" if study["passed"] else "Unqualified loss estimate", study["reasons"])
