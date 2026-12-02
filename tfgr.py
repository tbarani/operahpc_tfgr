"""Estimate transient fission gas release for one MS-13 VVER rod."""

import argparse
import csv
from pathlib import Path
import pickle

import numpy as np
import torch
from torch.nn.functional import linear

from ms13 import (DEFAULT_HBS_TEMP_THRESHOLD_C, read_effective_burnup,
                  read_galilee, read_pore_radii, read_porosity_profile,
                  read_relap)


DEFAULT_WEIGHTS = (
    "ROM_base/Neural_Network/Script_Neural_Network/assessment/modele_entraine_full.pth"
)
DEFAULT_DELAUNAY = "ROM_base/Delauney/interp1.pkl"
POROSITY = 0.05
DEFAULT_RUPTURE_STRESS_MPA = 275.0  # NFIR-V calibration
JERNKVIST_HBS_STRENGTH_MPA = 21.0  # Jernkvist (2019), Table 4.
JERNKVIST_MATRIX_RETENTION_UMOL_MM3 = 0.15  # Jernkvist (2019) C_g^inf = 150 mol/m^3 (~0.18-0.19 wt%).
ROM_RADIUS_BOUNDS_UM = (0.60, 0.90)
ROM_POROSITY_BOUNDS = (0.05, 0.20)
FUEL_COLUMN_MM = 3680.0
_DELAUNAY_CACHE = {}


def annulus_volumes(diameters_mm, radial, *, hbs_burnup_mwd=None):
    """Midpoint-bounded annulus volumes (mm³) and HBS volume fraction per cell."""
    diameters_mm = np.asarray(diameters_mm, dtype=float)
    radial = np.asarray(radial, dtype=float)
    shape_ok = (
        diameters_mm.ndim == 1 and len(diameters_mm) >= 1
        and radial.ndim == 3 and radial.shape[0] == len(diameters_mm)
        and radial.shape[1] >= 2
    )
    if not shape_ok:
        raise ValueError("invalid pellet geometry")
    rel_radius, burnup = radial[..., 0], radial[..., 1]
    finite_ok = np.all(np.isfinite(radial)) and np.all(np.isfinite(diameters_mm))
    range_ok = (
        np.all(diameters_mm > 0) and np.all(burnup >= 0)
        and np.all(rel_radius[:, 0] == 0) and np.all(rel_radius[:, -1] == 1)
        and np.all(np.diff(rel_radius, axis=1) > 0)
    )
    if not (finite_ok and range_ok):
        raise ValueError("invalid pellet geometry")
    if hbs_burnup_mwd is None:
        hbs_bu = burnup
    else:
        hbs_bu = np.asarray(hbs_burnup_mwd, dtype=float)
        if hbs_bu.shape != burnup.shape or not np.all(np.isfinite(hbs_bu)) or np.any(hbs_bu < 0):
            raise ValueError("invalid effective burnup array")
    n_slices = len(diameters_mm)
    # Radial values are local points (§3.3.3); use midpoint-bounded annuli.
    edges = np.column_stack((
        np.zeros(n_slices),
        (rel_radius[:, :-1] + rel_radius[:, 1:]) / 2,
        np.ones(n_slices),
    ))
    slice_height_mm = FUEL_COLUMN_MM / n_slices  # Sum of the fuel zones
    slice_volume = np.pi * (diameters_mm / 2)**2 * slice_height_mm
    volume = slice_volume[:, None] * np.diff(edges**2, axis=1)
    hbs = np.interp(hbs_bu / 1000, [20, 40, 60, 80, 100, 120, 140],
                    [0, 0.08, 0.27, 0.58, 0.85, 0.98, 1])
    return volume, hbs


def gas_inventory(diameters_mm, radial, *, hbs_burnup_mwd=None,
                  hbs_matrix_retention_umol_mm3=0.0):
    _, _, produced, stored = np.moveaxis(radial, -1, 0)
    if not np.all(np.isfinite(radial)) or np.any(stored < 0) or np.any(produced < 0):
        raise ValueError("invalid gas inventory")
    retention = float(hbs_matrix_retention_umol_mm3)
    if not np.isfinite(retention) or retention < 0:
        raise ValueError("HBS matrix gas retention must be a finite nonnegative number")
    volume, hbs = annulus_volumes(diameters_mm, radial, hbs_burnup_mwd=hbs_burnup_mwd)
    # Stored gas available to HBS pores after subtracting asymptotic subgrain-matrix retention.
    pore_stored = np.maximum(stored - retention, 0.0)
    return volume * pore_stored * hbs, (volume * produced).sum()


def pore_count(diameters_mm, radial, pore_radius_um, porosity, *, hbs_burnup_mwd=None):
    """Spherical pore count per annulus: N = phi * V_HBS / ((4/3) pi r^3)."""
    volume, hbs = annulus_volumes(diameters_mm, radial, hbs_burnup_mwd=hbs_burnup_mwd)
    radius = np.broadcast_to(pore_radius_um, volume.shape)
    phi = np.broadcast_to(porosity, volume.shape)
    pore_volume_mm3 = volume * hbs * phi
    sphere_mm3 = 4 / 3 * np.pi * (radius * 1e-3) ** 3  # µm³ → mm³
    with np.errstate(divide="ignore", invalid="ignore"):
        count = np.where(pore_volume_mm3 > 0, pore_volume_mm3 / sphere_mm3, 0.0)
    return count, pore_volume_mm3


def pore_number_density_m3(pore_radius_um, porosity):
    """Volumetric spherical pore number density in HBS (pores/m³): phi / ((4/3) pi r^3)."""
    radius_m = np.asarray(pore_radius_um, dtype=float) * 1e-6
    phi = np.asarray(porosity, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((phi > 0) & (radius_m > 0), phi / (4 / 3 * np.pi * radius_m**3), 0.0)


def inventory_atomic_volume_a3(diameters_mm, radial, porosity, pore_radius_um=None, *,
                               hbs_burnup_mwd=None, hbs_matrix_retention_umol_mm3=0.0):
    """Per-annulus atomic volume (Å³/atom) if its HBS pore gas fills its own pores.

    Each annulus's assigned HBS pore gas G_ij = V_ij h_ij max(c^s_ij - c_mat, 0)
    is distributed into its pore volume V_ij h_ij phi_ij. Both V_ij h_ij and pore
    radius cancel, leaving V_at = phi_ij / (N_A * max(c^s_ij - c_mat, 0)).
    Inactive cells keep the 150 Å³/atom Noirot reference so the returned array stays finite.
    """
    del pore_radius_um  # Accepted for backward compatibility; cancels algebraically.
    gas_umol, _ = gas_inventory(
        diameters_mm, radial, hbs_burnup_mwd=hbs_burnup_mwd,
        hbs_matrix_retention_umol_mm3=hbs_matrix_retention_umol_mm3,
    )
    volume, hbs = annulus_volumes(diameters_mm, radial, hbs_burnup_mwd=hbs_burnup_mwd)
    active = gas_umol > 0
    phi = np.broadcast_to(porosity, gas_umol.shape)
    pore_volume_mm3 = volume * hbs * phi
    result = np.full(gas_umol.shape, 150.0)  # Noirot default in inactive cells
    atoms = gas_umol[active] * 6.02214076e17  # atoms per µmol
    if np.any(pore_volume_mm3[active] <= 0) or np.any(atoms <= 0):
        raise ValueError("active HBS cells need positive pore volume and gas inventory")
    result[active] = pore_volume_mm3[active] * 1e-9 / atoms * 1e30
    return result


def pore_pressure_mpa(temperature_k, atomic_volume_a3):
    #Van Brutzel–Castelier EOS, pure Xe limit
    volume = atomic_volume_a3 * 1e-30  # Å³/atom to m³/atom
    if np.any(temperature_k <= 0):
        raise ValueError("EOS temperature must be above absolute zero")
    diameter_m = 4.364e-10 * (0.880095 - 0.035915 * np.log(temperature_k / 282.934))
    packing = np.pi * diameter_m**3 / (6 * volume)
    if np.any(packing >= 1) or np.any(packing < 0):
        raise ValueError("invalid packing fraction for the selected atomic volume")
    hard_sphere = (1 + packing + packing**2 - packing**3) / (1 - packing)**3
    attraction = (-56.5169 + 110561.8 / temperature_k) * 1e-30
    pressure = 1.380649e-23 * temperature_k / volume * (hard_sphere - attraction / volume)
    if not np.all(np.isfinite(pressure)) or np.any(pressure <= 0):
        raise ValueError("EOS returned invalid pore pressure")
    return pressure / 1e6


def nn_release(weights_path, normalized_pressure, pore_radius_um, porosity=POROSITY):
    """Evaluate the continuous NN ROM, including its extrapolated tails."""
    weights = torch.load(weights_path, map_location="cpu", weights_only=True)
    features = np.column_stack((
        np.broadcast_to(pore_radius_um, normalized_pressure.shape).ravel(),
        np.broadcast_to(porosity, normalized_pressure.shape).ravel(),
        normalized_pressure.ravel(),
    ))
    inputs = torch.tensor(features, dtype=torch.float32)
    fractions = []
    with torch.inference_mode():
        for batch in inputs.split(32768):
            hidden = linear(batch, weights["fc1.weight"], weights["fc1.bias"]).relu_()
            fractions.append(linear(hidden, weights["fc2.weight"], weights["fc2.bias"]).sigmoid_())
    return torch.cat(fractions).numpy().reshape(normalized_pressure.shape)


def _load_delaunay(interpolator_path):
    """Load and cache a pickled 3D scipy LinearNDInterpolator and its hull metadata."""
    path = Path(interpolator_path)
    key = (path.resolve(), path.stat().st_mtime_ns)
    cached = _DELAUNAY_CACHE.get(key)
    if cached is not None:
        return cached
    from scipy.interpolate import LinearNDInterpolator
    from scipy.spatial import QhullError

    with path.open("rb") as file:
        interp = pickle.load(file)
    if not callable(interp) or not hasattr(interp, "points"):
        raise ValueError(f"{path}: expected a callable 3D LinearNDInterpolator with .points")
    points = np.asarray(interp.points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 4:
        raise ValueError(f"{path}: expected 3D triangulation points (R, alpha, p*)")
    r_bounds = (float(points[:, 0].min()), float(points[:, 0].max()))
    alpha_bounds = (float(points[:, 1].min()), float(points[:, 1].max()))
    pairs, inv = np.unique(points[:, :2], axis=0, return_inverse=True)
    p_mid = np.array([
        0.5 * (points[inv == k, 2].min() + points[inv == k, 2].max())
        for k in range(len(pairs))
    ])
    fallback_mid = float(0.5 * (points[:, 2].min() + points[:, 2].max()))
    mid_interp = None
    if len(pairs) >= 3:
        try:
            mid_interp = LinearNDInterpolator(pairs, p_mid)
        except QhullError:
            mid_interp = None
    cached = (interp, r_bounds, alpha_bounds, mid_interp, fallback_mid)
    _DELAUNAY_CACHE[key] = cached
    return cached


def delaunay_release(interpolator_path, normalized_pressure, pore_radius_um, porosity=POROSITY):
    """Evaluate FGR via 3D Delaunay linear interpolation over (R, alpha, p*).

    Geometry inputs (R, alpha) are clamped to the triangulation bounding box.
    Points outside the convex hull in p* are mapped continuously to physical
    asymptotes: 0.0 below the lower rupture surface and 1.0 above the upper
    full-rupture surface.
    """
    normalized_pressure = np.asarray(normalized_pressure, dtype=float)
    interp, r_bounds, alpha_bounds, mid_interp, fallback_mid = _load_delaunay(interpolator_path)
    radii = np.clip(np.broadcast_to(pore_radius_um, normalized_pressure.shape), *r_bounds)
    alpha = np.clip(np.broadcast_to(porosity, normalized_pressure.shape), *alpha_bounds)
    features = np.column_stack((radii.ravel(), alpha.ravel(), normalized_pressure.ravel()))
    values = np.asarray(interp(features), dtype=float).reshape(normalized_pressure.shape)
    nan_mask = np.isnan(values)
    if np.any(nan_mask):
        if mid_interp is not None:
            mid_p = np.asarray(
                mid_interp(np.column_stack((radii[nan_mask], alpha[nan_mask]))), dtype=float,
            )
            mid_p = np.where(np.isnan(mid_p), fallback_mid, mid_p)
        else:
            mid_p = fallback_mid
        values[nan_mask] = np.where(normalized_pressure[nan_mask] <= mid_p, 0.0, 1.0)
    return np.clip(values, 0.0, 1.0)


def jernkvist_critical_pressure_mpa(temperature_k, hydro_mpa, pore_radius_um, porosity):
    r"""Equation (22) \sigma_1 = -p_h; positive p_h --> compression."""
    surface_energy = 0.89 - 1.4e-4 * temperature_k  # Table 2, J/m².
    capillary_mpa = 2 * surface_energy / pore_radius_um  # N/m divided by µm gives MPa.
    return capillary_mpa + (JERNKVIST_HBS_STRENGTH_MPA * (1 - porosity) + hydro_mpa) / porosity


def release_history(fraction, gas_weights, hbs_to_produced):
    # The first row is the EOC preload, before any new LOCA release.
    peak_fraction = np.maximum.accumulate(fraction, axis=0)
    newly_released = peak_fraction[1:] - peak_fraction[0]
    cumulative = np.sum(newly_released * gas_weights, axis=1)
    return np.diff(cumulative, prepend=0), cumulative, cumulative * hbs_to_produced


def _validate_preload(pre_temp, pre_gap, gas_by_slice):
    """Validate per-slice preload temperature (K) and gap pressure (MPa)."""
    if pre_temp.shape != gas_by_slice.shape or not np.all(np.isfinite(pre_temp)) or np.any(pre_temp <= 0):
        raise ValueError("preload temperature must be finite and positive for each axial slice")
    if pre_gap.shape != gas_by_slice.shape or not np.all(np.isfinite(pre_gap)) or np.any(pre_gap < 0):
        raise ValueError("preload pressure must be finite and nonnegative for each axial slice")


def _active_cell_property(values, shape, active, name, *, allow_one=False):
    """Broadcast a per-cell property to the active cells and validate it."""
    cells = np.broadcast_to(values, shape)[active]
    valid = np.all(np.isfinite(cells)) and np.all(cells > 0)
    if allow_one:
        valid = valid and np.all(cells < 1)
    if not valid:
        bound = "(0, 1)" if allow_one else "positive"
        raise ValueError(f"active cells must have a finite {bound} {name}")
    return cells


def simulate(temperature_k, gap_mpa, gas_umol, produced_umol,
             weights_path, atomic_volume_a3, rupture_stress_mpa, *,
             pore_radius_um, porosity=POROSITY, preload_temperature_k=None,
             preload_gap_mpa=None, compare_jernkvist=False, clamp_rom_radius=True,
             rom="nn", delaunay_path=None):
    if rom not in ("nn", "delaunay"):
        raise ValueError(f"unsupported ROM backend {rom!r} (expected 'nn' or 'delaunay')")
    if rom == "delaunay" and not clamp_rom_radius:
        raise ValueError("unclamped ROM radius is not supported with Delaunay interpolation "
                         "(3D Delaunay cannot extrapolate outside its convex hull)")
    if np.any(gap_mpa < 0):
        raise ValueError("gap pressure cannot be negative")
    gas_umol = np.asarray(gas_umol)
    if gas_umol.ndim == 1:
        gas_umol = gas_umol[:, None]
    gas_by_slice = gas_umol.sum(axis=1)
    pre_temp = temperature_k[0] if preload_temperature_k is None else np.asarray(preload_temperature_k)
    pre_gap = gap_mpa[0] if preload_gap_mpa is None else np.asarray(preload_gap_mpa)
    _validate_preload(pre_temp, pre_gap, gas_by_slice)
    hbs_umol = gas_by_slice.sum()
    if hbs_umol <= 0 or produced_umol <= 0:
        raise ValueError("the selected rod has no modeled HBS gas or produced gas")

    # Pressure is uniform across a slice; pore geometry and inventory are local.
    active = gas_umol > 0
    cell_slices = np.nonzero(active)[0]
    cell_radii = _active_cell_property(pore_radius_um, gas_umol.shape, active, "pore radius")
    cell_porosity = _active_cell_property(porosity, gas_umol.shape, active, "porosity", allow_one=True)
    temperature_history = np.vstack((pre_temp, temperature_k))
    cell_volume_a3 = _active_cell_property(atomic_volume_a3, gas_umol.shape, active, "atomic volume")
    pore_mpa = pore_pressure_mpa(temperature_history[:, cell_slices], cell_volume_a3)
    # (1 - p_hydro / p_pore) / (1 + p_hydro / sigma_R). Use gas pressure
    # as p_hydro; the RELAP plot does not include pellet–clad contact stress.
    hydro_mpa = np.vstack((pre_gap, gap_mpa))[:, cell_slices]
    normalized_pressure = (pore_mpa - hydro_mpa) / (rupture_stress_mpa + hydro_mpa)
    rom_radii = np.clip(cell_radii, *ROM_RADIUS_BOUNDS_UM) if clamp_rom_radius else cell_radii
    if rom == "delaunay":
        interp_path = Path(DEFAULT_DELAUNAY) if delaunay_path is None else Path(delaunay_path)
        fraction = delaunay_release(interp_path, normalized_pressure, rom_radii, cell_porosity)
    else:
        fraction = nn_release(weights_path, normalized_pressure, rom_radii, cell_porosity)
    gas_weights = gas_umol[active] / hbs_umol
    hbs_to_produced = hbs_umol / produced_umol
    slice_weights = gas_by_slice / hbs_umol
    result = (temperature_k @ slice_weights, gap_mpa @ slice_weights,
              *release_history(fraction, gas_weights, hbs_to_produced))
    if compare_jernkvist:
        critical_mpa = jernkvist_critical_pressure_mpa(
            temperature_history[:, cell_slices], hydro_mpa, cell_radii, cell_porosity,
        )
        # a ruptured cell releases its assigned HBS gas inventory.
        ruptured = (pore_mpa >= critical_mpa).astype(float)
        result += release_history(ruptured, gas_weights, hbs_to_produced)
    return result


def reference_error(path, time, cumulative):
    reference = []
    with path.open(newline="") as file:
        for row in csv.reader(file):
            try:
                reference.append((float(row[0]), float(row[4])))
            except (IndexError, ValueError):
                continue
    ref = np.asarray(reference)
    if len(ref) < 2 or not np.all(np.isfinite(ref)) or np.any(np.diff(ref[:, 0]) <= 0):
        raise ValueError(f"{path}: expected at least two reference rows in increasing time order")
    return np.max(np.abs(cumulative - np.interp(time, ref[:, 0], ref[:, 1])))


def positive_number(value):
    number = float(value)
    if not np.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a finite positive number")
    return number


def nonnegative_number(value):
    number = float(value)
    if not np.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("must be a finite nonnegative number")
    return number


def _print_summary(args, assembly, plot, structure, radial, eff_burnup, active,
                   gas_umol, radii, porosity, atomic_volume_a3, clamp_rom_radius,
                   tba_k, pgas_mpa, temperature_k, gap_mpa, time,
                   cumulative, rod, jernkvist):
    """Print the human-readable run summary after the CSV has been written."""
    print(f"GALILEE EOC {assembly} + RELAP5 {structure[:-1]}.{structure[-1]} ({plot})")
    if args.rom == "delaunay":
        print(f"ROM backend: 3D Delaunay interpolation ({args.delaunay})")
    else:
        print(f"ROM backend: neural network ({args.weights})")
    if args.assembly is None:
        peak_burnup = radial[:, :, 1].max() / 1000
        print(f"GALILEE assembly chosen by highest local EOC burnup (Rad_burn: {peak_burnup:.3f} GWd/tHM); "
              "MS-13 gives no LOCA crosswalk.")
    if eff_burnup is not None:
        bu_eff_gwd = eff_burnup.effective_burnup_mwd / 1000
        bu_loc_gwd = eff_burnup.local_burnup_mwd / 1000
        max_drop = float((bu_loc_gwd - bu_eff_gwd).max())
        print(f"Effective burnup (T < {eff_burnup.temp_threshold_c:g} °C, {eff_burnup.lineage_mode}: "
              f"{' → '.join(eff_burnup.lineage)}): active {int(active.sum())}/{active.size} cells, "
              f"bu_eff {bu_eff_gwd[active].min():.2f}–{bu_eff_gwd[active].max():.2f} GWd/tHM "
              f"(max center reduction −{max_drop:.2f} GWd/tHM)")
    if args.hbs_matrix_retention > 0:
        print(f"HBS subgrain-matrix gas retention: {args.hbs_matrix_retention:g} µmol/mm³ "
              f"(pore-assigned HBS gas: {gas_umol.sum():,.1f} µmol)")
    if np.ndim(atomic_volume_a3) == 0:
        volume_msg = f"{atomic_volume_a3:.6g} Å³/atom"
    else:
        volume_msg = (f"{atomic_volume_a3[active].min():.6g}–"
                      f"{atomic_volume_a3[active].max():.6g} Å³/atom per annulus")
    print(f"Rupture stress: {args.rupture_stress_mpa:g} MPa; pore atomic volume: {volume_msg}"
          + (" (derived per annulus from HBS inventory / fitted pore volume)"
             if args.atomic_volume_from_inventory else ""))
    min_radius, max_radius = radii[active].min(), radii[active].max()
    print(f"Pore radii in HBS: {min_radius:.4g}–{max_radius:.4g} µm")
    lo_r, hi_r = ROM_RADIUS_BOUNDS_UM
    if min_radius < lo_r or max_radius > hi_r:
        if clamp_rom_radius:
            print(f"ROM radius input clamped to training range ({lo_r:.2f}–{hi_r:.2f} µm); "
                  "physical radii retained for Jernkvist.")
        else:
            print(f"Some pore radii are outside the ROM training range ({lo_r:.2f}–{hi_r:.2f} µm) "
                  "and evaluated via unvalidated NN extrapolation.")
    min_por, max_por = porosity[active].min(), porosity[active].max()
    print(f"HBS porosity in active cells: {min_por:.4g}–{max_por:.4g}")
    peak = np.unravel_index(temperature_k.argmax(), temperature_k.shape)
    print(f"Peak pellet outer temperature: {temperature_k[peak] - 273.15:.1f} °C "
          f"at {time[peak[0]]:.3f} s (slice {peak[1] + 1})")
    pre_pressure = pgas_mpa[peak[1]]
    active_peak = active[peak[1]]
    if np.any(active_peak):
        slice_volumes = np.broadcast_to(atomic_volume_a3, gas_umol.shape)[peak[1], active_peak]
        peak_nodes = np.flatnonzero(active_peak)
        max_idx = int(np.argmin(slice_volumes))
        peak_node = int(peak_nodes[max_idx]) + 1
        pre_pore, peak_pore = pore_pressure_mpa(
            np.array([tba_k[peak[1]], temperature_k[peak]]), slice_volumes[max_idx],
        )
        if np.ndim(atomic_volume_a3) > 0:
            min_idx = int(np.argmax(slice_volumes))
            pre_lo, peak_lo = pore_pressure_mpa(
                np.array([tba_k[peak[1]], temperature_k[peak]]), slice_volumes[min_idx],
            )
            print(f"Pore pressure in slice {peak[1] + 1}: max at node {peak_node} "
                  f"({pre_pore:.2f} MPa EOC → {peak_pore:.2f} MPa peak; "
                  f"slice range {pre_lo:.2f}–{pre_pore:.2f} → {peak_lo:.2f}–{peak_pore:.2f} MPa)")
        else:
            print(f"Pore pressure in slice {peak[1] + 1}: {pre_pore:.2f} MPa at GALILEE EOC "
                  f"({tba_k[peak[1]] - 273.15:.1f} °C) → {peak_pore:.2f} MPa at the LOCA peak")
    print(f"Gap pressure at peak: {pre_pressure:.3f} MPa GALILEE preload → "
          f"{gap_mpa[peak]:.3f} MPa RELAP ({pre_pressure - gap_mpa[peak]:+.3f} MPa unloading)")
    print(f"{len(time)} rows → {args.output}; final ROM release: {cumulative[-1]:.4%} of modeled HBS gas, "
          f"{rod[-1]:.5%} of rod-produced gas")
    if jernkvist:
        _, jernkvist_hbs, jernkvist_rod = jernkvist
        print(f"Jernkvist HBS rupture: {jernkvist_hbs[-1]:.4%} of modeled HBS gas, "
              f"{jernkvist_rod[-1]:.5%} of rod-produced gas")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="output CSV")
    parser.add_argument("--data-dir", type=Path, default=Path("wwer"))
    parser.add_argument("--plot", default="5tm.592", help="RELAP file in data-dir, or an absolute path")
    parser.add_argument("--assembly", help="GALILEE assembly ID (default: highest local EOC Rad_burn)")
    parser.add_argument("--rom", choices=("nn", "delaunay"), default="nn",
                        help="ROM backend for FGR evaluation: neural network (default) or "
                             "3D Delaunay linear interpolation")
    parser.add_argument("--weights", type=Path, default=Path(DEFAULT_WEIGHTS))
    parser.add_argument("--delaunay", type=Path, default=Path(DEFAULT_DELAUNAY),
                        help="pickled 3D Delaunay LinearNDInterpolator for --rom delaunay")
    radius = parser.add_mutually_exclusive_group(required=True)
    radius.add_argument("--pore-radius-profile", type=Path,
                        help="CSV with local burnup_GWd_tHM and pore_radius_um columns")
    radius.add_argument("--pore-radius-um", type=positive_number, help="fixed pore radius for comparisons")
    parser.add_argument("--porosity-profile", type=Path,
                        help="CSV with local burnup_GWd_tHM and hbs_porosity columns; "
                             "default: fixed 0.05")
    parser.add_argument("--atomic-volume-a3", type=positive_number, default=150.0)
    parser.add_argument("--atomic-volume-from-inventory", action="store_true",
                        help="derive the atomic volume by filling the fitted HBS pore volume "
                             "with all assigned HBS gas (overrides --atomic-volume-a3)")
    parser.add_argument("--unclamped-rom-radius", action="store_true",
                        help="evaluate the NN ROM with raw pore radii outside 0.60–0.90 µm "
                             "instead of clamping the NN radius input to its training bounds")
    parser.add_argument(
        "--rupture-stress-mpa", type=positive_number, default=DEFAULT_RUPTURE_STRESS_MPA,
        help="local principal rupture stress in MPa (default: %(default)g, from the NFIR-V calibration)",
    )
    parser.add_argument("--ref-csv", type=Path, help="optional five-column FGR reference")
    parser.add_argument("--compare-jernkvist", action="store_true",
                        help="add the Jernkvist (2019) HBS pore rupture comparison")
    parser.add_argument("--effective-burnup", action="store_true",
                        help="integrate Barani (2020) effective burnup below --hbs-temp-threshold-c "
                             "from BOC/MOC/EOC GALILEE tables in --data-dir (opt-in; default uses local EOC Rad_burn)")
    parser.add_argument(
        "--hbs-temp-threshold-c", type=positive_number, default=DEFAULT_HBS_TEMP_THRESHOLD_C,
        help="temperature threshold in °C for effective burnup integration (default: %(default)g)",
    )
    parser.add_argument(
        "--effective-burnup-lineage",
        choices=("auto", "power-history", "match", "batch-avg", "hottest"),
        default="auto",
        help="multi-cycle history source for --effective-burnup: auto (uses exact .ph power history "
             "when present, else equilibrium match), power-history, match, batch-avg, or hottest",
    )
    parser.add_argument(
        "--hbs-matrix-retention", type=nonnegative_number, default=0.0,
        help="asymptotic fission gas retained in the restructured HBS subgrain matrix in µmol/mm³ "
             "(subtracted from Rad_gas_s before filling HBS pores; e.g. 0.15 for Jernkvist C_g^inf = 150 mol/m³, default: 0)",
    )
    args = parser.parse_args()

    try:
        assembly, diameters, radial, tba_k, pgas_mpa = read_galilee(args.data_dir, args.assembly)
        plot = args.data_dir / args.plot
        structure, time, temperature_k, gap_mpa = read_relap(plot)
        eff_burnup = None
        hbs_burnup_mwd = None
        if args.effective_burnup:
            eff_burnup = read_effective_burnup(
                args.data_dir, assembly,
                temp_threshold_c=args.hbs_temp_threshold_c,
                lineage=args.effective_burnup_lineage,
            )
            hbs_burnup_mwd = eff_burnup.effective_burnup_mwd
        burnup_for_hbs = radial[:, :, 1] if hbs_burnup_mwd is None else hbs_burnup_mwd
        gas_umol, produced_umol = gas_inventory(
            diameters, radial, hbs_burnup_mwd=hbs_burnup_mwd,
            hbs_matrix_retention_umol_mm3=args.hbs_matrix_retention,
        )
        active = gas_umol > 0
        if not np.any(active):
            raise ValueError("the selected rod has no modeled HBS gas")
        if args.pore_radius_profile:
            radii = np.zeros_like(gas_umol)
            radii[active] = read_pore_radii(args.pore_radius_profile, burnup_for_hbs[active] / 1000)
        else:
            radii = np.full_like(gas_umol, args.pore_radius_um)
        if args.porosity_profile:
            porosity = np.zeros_like(gas_umol)
            porosity[active] = read_porosity_profile(
                args.porosity_profile, burnup_for_hbs[active] / 1000)
        else:
            porosity = np.full_like(gas_umol, POROSITY)
        if args.atomic_volume_from_inventory:
            atomic_volume_a3 = inventory_atomic_volume_a3(
                diameters, radial, porosity, hbs_burnup_mwd=hbs_burnup_mwd,
                hbs_matrix_retention_umol_mm3=args.hbs_matrix_retention,
            )
            counts, _ = pore_count(diameters, radial, radii, porosity, hbs_burnup_mwd=hbs_burnup_mwd)
            densities = pore_number_density_m3(radii, porosity)
            print(f"HBS pore count: {counts[active].min():.4g}–{counts[active].max():.4g} per annulus; "
                  f"number density: {densities[active].min():.4g}–{densities[active].max():.4g} m⁻³")
        else:
            atomic_volume_a3 = args.atomic_volume_a3

        clamp_rom_radius = not args.unclamped_rom_radius
        mean_temp, mean_gap, step, cumulative, rod, *jernkvist = simulate(
            temperature_k, gap_mpa, gas_umol, produced_umol, args.weights,
            atomic_volume_a3, args.rupture_stress_mpa, pore_radius_um=radii,
            porosity=porosity, preload_temperature_k=tba_k, preload_gap_mpa=pgas_mpa,
            compare_jernkvist=args.compare_jernkvist, clamp_rom_radius=clamp_rom_radius,
            rom=args.rom, delaunay_path=args.delaunay,
        )
        gas_by_slice = gas_umol.sum(axis=1)
        preload_mean = pgas_mpa @ gas_by_slice / gas_by_slice.sum()
        unloading_mean = preload_mean - mean_gap
        header = ("time_s,T_outer_mean_K,P_gap_mean_MPa,tFGR_step,FGR_cumulative,"
                  "FGR_of_rod_produced,Delta_P_gap_mean_MPa")
        if args.compare_jernkvist:
            header += ",Jernkvist_tFGR_step,Jernkvist_FGR_cumulative,Jernkvist_FGR_of_rod_produced"
        columns = (time, mean_temp, mean_gap, step, cumulative, rod, unloading_mean, *jernkvist)
        np.savetxt(args.output, np.column_stack(columns),
                   fmt="%.9g", delimiter=",", comments="", header=header)
        _print_summary(args, assembly, plot, structure, radial, eff_burnup, active,
                       gas_umol, radii, porosity, atomic_volume_a3, clamp_rom_radius,
                       tba_k, pgas_mpa, temperature_k, gap_mpa, time,
                       cumulative, rod, jernkvist)
        if args.ref_csv:
            error = reference_error(args.ref_csv, time, cumulative)
            print(f"Maximum absolute error: {error:.6g} (threshold 0.10)")
            return int(error > 0.10)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"tfgr: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
