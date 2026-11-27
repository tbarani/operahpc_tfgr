"""Estimate transient fission gas release for one MS-13 VVER rod."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import linear

from ms13 import AXIAL_SLICES, read_galilee, read_pore_radii, read_relap


DEFAULT_WEIGHTS = (
    "ROM_base/Neural_Network/Script_Neural_Network/assessment/modele_entraine_full.pth"
)
POROSITY = 0.05
DEFAULT_RUPTURE_STRESS_MPA = 275.0  # NFIR-V calibration
JERNKVIST_HBS_STRENGTH_MPA = 21.0  # Jernkvist (2019), Table 4.


def gas_inventory(diameters_mm, radial):
    rel_radius, burnup, produced, stored = np.moveaxis(radial, -1, 0)
    if (
        not np.all(np.isfinite(radial)) or not np.all(np.isfinite(diameters_mm))
        or np.any(diameters_mm <= 0)
        or np.any(rel_radius[:, 0] != 0) or np.any(rel_radius[:, -1] != 1)
        or np.any(np.diff(rel_radius, axis=1) <= 0)
        or np.any(stored < 0) or np.any(produced < 0)
    ):
        raise ValueError("invalid pellet geometry or gas inventory")

    # Radial values are local points (§3.3.3); use midpoint-bounded annuli.
    edges = np.column_stack((
        np.zeros(AXIAL_SLICES),
        (rel_radius[:, :-1] + rel_radius[:, 1:]) / 2,
        np.ones(AXIAL_SLICES),
    ))
    slice_height_mm = 3680 / AXIAL_SLICES  # Sum of the fuel zones
    slice_volume = np.pi * (diameters_mm / 2)**2 * slice_height_mm
    volume = slice_volume[:, None] * np.diff(edges**2, axis=1)

    hbs = np.interp(burnup / 1000, [20, 40, 60, 80, 100, 120, 140],
                    [0, 0.08, 0.27, 0.58, 0.85, 0.98, 1])
    # Assume the same stored gas per unit bulk volume in HBS and the rest.
    return volume * stored * hbs, (volume * produced).sum()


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


def nn_release(weights_path, normalized_pressure, pore_radius_um):
    """Evaluate the continuous ROM, including its extrapolated tails."""
    weights = torch.load(weights_path, map_location="cpu", weights_only=True)
    features = np.column_stack((
        np.broadcast_to(pore_radius_um, normalized_pressure.shape).ravel(),
        np.full(normalized_pressure.size, POROSITY),
        normalized_pressure.ravel(),
    ))
    inputs = torch.tensor(features, dtype=torch.float32)
    fractions = []
    with torch.inference_mode():
        for batch in inputs.split(32768):
            hidden = linear(batch, weights["fc1.weight"], weights["fc1.bias"]).relu_()
            fractions.append(linear(hidden, weights["fc2.weight"], weights["fc2.bias"]).sigmoid_())
    return torch.cat(fractions).numpy().reshape(normalized_pressure.shape)


def jernkvist_critical_pressure_mpa(temperature_k, hydro_mpa, pore_radius_um, porosity):
    """Equation (22) \sigma_1 = -p_h; positive p_h --> compression."""
    surface_energy = 0.89 - 1.4e-4 * temperature_k  # Table 2, J/m².
    capillary_mpa = 2 * surface_energy / pore_radius_um  # N/m divided by µm gives MPa.
    return capillary_mpa + (JERNKVIST_HBS_STRENGTH_MPA * (1 - porosity) + hydro_mpa) / porosity


def release_history(fraction, gas_weights, hbs_to_produced):
    # The first row is the EOC preload, before any new LOCA release.
    peak_fraction = np.maximum.accumulate(fraction, axis=0)
    newly_released = peak_fraction[1:] - peak_fraction[0]
    cumulative = np.sum(newly_released * gas_weights, axis=1)
    return np.diff(cumulative, prepend=0), cumulative, cumulative * hbs_to_produced


def simulate(temperature_k, gap_mpa, gas_umol, produced_umol,
             weights_path, atomic_volume_a3, rupture_stress_mpa, *,
             pore_radius_um, preload_temperature_k=None, preload_gap_mpa=None,
             compare_jernkvist=False):
    if np.any(gap_mpa < 0):
        raise ValueError("gap pressure cannot be negative")
    gas_umol = np.asarray(gas_umol)
    if gas_umol.ndim == 1:
        gas_umol = gas_umol[:, None]
    gas_by_slice = gas_umol.sum(axis=1)
    pre_temp = temperature_k[0] if preload_temperature_k is None else np.asarray(preload_temperature_k)
    pre_gap = gap_mpa[0] if preload_gap_mpa is None else np.asarray(preload_gap_mpa)
    if pre_temp.shape != gas_by_slice.shape or not np.all(np.isfinite(pre_temp)) or np.any(pre_temp <= 0):
        raise ValueError("preload temperature must be finite and positive for each axial slice")
    if pre_gap.shape != gas_by_slice.shape or not np.all(np.isfinite(pre_gap)) or np.any(pre_gap < 0):
        raise ValueError("preload pressure must be finite and nonnegative for each axial slice")
    hbs_umol = gas_by_slice.sum()
    if hbs_umol <= 0 or produced_umol <= 0:
        raise ValueError("the selected rod has no modeled HBS gas or produced gas")

    # Pressure is uniform across a slice; pore geometry and inventory are local.
    active = gas_umol > 0
    cell_slices = np.nonzero(active)[0]
    cell_radii = np.broadcast_to(pore_radius_um, gas_umol.shape)[active]
    if not np.all(np.isfinite(cell_radii)) or np.any(cell_radii <= 0):
        raise ValueError("active cells must have a finite positive pore radius")
    temperature_history = np.vstack((pre_temp, temperature_k))
    pore_mpa = pore_pressure_mpa(temperature_history, atomic_volume_a3)[:, cell_slices]
    # (1 - p_hydro / p_pore) / (1 + p_hydro / sigma_R). Use gas pressure
    # as p_hydro; the RELAP plot does not include pellet–clad contact stress.
    hydro_mpa = np.vstack((pre_gap, gap_mpa))[:, cell_slices]
    normalized_pressure = (pore_mpa - hydro_mpa) / (rupture_stress_mpa + hydro_mpa)
    fraction = nn_release(weights_path, normalized_pressure, cell_radii)
    gas_weights = gas_umol[active] / hbs_umol
    hbs_to_produced = hbs_umol / produced_umol
    slice_weights = gas_by_slice / hbs_umol
    result = (temperature_k @ slice_weights, gap_mpa @ slice_weights,
              *release_history(fraction, gas_weights, hbs_to_produced))
    if compare_jernkvist:
        critical_mpa = jernkvist_critical_pressure_mpa(
            temperature_history[:, cell_slices], hydro_mpa, cell_radii, POROSITY,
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="output CSV")
    parser.add_argument("--data-dir", type=Path, default=Path("wwer"))
    parser.add_argument("--plot", default="5tm.592", help="RELAP file in data-dir, or an absolute path")
    parser.add_argument("--assembly", help="GALILEE assembly ID (default: peak EOC local LHGR)")
    parser.add_argument("--weights", type=Path, default=Path(DEFAULT_WEIGHTS))
    radius = parser.add_mutually_exclusive_group(required=True)
    radius.add_argument("--pore-radius-profile", type=Path,
                        help="CSV with local burnup_GWd_tHM and pore_radius_um columns")
    radius.add_argument("--pore-radius-um", type=positive_number, help="fixed pore radius for comparisons")
    parser.add_argument("--atomic-volume-a3", type=positive_number, default=150.0)
    parser.add_argument(
        "--rupture-stress-mpa", type=positive_number, default=DEFAULT_RUPTURE_STRESS_MPA,
        help="local principal rupture stress in MPa (default: %(default)g, from the NFIR-V calibration)",
    )
    parser.add_argument("--ref-csv", type=Path, help="optional five-column FGR reference")
    parser.add_argument("--compare-jernkvist", action="store_true",
                        help="add the Jernkvist (2019) HBS pore rupture comparison")
    args = parser.parse_args()

    try:
        assembly, diameters, radial, tba_k, pgas_mpa = read_galilee(args.data_dir, args.assembly)
        plot = args.data_dir / args.plot
        structure, time, temperature_k, gap_mpa = read_relap(plot)
        gas_umol, produced_umol = gas_inventory(diameters, radial)
        active = gas_umol > 0
        if not np.any(active):
            raise ValueError("the selected rod has no modeled HBS gas")
        if args.pore_radius_profile:
            radii = np.zeros_like(gas_umol)
            radii[active] = read_pore_radii(args.pore_radius_profile, radial[:, :, 1][active] / 1000)
        else:
            radii = np.full_like(gas_umol, args.pore_radius_um)

        mean_temp, mean_gap, step, cumulative, rod, *jernkvist = simulate(
            temperature_k, gap_mpa, gas_umol, produced_umol, args.weights,
            args.atomic_volume_a3, args.rupture_stress_mpa, pore_radius_um=radii,
            preload_temperature_k=tba_k, preload_gap_mpa=pgas_mpa,
            compare_jernkvist=args.compare_jernkvist,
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
        print(f"GALILEE EOC {assembly} + RELAP5 {structure[:-1]}.{structure[-1]} ({plot})")
        if args.assembly is None:
            print("GALILEE assembly chosen by peak EOC local LHGR; MS-13 gives no LOCA crosswalk.")
        print(f"Rupture stress: {args.rupture_stress_mpa:g} MPa; "
              f"pore atomic volume: {args.atomic_volume_a3:g} Å³/atom")
        min_radius, max_radius = radii[active].min(), radii[active].max()
        print(f"Pore radii in HBS: {min_radius:.4g}–{max_radius:.4g} µm")
        if min_radius < 0.60 or max_radius > 0.90:
            print("Some pore radii are outside the ROM training range (0.60–0.90 µm).")
        peak = np.unravel_index(temperature_k.argmax(), temperature_k.shape)
        print(f"Peak pellet outer temperature: {temperature_k[peak] - 273.15:.1f} °C "
              f"at {time[peak[0]]:.3f} s (slice {peak[1] + 1})")
        pre_pressure = pgas_mpa[peak[1]]
        pre_pore, peak_pore = pore_pressure_mpa(
            np.array([tba_k[peak[1]], temperature_k[peak]]), args.atomic_volume_a3,
        )
        print(f"Pore pressure in that slice: {pre_pore:.2f} MPa at GALILEE EOC "
              f"({tba_k[peak[1]] - 273.15:.1f} °C) → {peak_pore:.2f} MPa at the LOCA peak")
        print(f"Gap pressure at peak: {pre_pressure:.3f} MPa GALILEE preload → "
              f"{gap_mpa[peak]:.3f} MPa RELAP ({pre_pressure - gap_mpa[peak]:+.3f} MPa unloading)")
        print(f"{len(time)} rows → {args.output}; final ROM release: {cumulative[-1]:.4%} of modeled HBS gas, "
              f"{rod[-1]:.5%} of rod-produced gas")
        if jernkvist:
            _, jernkvist_hbs, jernkvist_rod = jernkvist
            print(f"Jernkvist HBS rupture: {jernkvist_hbs[-1]:.4%} of modeled HBS gas, "
                  f"{jernkvist_rod[-1]:.5%} of rod-produced gas")
        if args.ref_csv:
            error = reference_error(args.ref_csv, time, cumulative)
            print(f"Maximum absolute error: {error:.6g} (threshold 0.10)")
            return int(error > 0.10)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"tfgr: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
