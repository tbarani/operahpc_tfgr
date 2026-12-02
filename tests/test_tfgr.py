import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import Delaunay
import torch

from ms13 import (AXIAL_SLICES, EOC_FILE, RADIAL_NODES, STATE_FILE,
                  integrate_cycle_effective_burnup, radial_temperature_c,
                  read_effective_burnup, read_galilee, read_pore_radii,
                  read_porosity_profile, read_relap)
from tfgr import (DEFAULT_RUPTURE_STRESS_MPA, ROM_RADIUS_BOUNDS_UM, annulus_volumes,
                  delaunay_release, gas_inventory, inventory_atomic_volume_a3,
                  jernkvist_critical_pressure_mpa, nn_release, pore_count,
                  pore_number_density_m3, pore_pressure_mpa, simulate)


class TfgrTests(unittest.TestCase):
    def test_galilee_selects_peak_local_eoc_burnup_and_honors_override(self):
        with tempfile.TemporaryDirectory() as directory:
            data_dir = Path(directory)
            fr_rows = ["FA_number Core_pos Ax_slice Ax_burnup DBA TBA PGAS POW\n", "units\n"]
            radial_rows = ["FA_number Core_pos Ax_slice Rad_node Rel_rad Rad_burn Rad_gas_c Rad_gas_s\n",
                           "units\n"]
            for assembly, power, diameter in [("_hot", 30, 7.8), ("_burned", 10, 7.9)]:
                for axial in range(1, AXIAL_SLICES + 1):
                    # _hot leads in power and Ax_burnup; _burned has the peak Rad_burn.
                    axial_burnup = 70000 if assembly == "_hot" else 60000
                    fr_rows.append(f"{assembly} 2,1 {axial} {axial_burnup} {diameter} 320 5 {power}\n")
                    for node in range(1, RADIAL_NODES + 1):
                        burnup = (164100 if (assembly, axial, node) == ("_burned", 7, RADIAL_NODES)
                                  else axial_burnup)
                        radial_rows.append(f"{assembly} 2,1 {axial} {node} 0.5 {burnup} 1 1\n")
            (data_dir / EOC_FILE.format("FR_input")).write_text("".join(fr_rows))
            (data_dir / EOC_FILE.format("rad_FG")).write_text("".join(radial_rows))

            assembly, diameters, radial, _, _ = read_galilee(data_dir)
            self.assertEqual(assembly, "_burned")
            np.testing.assert_allclose(diameters, 7.9)
            self.assertEqual(radial[6, RADIAL_NODES - 1, 1], 164100)
            self.assertEqual(read_galilee(data_dir, "_hot")[0], "_hot")

    def test_relap_reads_outer_block_and_converts_units(self):
        nodes = [f"592{i:03d}" for i in range(1, 23)]
        ids = ["0", "991", *(node + "01" for node in nodes), "991",
               *(node + "05" for node in nodes), "991", *nodes]
        headers = [
            ["unused"] * 70,
            ids,
            ["time_run", "time_s"] + ["unused"] * 68,
            ["si"] * 70,
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "5tm.592"
            with path.open("w") as file:
                for row in headers:
                    file.write(" ".join(f'"{value}"' for value in row) + "\n")
                for time in (-1, 0, 1):
                    row = [time + 500, time, *([1700] * 22), 0,
                           *range(300 + time, 322 + time), 0, *([4e6] * 22)]
                    file.write(" ".join(map(str, row)) + "\n")
            structure, time, temperature, gap = read_relap(path)

        self.assertEqual(structure, "0592")
        np.testing.assert_array_equal(time, [0, 1])
        np.testing.assert_allclose(temperature[0], np.arange(300, 322) + 273.15)
        np.testing.assert_allclose(gap, np.full((2, 22), 4.0))

    def test_eos_uses_atomic_volume_and_kelvin(self):
        self.assertAlmostEqual(float(pore_pressure_mpa(np.array(1243.0), 150.0)), 207.6506218, places=6)

    def test_jernkvist_critical_pressure_includes_capillarity_and_confinement(self):
        threshold = jernkvist_critical_pressure_mpa(1000.0, np.array([0.0, 4.0]), 0.75, 0.05)
        np.testing.assert_allclose(threshold, [401.0, 481.0])

    def test_jernkvist_releases_local_inventory_once_after_preload(self):
        # All pores are at 450 MPa. Only the first slice gains release when its
        # external pressure drops; the second was already ruptured at EOC.
        temperature = np.full((3, 2), 1000.0)
        gap = np.array([[4.0, 4.0], [2.0, 2.0], [4.0, 4.0]])
        with patch("tfgr.pore_pressure_mpa", return_value=np.full((4, 2), 450.0)), \
             patch("tfgr.nn_release", return_value=np.zeros((4, 2))):
            result = simulate(
                temperature, gap, np.array([1.0, 3.0]), 20.0, Path("unused"), 150.0, 275.0,
                pore_radius_um=0.75, preload_gap_mpa=np.array([4.0, 2.0]), compare_jernkvist=True,
            )
        step, hbs, rod = result[5:]
        np.testing.assert_allclose(step, [0, 0.25, 0])
        np.testing.assert_allclose(hbs, [0, 0.25, 0.25])
        np.testing.assert_allclose(rod, [0, 0.05, 0.05])

    def test_local_radius_profile_interpolates_without_extrapolating(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "radii.csv"
            path.write_text("burnup_GWd_tHM,pore_radius_um\n20,0.60\n60,0.90\n")
            np.testing.assert_allclose(read_pore_radii(path, np.array([20, 40, 60])), [0.60, 0.75, 0.90])
            with self.assertRaisesRegex(ValueError, "cover the active local burnup range"):
                read_pore_radii(path, np.array([19, 40]))

    def test_inventory_atomic_volume_is_per_annulus_and_closes_the_mass_balance(self):
        # All 22 slices identical, two annuli with stored 2 and 4 µmol/mm³ at 50 GWd/tHM
        # (HBS fraction 0.175), porosity 0.1, radius 0.75 µm.
        diameters = np.full(AXIAL_SLICES, 2.0)
        one_slice = np.array([[0.0, 50000, 1.0, 2.0], [1.0, 50000, 1.0, 4.0]])
        radial = np.broadcast_to(one_slice, (AXIAL_SLICES, 2, 4)).copy()
        porosity = np.full((AXIAL_SLICES, 2), 0.1)
        radii = np.full((AXIAL_SLICES, 2), 0.75)
        gas, _ = gas_inventory(diameters, radial)
        volume, hbs = annulus_volumes(diameters, radial)
        pore_mm3 = volume * hbs * porosity
        v_at = inventory_atomic_volume_a3(diameters, radial, porosity, radii)
        # Per annulus: atomic volume = annulus pore volume / annulus gas atoms.
        atoms = gas * 6.02214076e17
        np.testing.assert_allclose(v_at, pore_mm3 * 1e-9 / atoms * 1e30, rtol=1e-12)
        # Equivalently phi / c_stored: annulus 0 has 2 µmol/mm³, annulus 1 has 4.
        np.testing.assert_allclose(v_at[0, 0] / v_at[0, 1], 2.0, rtol=1e-9)
        # Pore count per annulus: N = phi V_HBS / ((4/3) pi r^3).
        counts, pore_check = pore_count(diameters, radial, radii, porosity)
        np.testing.assert_allclose(pore_check, pore_mm3)
        sphere_mm3 = 4 / 3 * np.pi * 0.75e-3 ** 3
        np.testing.assert_allclose(counts, pore_mm3 / sphere_mm3)
        # Volumetric pore number density in HBS (pores/m³): phi / ((4/3) pi r^3).
        density_m3 = pore_number_density_m3(radii, porosity)
        np.testing.assert_allclose(density_m3, 0.1 / (4 / 3 * np.pi * 0.75e-6 ** 3))
        # Global mass balance: sum(gas * V_at) == sum(pore volume).
        self.assertAlmostEqual(np.sum(gas * 6.02214076e17 * v_at * 1e-30),
                               np.sum(pore_mm3) * 1e-9, places=20)

    def test_porosity_profile_interpolates_and_validates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "porosity.csv"
            path.write_text("burnup_GWd_tHM,hbs_porosity\n20,0.05\n60,0.15\n")
            np.testing.assert_allclose(read_porosity_profile(path, np.array([20, 40, 60])),
                                       [0.05, 0.10, 0.15])
            with self.assertRaisesRegex(ValueError, "cover the active local burnup range"):
                read_porosity_profile(path, np.array([19, 40]))
            path.write_text("burnup_GWd_tHM,hbs_porosity\n20,0.05\n60,1.2\n")
            with self.assertRaisesRegex(ValueError, "porosity must lie in"):
                read_porosity_profile(path, np.array([20, 60]))

    def test_uses_each_radial_cells_porosity_in_the_rom(self):
        local_release = np.array([[0, 0], [0, 0], [0.10, 0.30]])
        with patch("tfgr.nn_release", return_value=local_release) as rom:
            _, _, _, release, _ = simulate(
                np.array([[800.0], [850.0]]), np.full((2, 1), 4.0),
                np.array([[1.0, 0.0, 3.0]]), 20.0, Path("unused"), 150.0, 275.0,
                pore_radius_um=np.array([[0.60, 0.0, 0.90]]),
                porosity=np.array([[0.05, 0.0, 0.15]]),
            )
        np.testing.assert_array_equal(rom.call_args.args[3], [0.05, 0.15])
        np.testing.assert_allclose(release, [0, 0.25])

    def test_uses_each_radial_cells_radius_in_the_rom(self):
        # Lower-radius cell adds 0.10, higher-radius cell adds 0.30.
        local_release = np.array([[0, 0], [0, 0], [0.10, 0.30]])
        with patch("tfgr.nn_release", return_value=local_release) as rom:
            _, _, _, release, _ = simulate(
                np.array([[800.0], [850.0]]), np.full((2, 1), 4.0),
                np.array([[1.0, 0.0, 3.0]]), 20.0, Path("unused"), 150.0, 275.0,
                pore_radius_um=np.array([[0.60, 0.0, 0.90]]),
            )
        np.testing.assert_array_equal(rom.call_args.args[2], [0.60, 0.90])
        pressure = rom.call_args.args[1]
        np.testing.assert_array_equal(pressure[:, 0], pressure[:, 1])
        np.testing.assert_allclose(release, [0, 0.25])

    def test_network_does_not_clip_pressure_or_force_release_endpoints(self):
        # One active neuron gives sigmoid(pressure) for positive inputs.
        weights = {
            "fc1.weight": torch.zeros(100, 3),
            "fc1.bias": torch.zeros(100),
            "fc2.weight": torch.zeros(1, 100),
            "fc2.bias": torch.zeros(1),
        }
        weights["fc1.weight"][0, 2] = 1
        weights["fc2.weight"][0, 0] = 1
        pressure = np.array([0.78, 0.79, 1.77, 1.78])
        with patch("tfgr.torch.load", return_value=weights):
            release = nn_release(Path("unused"), pressure, 0.75, 0.05)
        np.testing.assert_allclose(release, 1 / (1 + np.exp(-pressure)), rtol=1e-6)

    def test_calibrated_stress_sets_normalized_loading(self):
        with patch("tfgr.nn_release", side_effect=lambda _, p, r, a: p) as rom:
            _, _, step, hbs, produced = simulate(
                np.array([[800.0], [1005.96 + 273.15]]), np.array([[4.0], [2.68726]]),
                np.array([1.0]), 20.0, Path("unused"), 150.0, DEFAULT_RUPTURE_STRESS_MPA,
                pore_radius_um=0.75,
            )
        self.assertEqual(DEFAULT_RUPTURE_STRESS_MPA, 275.0)
        np.testing.assert_allclose(rom.call_args.args[1][-1], [0.764491092])
        self.assertGreater(step[-1], 0)
        np.testing.assert_allclose(produced, hbs / 20)

    def test_pressure_drop_can_trigger_release_at_constant_temperature(self):
        # Unloading raises the continuous ROM response. Repressurizing cannot undo it.
        with patch("tfgr.nn_release", side_effect=lambda _, p, r, a: p):
            _, _, step, hbs, _ = simulate(
                np.full((3, 1), 1005.96 + 273.15), np.array([[4.00423], [2.68726], [4.00423]]),
                np.array([1.0]), 20.0, Path("unused"), 150.0, 265.0,
                pore_radius_um=0.75,
            )
        increase = 0.7930502058785043 - 0.7842719300512586
        np.testing.assert_allclose(step, [0, increase, 0])
        np.testing.assert_allclose(hbs, [0, increase, increase])

    def test_preload_is_used_to_count_release_at_first_loca_sample(self):
        with patch("tfgr.nn_release", side_effect=lambda _, p, r, a: p):
            _, _, step, hbs, _ = simulate(
                np.full((2, 1), 1005.96 + 273.15), np.array([[2.68726], [5.352]]),
                np.array([1.0]), 20.0, Path("unused"), 150.0, 265.0,
                pore_radius_um=0.75, preload_gap_mpa=np.array([5.352]),
            )
        increase = 0.7930502058785043 - 0.775376903644333
        np.testing.assert_allclose(step, [increase, 0])
        np.testing.assert_allclose(hbs, [increase, increase])

    def test_preload_uses_irradiation_temperature_for_pore_pressure(self):
        base_k = 377.4 + 273.15
        with patch("tfgr.nn_release", side_effect=lambda _, p, r, a: p) as rom:
            simulate(
                np.array([[800.0], [850.0]]), np.full((2, 1), 4.0),
                np.array([1.0]), 20.0, Path("unused"), 150.0, 275.0,
                pore_radius_um=0.75, preload_temperature_k=np.array([base_k]),
                preload_gap_mpa=np.array([5.352]),
            )
        first_pore = pore_pressure_mpa(np.array(base_k), 150.0)
        first_loading = (first_pore - 5.352) / (275.0 + 5.352)
        np.testing.assert_allclose(rom.call_args.args[1][0], [first_loading])

    def test_release_uses_slice_maxima_and_subtracts_initial_release(self):
        predicted = np.array([[0.1, 0.2], [0.1, 0.2], [0.5, 0.1], [0.3, 0.6], [0.1, 0.1]])
        with patch("tfgr.nn_release", return_value=predicted) as rom:
            _, _, step, hbs, produced = simulate(
                np.full((4, 3), 1243.0), np.full((4, 3), 5.0),
                np.array([1.0, 3.0, 0.0]), 16.0, Path("unused"), 150.0, 150.0,
                pore_radius_um=0.75,
            )
        pressure = (207.6506218 - 5) / (150 + 5)
        np.testing.assert_allclose(rom.call_args.args[1], np.full((5, 2), pressure))
        np.testing.assert_allclose(step, [0, 0.1, 0.3, 0])
        np.testing.assert_allclose(hbs, [0, 0.1, 0.4, 0.4])
        np.testing.assert_allclose(produced, [0, 0.025, 0.1, 0.1])

    def test_rom_radius_clamped_by_default_while_jernkvist_keeps_physical_radius(self):
        local_release = np.array([[0.0, 0.0], [0.1, 0.2], [0.2, 0.4]])
        with patch("tfgr.nn_release", return_value=local_release) as rom, \
             patch("tfgr.jernkvist_critical_pressure_mpa", wraps=jernkvist_critical_pressure_mpa) as jern:
            simulate(
                np.array([[800.0], [900.0]]), np.full((2, 1), 4.0),
                np.array([[1.0, 2.0]]), 20.0, Path("unused"), 150.0, 275.0,
                pore_radius_um=np.array([[0.25, 2.50]]),
                porosity=np.array([[0.06, 0.15]]),
                compare_jernkvist=True,
            )
        np.testing.assert_array_equal(rom.call_args.args[2], list(ROM_RADIUS_BOUNDS_UM))
        np.testing.assert_array_equal(jern.call_args.args[2], [0.25, 2.50])

        with patch("tfgr.nn_release", return_value=local_release) as rom_unclamped:
            simulate(
                np.array([[800.0], [900.0]]), np.full((2, 1), 4.0),
                np.array([[1.0, 2.0]]), 20.0, Path("unused"), 150.0, 275.0,
                pore_radius_um=np.array([[0.25, 2.50]]),
                porosity=np.array([[0.06, 0.15]]),
                clamp_rom_radius=False,
            )
        np.testing.assert_array_equal(rom_unclamped.call_args.args[2], [0.25, 2.50])

    def test_annulus_volumes_supports_arbitrary_slice_count_and_rejects_negative_burnup(self):
        diameters = np.array([8.0, 8.0])
        radial = np.array([
            [[0.0, 40000, 1.0, 1.0], [1.0, 60000, 1.0, 1.0]],
            [[0.0, 80000, 1.0, 1.0], [1.0, 100000, 1.0, 1.0]],
        ])
        vol, hbs = annulus_volumes(diameters, radial)
        self.assertEqual(vol.shape, (2, 2))
        np.testing.assert_allclose(vol.sum(), np.pi * 4.0**2 * 3680.0)
        np.testing.assert_allclose(hbs, [[0.08, 0.27], [0.58, 0.85]])

        bad = radial.copy()
        bad[0, 0, 1] = -100.0
        with self.assertRaises(ValueError):
            annulus_volumes(diameters, bad)

    def test_profile_readers_handle_empty_query(self):
        with tempfile.TemporaryDirectory() as directory:
            r_path = Path(directory) / "r.csv"
            r_path.write_text("burnup_GWd_tHM,pore_radius_um\n20,0.60\n60,0.90\n")
            p_path = Path(directory) / "p.csv"
            p_path.write_text("burnup_GWd_tHM,hbs_porosity\n20,0.05\n60,0.15\n")
            self.assertEqual(read_pore_radii(r_path, np.array([])).size, 0)
            self.assertEqual(read_porosity_profile(p_path, np.array([])).size, 0)

    def test_delaunay_release_interpolates_and_fills_physical_asymptotes(self):
        # Synthetic linear FGR(R, alpha, p*) = (p* - 0.8) / 0.8 over [0.6, 0.9] x [0.05, 0.20] x [0.8, 1.6]
        grid_r = [0.60, 0.90]
        grid_a = [0.05, 0.20]
        grid_p = [0.80, 1.60]
        pts = np.array([[r, a, p] for r in grid_r for a in grid_a for p in grid_p])
        vals = (pts[:, 2] - 0.80) / 0.80
        interp = LinearNDInterpolator(Delaunay(pts), vals)
        with tempfile.TemporaryDirectory() as directory:
            pkl_path = Path(directory) / "interp.pkl"
            with pkl_path.open("wb") as file:
                pickle.dump(interp, file)

            # Query below hull (0.4), inside hull (1.0, 1.2), and above hull (2.2),
            # including out-of-box geometry (r=2.5 -> clamped to 0.90).
            p_query = np.array([[0.40, 1.00], [1.20, 2.20]])
            out = delaunay_release(pkl_path, p_query, np.array([0.25, 2.50]), np.array([0.05, 0.15]))
            np.testing.assert_allclose(out, [[0.0, 0.25], [0.5, 1.0]], atol=1e-12)

            # End-to-end simulate() with rom="delaunay"
            with patch("tfgr.pore_pressure_mpa",
                       return_value=np.array([[100.0], [330.0], [500.0]])):
                _, _, step, hbs, rod = simulate(
                    np.array([[900.0], [1100.0]]), np.zeros((2, 1)),
                    np.array([2.0]), 10.0, Path("unused"), 150.0, 275.0,
                    pore_radius_um=0.75, porosity=0.10,
                    preload_temperature_k=np.array([600.0]), preload_gap_mpa=np.array([0.0]),
                    rom="delaunay", delaunay_path=pkl_path,
                )
            # p* = [100/275=0.364 -> 0.0, 330/275=1.2 -> 0.5, 500/275=1.818 -> 1.0]
            np.testing.assert_allclose(step, [0.5, 0.5], atol=1e-12)
            np.testing.assert_allclose(hbs, [0.5, 1.0], atol=1e-12)
            np.testing.assert_allclose(rod, [0.1, 0.2], atol=1e-12)

            # Unclamped radius must be rejected with Delaunay
            with self.assertRaisesRegex(ValueError, "not supported with Delaunay"):
                simulate(
                    np.array([[900.0]]), np.zeros((1, 1)),
                    np.array([1.0]), 10.0, Path("unused"), 150.0, 275.0,
                    pore_radius_um=0.75, rom="delaunay", delaunay_path=pkl_path,
                    clamp_rom_radius=False,
                )

    def test_radial_temperature_profile_matches_tbi_tbm_tba_and_isothermal(self):
        r = np.linspace(0.0, 1.0, 4001)
        rel = np.vstack((r, r, r))
        tbi = np.array([1100.0, 800.0, 350.0])
        tba = np.array([400.0, 340.0, 350.0])
        # Parabolic (alpha=0.5), rim-skewed (alpha=0.52), and isothermal
        tbm = np.array([750.0, 340.0 + 0.52 * 460.0, 350.0])
        prof = radial_temperature_c(rel, tbi, tba, tbm)
        np.testing.assert_allclose(prof[:, 0], tbi, atol=1e-12)
        np.testing.assert_allclose(prof[:, -1], tba, atol=1e-12)
        area_mean = np.trapz(2.0 * r * prof, r, axis=1)
        np.testing.assert_allclose(area_mean, tbm, atol=1e-3)
        np.testing.assert_allclose(prof[2], 350.0, atol=1e-12)

    def test_integrate_cycle_effective_burnup_linear_crossing_and_bounds(self):
        # 4 radial nodes: all-cold, crossing 900->1100 (50% cold), exact threshold 1000, all-hot
        b0 = np.array([[0.0, 0.0, 0.0, 0.0]])
        b1 = np.array([[20000.0, 20000.0, 20000.0, 20000.0]])
        b2 = np.array([[30000.0, 30000.0, 30000.0, 30000.0]])
        t0 = np.array([[600.0, 900.0, 1000.0, 1050.0]])
        t1 = np.array([[800.0, 1100.0, 1000.0, 1150.0]])
        t2 = np.array([[700.0, 900.0, 1000.0, 1100.0]])
        eff, tot = integrate_cycle_effective_burnup([b0, b1, b2], [t0, t1, t2], temp_threshold_c=1000.0)
        np.testing.assert_allclose(tot, [[30000.0, 30000.0, 30000.0, 30000.0]])
        # Node 0: 20k + 10k; Node 1: 0.5*20k + 0.5*10k = 15k; Node 2: 0; Node 3: 0
        np.testing.assert_allclose(eff, [[30000.0, 15000.0, 0.0, 0.0]], atol=1e-12)

    def test_read_effective_burnup_3cycle_lineages_and_high_threshold_conservation(self):
        with tempfile.TemporaryDirectory() as directory:
            data_dir = Path(directory)
            # 2 slices x 3 radial nodes (r = 0, 0.5, 1.0); 2 C1, 2 C2, 1 C3
            # _c1_cool (TBI=950->1050->950), _c1_hot (TBI=1100->1200->1100)
            # _c2_cool matches _c1_cool EOC (24k), _c2_hot matches _c1_hot EOC (28k)
            # _c3 matches _c2_cool EOC (45k) at BOC and reaches 62k EOC (cool: TBI=780)
            specs = {
                "_c1_cool": ("1,1", [(0, 950, 380), (12000, 1050, 370), (24000, 950, 360)]),
                "_c1_hot":  ("1,2", [(0, 1100, 380), (14000, 1200, 370), (28000, 1100, 360)]),
                "_c2_cool": ("2,1", [(24000, 880, 350), (35000, 900, 350), (45000, 820, 340)]),
                "_c2_hot":  ("2,2", [(28000, 1040, 360), (40000, 1020, 350), (50000, 960, 350)]),
                "_c3":      ("3,1", [(45000, 760, 340), (54000, 780, 340), (62000, 740, 340)]),
            }
            rel_r = [0.0, 0.5, 1.0]
            rad_factor = [1.0, 1.05, 2.2]  # rim peaking
            for s_idx, state in enumerate(("BOC", "MOC", "EOC")):
                fr_lines = ["FA_number Core_pos Ax_slice Ax_burnup TBI TBA TBM\n", "units\n"]
                fg_lines = ["FA_number Core_pos Ax_slice Rad_node Rel_rad Rad_burn Rad_gas_c Rad_gas_s\n", "units\n"]
                for fa, (pos, hist) in specs.items():
                    bu_ax, tbi, tba = hist[s_idx]
                    tbm = 0.5 * (tbi + tba)
                    for sl in (1, 2):
                        sl_scale = 1.0 if sl == 1 else 0.9
                        fr_lines.append(f"{fa} {pos} {sl} {bu_ax * sl_scale:.1f} {tbi:.1f} {tba:.1f} {tbm:.1f}\n")
                        for n_idx, (rr, rf) in enumerate(zip(rel_r, rad_factor), start=1):
                            fg_lines.append(
                                f"{fa} {pos} {sl} {n_idx} {rr:.3f} {bu_ax * sl_scale * rf:.1f} 1.0 1.0\n"
                            )
                (data_dir / STATE_FILE.format("FR_input", state)).write_text("".join(fr_lines))
                (data_dir / STATE_FILE.format("rad_FG", state)).write_text("".join(fg_lines))

            # Default threshold is 800 °C; also check 1,000 °C and unconstrained 5,000 °C
            res_default = read_effective_burnup(data_dir, "_c3", lineage="match")
            self.assertEqual(res_default.temp_threshold_c, 800.0)
            self.assertLess(res_default.effective_burnup_mwd[0, 0], 50000.0)

            res_match = read_effective_burnup(data_dir, "_c3", temp_threshold_c=1000.0, lineage="match")
            res_avg = read_effective_burnup(data_dir, "_c3", temp_threshold_c=1000.0, lineage="batch-avg")
            res_hot = read_effective_burnup(data_dir, "_c3", temp_threshold_c=1000.0, lineage="hottest")
            res_inf = read_effective_burnup(data_dir, "_c3", temp_threshold_c=5000.0, lineage="match")

            self.assertEqual(res_match.lineage, ("_c1_cool", "_c2_cool", "_c3"))
            self.assertEqual(res_hot.lineage, ("_c1_hot", "_c2_hot", "_c3"))
            self.assertEqual(res_avg.lineage, ("batch-avg C1(2)", "batch-avg C2(2)", "_c3"))
            # High threshold recovers exact EOC local burnup everywhere
            np.testing.assert_allclose(res_inf.effective_burnup_mwd, res_inf.local_burnup_mwd, atol=1e-9)
            # Rim (node 3, T = TBA <= 380°C) is 100% cold in every mode
            np.testing.assert_allclose(res_match.effective_burnup_mwd[:, 2], res_match.local_burnup_mwd[:, 2])
            np.testing.assert_allclose(res_hot.effective_burnup_mwd[:, 2], res_hot.local_burnup_mwd[:, 2])
            # Center (node 1) is reduced below local burnup, more strongly in hottest lineage than match
            self.assertLess(res_match.effective_burnup_mwd[0, 0], res_match.local_burnup_mwd[0, 0])
            self.assertLess(res_hot.effective_burnup_mwd[0, 0], res_match.effective_burnup_mwd[0, 0])
            self.assertLess(res_hot.effective_burnup_mwd[0, 0], res_avg.effective_burnup_mwd[0, 0])
            self.assertLess(res_avg.effective_burnup_mwd[0, 0], res_match.effective_burnup_mwd[0, 0])
            # Exact analytical check on _c3 slice 1 node 1 for match:
            # C1 (_c1_cool): 950->1050 (0.5 cold on 12k) + 1050->950 (0.5 cold on 12k) = 12k / 24k
            # C2 (_c2_cool): all < 1000 -> 21k / 21k; prior total = 45k == _c3 BOC (scale = 1.0)
            # C3 (_c3): all < 1000 -> 17k; total bu_eff = 12k + 21k + 17k = 50k (vs 62k local)
            np.testing.assert_allclose(res_match.effective_burnup_mwd[0, 0], 50000.0, atol=1e-9)

            with self.assertRaisesRegex(ValueError, "unsupported effective-burnup lineage"):
                read_effective_burnup(data_dir, "_c3", lineage="unknown")

    def test_hbs_burnup_mwd_override_controls_hbs_fraction_and_inventory(self):
        diameters = np.array([7.8])
        radial = np.array([[[0.0, 65000.0, 0.8, 0.7], [1.0, 140000.0, 1.8, 1.7]]])
        # Without override, both center (65 GWd/tHM) and rim (140 GWd/tHM) have HBS
        vol0, hbs0 = annulus_volumes(diameters, radial)
        gas0, prod0 = gas_inventory(diameters, radial)
        self.assertGreater(hbs0[0, 0], 0.3)
        self.assertEqual(hbs0[0, 1], 1.0)

        # With effective burnup below 20 GWd/tHM at the center, center HBS vanishes while rim & produced stay intact
        eff_bu = np.array([[10000.0, 140000.0]])
        vol1, hbs1 = annulus_volumes(diameters, radial, hbs_burnup_mwd=eff_bu)
        gas1, prod1 = gas_inventory(diameters, radial, hbs_burnup_mwd=eff_bu)
        counts1, pvol1 = pore_count(diameters, radial, 0.75, 0.05, hbs_burnup_mwd=eff_bu)
        vat1 = inventory_atomic_volume_a3(diameters, radial, 0.05, hbs_burnup_mwd=eff_bu)
        np.testing.assert_allclose(vol1, vol0)
        self.assertEqual(prod1, prod0)
        self.assertEqual(hbs1[0, 0], 0.0)
        self.assertEqual(gas1[0, 0], 0.0)
        self.assertEqual(counts1[0, 0], 0.0)
        self.assertEqual(pvol1[0, 0], 0.0)
        self.assertEqual(vat1[0, 0], 150.0)  # inactive cell keeps Noirot default
        self.assertEqual(gas1[0, 1], gas0[0, 1])

    def test_hbs_matrix_retention_reduces_pore_gas_and_raises_atomic_volume(self):
        diameters = np.array([7.8])
        radial = np.array([[[0.0, 60000.0, 0.8, 0.12], [1.0, 140000.0, 1.8, 1.00]]])
        gas0, prod0 = gas_inventory(diameters, radial)
        vat0 = inventory_atomic_volume_a3(diameters, radial, 0.10)

        gas1, prod1 = gas_inventory(diameters, radial, hbs_matrix_retention_umol_mm3=0.15)
        vat1 = inventory_atomic_volume_a3(diameters, radial, 0.10, hbs_matrix_retention_umol_mm3=0.15)

        self.assertEqual(prod1, prod0)
        # Node 0 has stored 0.12 <= 0.15 -> zero pore gas, inactive (keeps 150 Å³/atom default)
        self.assertEqual(gas1[0, 0], 0.0)
        self.assertEqual(vat1[0, 0], 150.0)
        # Node 1 has stored 1.00 -> 0.85 available -> gas scales by 0.85, V_at scales by 1/0.85
        np.testing.assert_allclose(gas1[0, 1], gas0[0, 1] * 0.85, rtol=1e-12)
        np.testing.assert_allclose(vat1[0, 1], vat0[0, 1] / 0.85, rtol=1e-12)
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            gas_inventory(diameters, radial, hbs_matrix_retention_umol_mm3=-0.01)

    def test_read_effective_burnup_power_history_and_auto_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            # Linear thermal model: TBA = 340 + 2*Q, TBI = 340 + 26*Q, TBM = 0.5*(TBI + TBA)
            # 2 slices x 3 radial nodes (r = 0, 0.5, 1.0); 2 assemblies across BOC/MOC/EOC
            specs = {
                "_c1": ("1,1", [(0.0, 28.0), (14000.0, 26.0), (26000.0, 22.0)]),
                "_c2": ("2,1", [(26000.0, 20.0), (38000.0, 16.0), (48000.0, 14.0)]),
            }
            rel_r = [0.0, 0.5, 1.0]
            rad_factor = [1.0, 1.05, 2.0]
            for s_idx, state in enumerate(("BOC", "MOC", "EOC")):
                fr_lines = ["FA_number Core_pos Ax_slice Ax_burnup POW TBI TBA TBM\n", "units\n"]
                fg_lines = ["FA_number Core_pos Ax_slice Rad_node Rel_rad Rad_burn Rad_gas_c Rad_gas_s\n", "units\n"]
                for fa, (pos, hist) in specs.items():
                    bu_ax, q_base = hist[s_idx]
                    for sl in (1, 2):
                        q_sl = q_base * (1.0 if sl == 1 else 0.85)
                        bu_sl = bu_ax * (1.0 if sl == 1 else 0.85)
                        tba = 340.0 + 2.0 * q_sl
                        tbi = 340.0 + 26.0 * q_sl
                        tbm = 0.5 * (tbi + tba)
                        fr_lines.append(
                            f"{fa} {pos} {sl} {bu_sl:.1f} {q_sl:.3f} {tbi:.2f} {tba:.2f} {tbm:.2f}\n"
                        )
                        for n_idx, (rr, rf) in enumerate(zip(rel_r, rad_factor), start=1):
                            fg_lines.append(
                                f"{fa} {pos} {sl} {n_idx} {rr:.3f} {bu_sl * rf:.1f} 1.0 1.0\n"
                            )
                (data_dir / STATE_FILE.format("FR_input", state)).write_text("".join(fr_lines))
                (data_dir / STATE_FILE.format("rad_FG", state)).write_text("".join(fg_lines))

            # Without .ph file: auto falls back to match; explicit power-history raises FileNotFoundError
            res_fallback = read_effective_burnup(data_dir, "_c2", temp_threshold_c=800.0, lineage="auto")
            self.assertEqual(res_fallback.lineage_mode, "match")
            with self.assertRaises(FileNotFoundError):
                read_effective_burnup(data_dir, "_c2", temp_threshold_c=800.0, lineage="power-history")

            # Write a 2-cycle .ph file for _c2 (C1 hot: Q=28->22 kW/m => TBI=1068->912 > 800 °C;
            # C2 cool: Q=16->14 kW/m => TBI=756->704 < 800 °C, with dt=0 inter-cycle handoff at t=12000)
            ph_dir = data_dir / "OperaHPC_LOCA_Input" / "PowerHistories" / "Axial_Resolution_22"
            ph_dir.mkdir(parents=True)
            ph_rows = [
                (0.0, 0.0, 0.0, 28.0, 23.8),
                (6000.0, 14000.0, 11900.0, 26.0, 22.1),
                (12000.0, 26000.0, 22100.0, 22.0, 18.7),
                (12000.0, 26000.0, 22100.0, 16.0, 13.6),
                (18000.0, 38000.0, 32300.0, 15.0, 12.75),
                (24000.0, 48000.0, 40800.0, 14.0, 11.9),
            ]
            ph_lines = [
                "Power history for FA: _c2  Core_pos: 2,1\n",
                "Time Burnup_01 Burnup_02 LHGR_01 LHGR_02 FNFlux_01 FNFlux_02\n",
                "[EFPH] [MWd/tM] [MWd/tM] [kW/m] [kW/m] [n/(cm**2 s)] [n/(cm**2 s)]\n",
            ]
            for t_h, b1, b2, q1, q2 in ph_rows:
                ph_lines.append(f"{t_h:.1f} {b1:.1f} {b2:.1f} {q1:.3f} {q2:.3f} 1e14 1e14\n")
            (ph_dir / "VVER_Temelin_18M_FA__c2.ph").write_text("".join(ph_lines))

            res_auto = read_effective_burnup(data_dir, "_c2", temp_threshold_c=800.0, lineage="auto")
            res_ph = read_effective_burnup(data_dir, "_c2", temp_threshold_c=800.0, lineage="power-history")
            res_inf = read_effective_burnup(data_dir, "_c2", temp_threshold_c=5000.0, lineage="power-history")

            self.assertEqual(res_auto.lineage_mode, "power-history")
            self.assertEqual(res_ph.lineage, ("_c2:C1", "_c2:C2"))
            self.assertEqual(len(res_ph.peak_cycle_temps_c), 2)
            np.testing.assert_allclose(res_auto.effective_burnup_mwd, res_ph.effective_burnup_mwd, atol=1e-12)
            # High threshold recovers exact EOC local burnup
            np.testing.assert_allclose(res_inf.effective_burnup_mwd, res_inf.local_burnup_mwd, atol=1e-9)
            # Rim (node 3) is 100% cold across both cycles
            np.testing.assert_allclose(res_ph.effective_burnup_mwd[:, 2], res_ph.local_burnup_mwd[:, 2], atol=1e-9)
            # Slice 1 center: entire C1 (26k) is > 800 °C and entire C2 (22k) is < 800 °C -> exactly 22,000 MWd/tHM
            np.testing.assert_allclose(res_ph.effective_burnup_mwd[0, 0], 22000.0, atol=50.0)


if __name__ == "__main__":
    unittest.main()
