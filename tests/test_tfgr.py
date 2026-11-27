import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from ms13 import read_pore_radii, read_relap
from tfgr import (DEFAULT_RUPTURE_STRESS_MPA, jernkvist_critical_pressure_mpa, nn_release,
                  pore_pressure_mpa, simulate)


class TfgrTests(unittest.TestCase):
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
            release = nn_release(Path("unused"), pressure, 0.75)
        np.testing.assert_allclose(release, 1 / (1 + np.exp(-pressure)), rtol=1e-6)

    def test_calibrated_stress_sets_normalized_loading(self):
        with patch("tfgr.nn_release", side_effect=lambda _, p, r: p) as rom:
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
        with patch("tfgr.nn_release", side_effect=lambda _, p, r: p):
            _, _, step, hbs, _ = simulate(
                np.full((3, 1), 1005.96 + 273.15), np.array([[4.00423], [2.68726], [4.00423]]),
                np.array([1.0]), 20.0, Path("unused"), 150.0, 265.0,
                pore_radius_um=0.75,
            )
        increase = 0.7930502058785043 - 0.7842719300512586
        np.testing.assert_allclose(step, [0, increase, 0])
        np.testing.assert_allclose(hbs, [0, increase, increase])

    def test_preload_is_used_to_count_release_at_first_loca_sample(self):
        with patch("tfgr.nn_release", side_effect=lambda _, p, r: p):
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
        with patch("tfgr.nn_release", side_effect=lambda _, p, r: p) as rom:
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


if __name__ == "__main__":
    unittest.main()
