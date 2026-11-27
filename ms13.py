"""Read the MS-13 GALILEE tables and RELAP5 plot for one EOC case."""

import csv
import re

import numpy as np


AXIAL_SLICES = 22
RADIAL_NODES = 23
EOC_FILE = "VVER_Temelin_18M_Standard-clad_{}_LOCA_EOC_Ax22.dat"


def table_rows(path):
    with path.open() as file:
        columns = next(file, "").split()
        next(file, "")  # Units
        for line_number, line in enumerate(file, start=3):
            values = line.split()
            if not values:
                continue
            if len(values) != len(columns):
                raise ValueError(f"{path}:{line_number}: wrong number of columns")
            yield dict(zip(columns, values))


def read_galilee(data_dir, assembly=None):
    """Return the ID, diameters (mm), radial data, TBA (K), and PGAS (MPa)."""
    fr_path = data_dir / EOC_FILE.format("FR_input")
    radial_path = data_dir / EOC_FILE.format("rad_FG")
    fr_rows = list(table_rows(fr_path))
    if not fr_rows:
        raise ValueError(f"{fr_path}: no fuel rod data")
    if assembly is None:
        # MS-13 §3.3 selects each GALILEE rod by its peak local LHGR.
        assembly = max(fr_rows, key=lambda row: float(row["POW"]))["FA_number"]

    slices = {}
    for row in fr_rows:
        if row["FA_number"] == assembly:
            axial = int(row["Ax_slice"])
            if axial in slices:
                raise ValueError(f"{fr_path}: duplicate slice {axial} for {assembly}")
            slices[axial] = row
    expected_slices = range(1, AXIAL_SLICES + 1)
    if set(slices) != set(expected_slices):
        raise ValueError(f"{fr_path}: expected 22 slices for {assembly}")
    diameters = np.array([float(slices[i]["DBA"]) for i in expected_slices])
    tba_k = np.array([float(slices[i]["TBA"]) for i in expected_slices]) + 273.15
    pgas_mpa = np.array([float(slices[i]["PGAS"]) for i in expected_slices])

    cells = {}
    for row in table_rows(radial_path):
        if row["FA_number"] != assembly:
            continue
        axial = int(row["Ax_slice"])
        key = (axial, int(row["Rad_node"]))
        if axial not in slices or row["Core_pos"] != slices[axial]["Core_pos"]:
            raise ValueError(f"{radial_path}: no matching FR row for {assembly}, slice {axial}")
        if key in cells:
            raise ValueError(f"{radial_path}: duplicate radial node {key} for {assembly}")
        cells[key] = [float(row[col]) for col in ("Rel_rad", "Rad_burn", "Rad_gas_c", "Rad_gas_s")]
    expected_nodes = range(1, RADIAL_NODES + 1)
    expected_cells = [(i, j) for i in expected_slices for j in expected_nodes]
    if set(cells) != set(expected_cells):
        raise ValueError(f"{radial_path}: expected 23 radial nodes per slice for {assembly}")
    radial = np.array([cells[key] for key in expected_cells]).reshape(AXIAL_SLICES, RADIAL_NODES, 4)
    return assembly, diameters, radial, tba_k, pgas_mpa


def read_pore_radii(path, burnup_gwd_thm):
    """Interpolate supplied pore radii at the requested local burnups."""
    with path.open(newline="") as file:
        rows = csv.DictReader(file)
        columns = ("burnup_GWd_tHM", "pore_radius_um")
        if not set(columns).issubset(rows.fieldnames or ()):
            raise ValueError(f"{path}: expected CSV columns {', '.join(columns)}")
        try:
            profile = np.array([[float(row[col]) for col in columns] for row in rows])
        except (ValueError, TypeError) as error:
            raise ValueError(f"{path}:{rows.line_num}: invalid burnup or pore radius") from error
    if len(profile) < 2 or not np.all(np.isfinite(profile)):
        raise ValueError(f"{path}: expected at least two finite burnup/radius pairs")
    burnup, radius = profile.T
    if burnup[0] < 0 or np.any(np.diff(burnup) <= 0) or np.any(radius <= 0):
        raise ValueError(f"{path}: burnup must increase and pore radii must be positive")
    low, high = burnup_gwd_thm.min(), burnup_gwd_thm.max()
    if low < burnup[0] or high > burnup[-1]:
        raise ValueError(f"{path}: radius profile must cover the active local burnup range "
                         f"{low:.3f}–{high:.3f} GWd/tHM (profile: {burnup[0]:g}–{burnup[-1]:g})")
    return np.interp(burnup_gwd_thm, burnup, radius)


def read_relap(path):
    """Return the heat structure ID and post-break time, outer temperature and gap pressure."""
    with path.open() as file:
        headers = [re.findall(r'"([^"]*)"', next(file, "")) for _ in range(4)]
        if any(len(row) != 70 for row in headers) or headers[2][1].strip() != "time_s":
            raise ValueError(f"{path}: expected four RELAP header rows with 70 columns")
        ids = [field.strip() for field in headers[1]]
        # Suffix 01 is the pellet centre; suffix 05 is the pellet outer surface.
        structure = ids[25][:-5]
        if not structure.isdigit():
            raise ValueError(f"{path}: invalid heat structure ID")
        nodes = [f"{structure}{i:03d}" for i in range(1, AXIAL_SLICES + 1)]
        if ids[25:47] != [node + "05" for node in nodes] or ids[48:70] != nodes:
            raise ValueError(f"{path}: outer temperature and gap pressure IDs do not align")
        data = np.loadtxt(file, ndmin=2)

    if data.shape[1] != 70 or not np.all(np.isfinite(data)):
        raise ValueError(f"{path}: expected 70 finite values per RELAP data row")
    data = data[data[:, 1] >= 0]  # Ignore the pre-break stabilization run.
    time = data[:, 1]
    if len(time) < 2 or time[0] != 0 or np.any(np.diff(time) <= 0):
        raise ValueError(f"{path}: expected increasing transient times starting at 0 s")
    # both temperature blocks are in °C, pressure is in Pa.
    return structure.zfill(4), time, data[:, 25:47] + 273.15, data[:, 48:70] / 1e6
