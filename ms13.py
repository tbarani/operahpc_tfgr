"""Read the MS-13 GALILEE tables and RELAP5 plot for one EOC case."""

import csv
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np


AXIAL_SLICES = 22
RADIAL_NODES = 23
EOC_FILE = "VVER_Temelin_18M_Standard-clad_{}_LOCA_EOC_Ax22.dat"
STATE_FILE = "VVER_Temelin_18M_Standard-clad_{}_LOCA_{}_Ax22.dat"
POWER_HISTORY_FILE = "VVER_Temelin_18M_FA_{}.ph"
POWER_HISTORY_DIRS = (
    Path("OperaHPC_LOCA_Input") / "PowerHistories" / "Axial_Resolution_22",
    Path("PowerHistories") / "Axial_Resolution_22",
    Path("."),
)
GALILEE_STATES = ("BOC", "MOC", "EOC")
DEFAULT_HBS_TEMP_THRESHOLD_C = 800.0  # Effective-burnup temperature cutoff (°C).


def _safe_ratio(numerator, denominator, default):
    """Element-wise numerator / denominator, with default where denominator <= 0."""
    return np.where(denominator > 0, numerator / np.where(denominator > 0, denominator, 1.0), default)


@dataclass(frozen=True)
class EffectiveBurnup:
    """Multi-cycle effective burnup reconstructed from BOC/MOC/EOC GALILEE states."""

    effective_burnup_mwd: np.ndarray
    local_burnup_mwd: np.ndarray
    lineage: tuple[str, ...]
    lineage_mode: str
    temp_threshold_c: float
    cycle_cold_fractions: tuple[np.ndarray, ...]
    peak_cycle_temps_c: tuple[np.ndarray, ...]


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
    radial_rows = list(table_rows(radial_path))
    if assembly is None:
        if not radial_rows:
            raise ValueError(f"{radial_path}: no radial fuel data")
        assembly = max(radial_rows, key=lambda row: float(row["Rad_burn"]))["FA_number"]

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
    for row in radial_rows:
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


def radial_temperature_c(rel_radius, tbi_c, tba_c, tbm_c):
    """Reconstruct steady-state radial pellet temperature (°C) matching TBI, TBM, and TBA.

    Uses T(r) = TBA + (TBI - TBA) * (1 - (r/R)^p) with p = 2*alpha / (1 - alpha)
    and alpha = (TBM - TBA) / (TBI - TBA), which satisfies T(0) = TBI, T(R) = TBA,
    and area-average 2 * integral_0^1 r T(r) dr = TBM exactly.
    """
    rel_radius = np.asarray(rel_radius, dtype=float)
    tbi_c = np.asarray(tbi_c, dtype=float)
    tba_c = np.asarray(tba_c, dtype=float)
    tbm_c = np.asarray(tbm_c, dtype=float)
    if (
        rel_radius.ndim != 2
        or tbi_c.ndim != 1
        or tbi_c.shape != tba_c.shape
        or tbi_c.shape != tbm_c.shape
        or rel_radius.shape[0] != len(tbi_c)
        or not (np.all(np.isfinite(rel_radius)) and np.all(np.isfinite(tbi_c))
                and np.all(np.isfinite(tba_c)) and np.all(np.isfinite(tbm_c)))
        or np.any(rel_radius < 0) or np.any(rel_radius > 1)
    ):
        raise ValueError("invalid radial temperature inputs")
    delta_t = tbi_c - tba_c
    safe_dt = np.where(delta_t > 1e-9, delta_t, 1.0)
    alpha = np.clip((tbm_c - tba_c) / safe_dt, 0.05, 0.95)
    exponent = 2.0 * alpha / (1.0 - alpha)
    profile = tba_c[:, None] + delta_t[:, None] * (1.0 - np.power(rel_radius, exponent[:, None]))
    return np.where(delta_t[:, None] > 1e-9, profile, tba_c[:, None])


def integrate_cycle_effective_burnup(burnup_snapshots_mwd, temp_snapshots_c,
                                     temp_threshold_c=DEFAULT_HBS_TEMP_THRESHOLD_C):
    """Integrate burnup accumulated below temp_threshold_c across ordered cycle snapshots.

    Linearly interpolates T(r) across each consecutive burnup increment dbu = max(b1 - b0, 0),
    returning (effective_dbu_mwd, total_dbu_mwd).
    """
    if not np.isfinite(temp_threshold_c):
        raise ValueError("temperature threshold must be finite")
    if len(burnup_snapshots_mwd) < 2 or len(burnup_snapshots_mwd) != len(temp_snapshots_c):
        raise ValueError("expected at least two matching burnup and temperature snapshots")
    burnups = [np.asarray(b, dtype=float) for b in burnup_snapshots_mwd]
    temps = [np.asarray(t, dtype=float) for t in temp_snapshots_c]
    shape = burnups[0].shape
    if any(b.shape != shape or t.shape != shape for b, t in zip(burnups, temps)):
        raise ValueError("all burnup and temperature snapshots must have identical shapes")
    if any(not np.all(np.isfinite(b)) or not np.all(np.isfinite(t)) for b, t in zip(burnups, temps)):
        raise ValueError("burnup and temperature snapshots must be finite")

    effective = np.zeros(shape, dtype=float)
    total = np.zeros(shape, dtype=float)
    for (b0, t0), (b1, t1) in zip(zip(burnups[:-1], temps[:-1]), zip(burnups[1:], temps[1:])):
        dbu = np.maximum(b1 - b0, 0.0)
        t_min = np.minimum(t0, t1)
        t_max = np.maximum(t0, t1)
        span = np.maximum(t_max - t_min, 1e-12)
        cold_fraction = np.where(
            t_min >= temp_threshold_c,
            0.0,
            np.where(t_max <= temp_threshold_c, 1.0, (temp_threshold_c - t_min) / span),
        )
        effective += dbu * cold_fraction
        total += dbu
    return effective, total


def _read_galilee_state_all(data_dir, state):
    """Read FR_input and rad_FG tables for all assemblies in one GALILEE state."""
    fr_path = data_dir / STATE_FILE.format("FR_input", state)
    radial_path = data_dir / STATE_FILE.format("rad_FG", state)
    fr_rows = list(table_rows(fr_path))
    if not fr_rows:
        raise ValueError(f"{fr_path}: no fuel rod data")
    radial_rows = list(table_rows(radial_path))
    if not radial_rows:
        raise ValueError(f"{radial_path}: no radial fuel data")

    fr_by_fa = {}
    for row in fr_rows:
        fa = row["FA_number"]
        axial = int(row["Ax_slice"])
        slices = fr_by_fa.setdefault(fa, {})
        if axial in slices:
            raise ValueError(f"{fr_path}: duplicate slice {axial} for {fa}")
        slices[axial] = row

    rad_by_fa = {}
    for row in radial_rows:
        fa = row["FA_number"]
        axial = int(row["Ax_slice"])
        node = int(row["Rad_node"])
        if fa not in fr_by_fa or axial not in fr_by_fa[fa] or row["Core_pos"] != fr_by_fa[fa][axial]["Core_pos"]:
            raise ValueError(f"{radial_path}: no matching FR row for {fa}, slice {axial}")
        cells = rad_by_fa.setdefault(fa, {})
        key = (axial, node)
        if key in cells:
            raise ValueError(f"{radial_path}: duplicate radial node {key} for {fa}")
        cells[key] = (float(row["Rel_rad"]), float(row["Rad_burn"]))

    if set(fr_by_fa) != set(rad_by_fa):
        raise ValueError(f"{radial_path}: assembly set does not match {fr_path}")

    first_fa = sorted(fr_by_fa)[0]
    slice_ids = sorted(fr_by_fa[first_fa])
    node_ids = sorted({node for _, node in rad_by_fa[first_fa]})
    n_slices, n_nodes = len(slice_ids), len(node_ids)
    expected_cells = [(i, j) for i in slice_ids for j in node_ids]

    parsed = {}
    for fa in sorted(fr_by_fa):
        slices = fr_by_fa[fa]
        cells = rad_by_fa[fa]
        if sorted(slices) != slice_ids:
            raise ValueError(f"{fr_path}: inconsistent axial slices for {fa}")
        if set(cells) != set(expected_cells):
            raise ValueError(f"{radial_path}: inconsistent radial nodes for {fa}")
        tbi_c = np.array([float(slices[i]["TBI"]) for i in slice_ids], dtype=float)
        tba_c = np.array([float(slices[i]["TBA"]) for i in slice_ids], dtype=float)
        tbm_c = np.array([float(slices[i]["TBM"]) for i in slice_ids], dtype=float)
        ax_burnup = np.array([float(slices[i]["Ax_burnup"]) for i in slice_ids], dtype=float)
        pow_kw_m = np.array(
            [float(slices[i]["POW"]) if "POW" in slices[i] else np.nan for i in slice_ids],
            dtype=float,
        )
        rel_radius = np.array([cells[k][0] for k in expected_cells], dtype=float).reshape(n_slices, n_nodes)
        rad_burn = np.array([cells[k][1] for k in expected_cells], dtype=float).reshape(n_slices, n_nodes)
        parsed[fa] = {
            "ax_burnup": ax_burnup,
            "pow_kw_m": pow_kw_m,
            "tbi_c": tbi_c,
            "tba_c": tba_c,
            "tbm_c": tbm_c,
            "rel_radius": rel_radius,
            "rad_burn": rad_burn,
            "temp_rad_c": radial_temperature_c(rel_radius, tbi_c, tba_c, tbm_c),
        }
    return parsed


def find_power_history(data_dir, assembly):
    """Locate the MS-13 multi-cycle .ph power-history file for assembly under data_dir."""
    data_dir = Path(data_dir)
    filename = POWER_HISTORY_FILE.format(assembly)
    for rel_dir in POWER_HISTORY_DIRS:
        candidate = data_dir / rel_dir / filename
        if candidate.is_file():
            return candidate
    return None


def read_power_history(path):
    """Read an MS-13 multi-cycle .ph file -> (time_efph, burnup_mwd, lhgr_kw_m, fast_flux)."""
    path = Path(path)
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 5:
        raise ValueError(f"{path}: expected header and at least two power-history timesteps")
    columns = lines[1].split()
    bu_cols = [c for c in columns if c.startswith("Burnup_")]
    q_cols = [c for c in columns if c.startswith("LHGR_")]
    n_slices = len(bu_cols)
    if n_slices == 0 or len(q_cols) != n_slices or columns[0] != "Time":
        raise ValueError(f"{path}: unrecognized MS-13 power-history header")
    data = np.loadtxt(lines[3:], ndmin=2, dtype=float)
    if data.shape[0] < 2 or data.shape[1] < 1 + 2 * n_slices or not np.all(np.isfinite(data)):
        raise ValueError(f"{path}: invalid or non-finite power-history table")
    time_efph = data[:, 0]
    if np.any(np.diff(time_efph) < 0):
        raise ValueError(f"{path}: power-history times must be non-decreasing")
    burnup_mwd = data[:, 1 : 1 + n_slices]
    lhgr_kw_m = data[:, 1 + n_slices : 1 + 2 * n_slices]
    fast_flux = (
        data[:, 1 + 2 * n_slices : 1 + 3 * n_slices]
        if data.shape[1] >= 1 + 3 * n_slices
        else np.zeros_like(lhgr_kw_m)
    )
    return time_efph, burnup_mwd, lhgr_kw_m, fast_flux


def _effective_burnup_from_power_history(ph_path, assembly, states, temp_threshold_c):
    """Integrate Barani effective burnup along assembly's exact multi-cycle .ph history.

    Fits GALILEE's steady-state (Ax_burnup, POW, Ax_slice) -> (TBI, TBM, TBA)
    thermal response across all BOC/MOC/EOC assemblies and slices, evaluates
    radial T(r) at every .ph timestep, and integrates dbu below temp_threshold_c.
    """
    from scipy.interpolate import RBFInterpolator

    time_efph, bu_ph, q_ph, _ = read_power_history(ph_path)
    target_eoc = states["EOC"][assembly]
    rel_radius = target_eoc["rel_radius"]
    target_eoc_burnup = target_eoc["rad_burn"]
    n_slices, n_nodes = rel_radius.shape
    if bu_ph.shape[1] != n_slices:
        raise ValueError(
            f"{ph_path}: expected {n_slices} axial slices matching GALILEE tables, found {bu_ph.shape[1]}"
        )

    pts_bu, pts_q, pts_z, y_tbi, y_tbm, y_tba = [], [], [], [], [], []
    slice_idx = np.arange(1, n_slices + 1, dtype=float)
    for state in GALILEE_STATES:
        for fa_data in states[state].values():
            if not np.all(np.isfinite(fa_data["pow_kw_m"])):
                raise ValueError("GALILEE FR_input tables must contain finite POW values for power-history mode")
            pts_bu.append(fa_data["ax_burnup"])
            pts_q.append(fa_data["pow_kw_m"])
            pts_z.append(slice_idx)
            y_tbi.append(fa_data["tbi_c"])
            y_tbm.append(fa_data["tbm_c"])
            y_tba.append(fa_data["tba_c"])
    pts_bu = np.concatenate(pts_bu)
    pts_q = np.concatenate(pts_q)
    pts_z = np.concatenate(pts_z)
    y_tbi = np.concatenate(y_tbi)
    y_tbm = np.concatenate(y_tbm)
    y_tba = np.concatenate(y_tba)

    bu_scale = max(float(pts_bu.max()), 1.0)
    q_scale = max(float(pts_q.max()), 1.0)
    use_z = n_slices > 1
    if use_z:
        x_train = np.column_stack([pts_bu / bu_scale, pts_q / q_scale, pts_z / float(n_slices)])
    else:
        x_train = np.column_stack([pts_bu / bu_scale, pts_q / q_scale])

    f_tbi = RBFInterpolator(x_train, y_tbi, kernel="thin_plate_spline", smoothing=1e-4)
    f_tbm = RBFInterpolator(x_train, y_tbm, kernel="thin_plate_spline", smoothing=1e-4)
    f_tba = RBFInterpolator(x_train, y_tba, kernel="thin_plate_spline", smoothing=1e-4)

    n_steps = len(time_efph)
    if use_z:
        z_grid = np.broadcast_to(slice_idx[None, :], (n_steps, n_slices))
        x_query = np.column_stack([bu_ph.ravel() / bu_scale, q_ph.ravel() / q_scale, z_grid.ravel() / float(n_slices)])
    else:
        x_query = np.column_stack([bu_ph.ravel() / bu_scale, q_ph.ravel() / q_scale])

    tbi_ph = f_tbi(x_query).reshape(n_steps, n_slices)
    tbm_ph = f_tbm(x_query).reshape(n_steps, n_slices)
    tba_ph = f_tba(x_query).reshape(n_steps, n_slices)

    temp_rad = np.empty((n_steps, n_slices, n_nodes), dtype=float)
    for step in range(n_steps):
        temp_rad[step] = radial_temperature_c(rel_radius, tbi_ph[step], tba_ph[step], tbm_ph[step])

    # Split at zero-duration inter-cycle handoffs (dt == 0) so each cycle is integrated cleanly.
    splits = list(np.flatnonzero(np.diff(time_efph) == 0.0) + 1)
    bounds = [0] + splits + [n_steps]
    cycle_effs = []
    cycle_tots = []
    cycle_cold_fracs = []
    peak_temps = []
    lineage_labels = []
    for cyc_num, (start, stop) in enumerate(zip(bounds[:-1], bounds[1:]), start=1):
        if stop - start < 2:
            continue
        bu_snaps = [np.broadcast_to(bu_ph[s, :, None], (n_slices, n_nodes)) for s in range(start, stop)]
        t_snaps = [temp_rad[s] for s in range(start, stop)]
        eff, tot = integrate_cycle_effective_burnup(bu_snaps, t_snaps, temp_threshold_c=temp_threshold_c)
        cycle_effs.append(eff)
        cycle_tots.append(tot)
        cycle_cold_fracs.append(_safe_ratio(eff, tot, 1.0))
        peak_temps.append(np.max(temp_rad[start:stop], axis=0))
        lineage_labels.append(f"{assembly}:C{cyc_num}")

    total_eff = sum(cycle_effs)
    total_bu = sum(cycle_tots)
    cold_fraction = _safe_ratio(total_eff, total_bu, 1.0)
    effective_burnup = np.clip(target_eoc_burnup * cold_fraction, 0.0, target_eoc_burnup)
    return EffectiveBurnup(
        effective_burnup_mwd=effective_burnup,
        local_burnup_mwd=target_eoc_burnup,
        lineage=tuple(lineage_labels),
        lineage_mode="power-history",
        temp_threshold_c=float(temp_threshold_c),
        cycle_cold_fractions=tuple(cycle_cold_fracs),
        peak_cycle_temps_c=tuple(peak_temps),
    )


def read_effective_burnup(data_dir, assembly=None, *,
                          temp_threshold_c=DEFAULT_HBS_TEMP_THRESHOLD_C,
                          lineage="auto"):
    """Integrate Barani (2020) effective burnup below temp_threshold_c.

    Supported lineage modes:
      - 'auto': use the assembly's exact multi-cycle .ph power history when present
        under data_dir, otherwise fall back to equilibrium-core 'match'
      - 'power-history': integrate along the assembly's exact multi-cycle .ph file
        using GALILEE's (Ax_burnup, POW, Ax_slice) -> (TBI, TBM, TBA) thermal response
      - 'match': match each cycle's BOC axial burnup profile to the closest prior-cycle EOC
      - 'batch-avg': average radial burnup and temperature across all prior-cycle assemblies
      - 'hottest': use the prior-cycle assemblies with the highest peak centerline TBI
    """
    if lineage not in ("auto", "power-history", "match", "batch-avg", "hottest"):
        raise ValueError(f"unsupported effective-burnup lineage {lineage!r} "
                         "(expected 'auto', 'power-history', 'match', 'batch-avg', or 'hottest')")
    if not np.isfinite(temp_threshold_c):
        raise ValueError("temperature threshold must be finite")

    data_dir = Path(data_dir)
    states = {state: _read_galilee_state_all(data_dir, state) for state in GALILEE_STATES}
    assemblies = sorted(states["EOC"])
    if any(sorted(states[state]) != assemblies for state in GALILEE_STATES):
        raise ValueError(f"{data_dir}: BOC, MOC, and EOC GALILEE tables must contain the same assemblies")
    if assembly is None:
        assembly = max(assemblies, key=lambda fa: float(states["EOC"][fa]["rad_burn"].max()))
    elif assembly not in states["EOC"]:
        raise ValueError(f"{data_dir}: assembly {assembly!r} not found in GALILEE tables")

    ph_path = find_power_history(data_dir, assembly)
    if lineage == "power-history":
        if ph_path is None:
            raise FileNotFoundError(
                f"{data_dir}: power-history file {POWER_HISTORY_FILE.format(assembly)!r} not found"
            )
        return _effective_burnup_from_power_history(ph_path, assembly, states, temp_threshold_c)
    if lineage == "auto":
        if ph_path is not None:
            return _effective_burnup_from_power_history(ph_path, assembly, states, temp_threshold_c)
        lineage = "match"

    boc_mean = {fa: float(states["BOC"][fa]["ax_burnup"].mean()) for fa in assemblies}
    eoc_mean = {fa: float(states["EOC"][fa]["ax_burnup"].mean()) for fa in assemblies}
    cycle1 = [fa for fa in assemblies if boc_mean[fa] <= 500.0]
    non_c1 = [fa for fa in assemblies if fa not in cycle1]
    if cycle1:
        c1_eoc_max = max(eoc_mean[fa] for fa in cycle1)
        cycle2 = [fa for fa in non_c1 if boc_mean[fa] <= c1_eoc_max + 5000.0]
        cycle3 = [fa for fa in non_c1 if fa not in cycle2]
    else:
        cycle2, cycle3 = [], non_c1

    def single_cycle(fa):
        return (
            [states[s][fa]["rad_burn"] for s in GALILEE_STATES],
            [states[s][fa]["temp_rad_c"] for s in GALILEE_STATES],
            fa,
        )

    def batch_average(fa_list, label):
        burnups = [np.mean([states[s][fa]["rad_burn"] for fa in fa_list], axis=0) for s in GALILEE_STATES]
        temps = [np.mean([states[s][fa]["temp_rad_c"] for fa in fa_list], axis=0) for s in GALILEE_STATES]
        return burnups, temps, f"batch-avg {label}({len(fa_list)})"

    def closest_predecessor(target_fa, candidates):
        target_boc = states["BOC"][target_fa]["ax_burnup"]
        return min(
            candidates,
            key=lambda fa: (float(np.sqrt(np.mean((target_boc - states["EOC"][fa]["ax_burnup"]) ** 2))), fa),
        )

    def hottest_assembly(candidates):
        return max(
            candidates,
            key=lambda fa: (max(float(states[s][fa]["tbi_c"].max()) for s in GALILEE_STATES), fa),
        )

    if assembly in cycle1:
        cycle_specs = [single_cycle(assembly)]
    elif assembly in cycle2:
        if not cycle1:
            raise ValueError(f"{data_dir}: cannot reconstruct Cycle-1 history for {assembly} "
                             "(no fresh Cycle-1 assemblies found)")
        if lineage == "match":
            pred1 = single_cycle(closest_predecessor(assembly, cycle1))
        elif lineage == "batch-avg":
            pred1 = batch_average(cycle1, "C1")
        else:
            pred1 = single_cycle(hottest_assembly(cycle1))
        cycle_specs = [pred1, single_cycle(assembly)]
    else:
        if not cycle1 or not cycle2:
            raise ValueError(f"{data_dir}: cannot reconstruct 3-cycle history for {assembly} "
                             "(need Cycle-1 and Cycle-2 assemblies in BOC/MOC/EOC tables)")
        if lineage == "match":
            fa2 = closest_predecessor(assembly, cycle2)
            fa1 = closest_predecessor(fa2, cycle1)
            cycle_specs = [single_cycle(fa1), single_cycle(fa2), single_cycle(assembly)]
        elif lineage == "batch-avg":
            cycle_specs = [batch_average(cycle1, "C1"), batch_average(cycle2, "C2"), single_cycle(assembly)]
        else:
            cycle_specs = [
                single_cycle(hottest_assembly(cycle1)),
                single_cycle(hottest_assembly(cycle2)),
                single_cycle(assembly),
            ]

    cycle_effs = []
    cycle_tots = []
    cycle_cold_fracs = []
    peak_temps = []
    lineage_labels = []
    for burnups, temps, label in cycle_specs:
        eff, tot = integrate_cycle_effective_burnup(burnups, temps, temp_threshold_c=temp_threshold_c)
        cycle_effs.append(eff)
        cycle_tots.append(tot)
        cycle_cold_fracs.append(_safe_ratio(eff, tot, 1.0))
        peak_temps.append(np.maximum.reduce(temps))
        lineage_labels.append(label)

    # Keep the target assembly's final-cycle increment exact and scale prior cycles
    # to match the target assembly's exact BOC local burnup handoff.
    target_boc_burnup = states["BOC"][assembly]["rad_burn"]
    target_eoc_burnup = states["EOC"][assembly]["rad_burn"]
    if len(cycle_specs) == 1:
        boc_cold = np.where(states["BOC"][assembly]["temp_rad_c"] < temp_threshold_c, target_boc_burnup, 0.0)
        effective_burnup = boc_cold + cycle_effs[0]
    else:
        prior_eff = sum(cycle_effs[:-1])
        prior_tot = sum(cycle_tots[:-1])
        scale = _safe_ratio(target_boc_burnup, prior_tot, 0.0)
        effective_burnup = prior_eff * scale + cycle_effs[-1]

    effective_burnup = np.clip(effective_burnup, 0.0, target_eoc_burnup)
    return EffectiveBurnup(
        effective_burnup_mwd=effective_burnup,
        local_burnup_mwd=target_eoc_burnup,
        lineage=tuple(lineage_labels),
        lineage_mode=lineage,
        temp_threshold_c=float(temp_threshold_c),
        cycle_cold_fractions=tuple(cycle_cold_fracs),
        peak_cycle_temps_c=tuple(peak_temps),
    )


def _read_burnup_profile(path, column, label, burnup_gwd_thm, *, upper_bound=None):
    """Interpolate a burnup-indexed CSV profile without extrapolating."""
    burnup_gwd_thm = np.asarray(burnup_gwd_thm, dtype=float)
    with path.open(newline="") as file:
        rows = csv.DictReader(file)
        columns = ("burnup_GWd_tHM", column)
        if not set(columns).issubset(rows.fieldnames or ()):
            raise ValueError(f"{path}: expected CSV columns {', '.join(columns)}")
        try:
            profile = np.array([[float(row[col]) for col in columns] for row in rows], dtype=float)
        except (ValueError, TypeError) as error:
            raise ValueError(f"{path}:{rows.line_num}: invalid burnup or {label}") from error
    if len(profile) < 2 or not np.all(np.isfinite(profile)):
        raise ValueError(f"{path}: expected at least two finite burnup/{label} pairs")
    burnup, values = profile.T
    bound_msg = f"must lie in (0, {upper_bound:g})" if upper_bound is not None else "must be positive"
    values_ok = np.all(values > 0) and (upper_bound is None or np.all(values < upper_bound))
    if burnup[0] < 0 or np.any(np.diff(burnup) <= 0) or not values_ok:
        raise ValueError(f"{path}: burnup must increase and {label} {bound_msg}")
    if burnup_gwd_thm.size == 0:
        return np.array([], dtype=float)
    low, high = float(burnup_gwd_thm.min()), float(burnup_gwd_thm.max())
    if low < burnup[0] or high > burnup[-1]:
        raise ValueError(f"{path}: {label} profile must cover the active local burnup range "
                         f"{low:.3f}–{high:.3f} GWd/tHM (profile: {burnup[0]:g}–{burnup[-1]:g})")
    return np.interp(burnup_gwd_thm, burnup, values)


def read_pore_radii(path, burnup_gwd_thm):
    """Interpolate supplied pore radii at the requested local burnups."""
    return _read_burnup_profile(path, "pore_radius_um", "pore radius", burnup_gwd_thm)


def read_porosity_profile(path, burnup_gwd_thm):
    """Interpolate an HBS porosity profile at the requested local burnups."""
    return _read_burnup_profile(path, "hbs_porosity", "porosity", burnup_gwd_thm, upper_bound=1.0)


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
