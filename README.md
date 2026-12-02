# operahpc_tfgr

Python estimate of transient fission gas release (tFGR) for one VVER‑1000 fuel rod
during a loss-of-coolant accident. It follows the standalone strategy in
`34bis_Barani_T73_PM2026_v1.pdf`, uses the rupture stress calibrated in
`D6.2`, and provides trained neural-network and Delaunay ROMs in `ROM_base/`.

## Installation and input data

From the repository root, install Python dependencies:

```sh
python3 -m pip install -r requirements.txt
python3 -B -m unittest discover -s tests
```

The tests use synthetic inputs and do not require MS-13 data. Actual simulations
require the private MS-13 dataset, which is **not included** in the repository.
Place its GALILEE tables and RELAP trace in `wwer/`, or specify `--data-dir`.
The default trace is `wwer/5tm.592`; select another with `--plot`. The EOC
`FR_input` and `rad_FG` tables are always required. Effective burnup also
requires the BOC/MOC/EOC tables and, for the exact power-history method, the
selected assembly's `.ph` file. Paths are relative to the current directory.

The repository includes both the NN checkpoint and the approximately 28 MB
`ROM_base/Delauney/interp1.pkl`. The latter is a Python pickle: only load
trusted files, since unpickling can execute code. A compatible SciPy
installation is needed to load it.

## Running a simulation

Exactly one pore-radius option is required. For a fixed 0.75 µm radius, with
the default NN ROM and an additional Jernkvist comparison:

```sh
mkdir -p build
python3 -B tfgr.py build/eoc_592_fixed_jernkvist.csv \
  --pore-radius-um 0.75 --compare-jernkvist
```

Use the Delaunay ROM instead by adding `--rom delaunay`; `--delaunay` can
override the included interpolator. For burnup-dependent geometry and
per-annulus pore-gas density, supply your own profiles:

```sh
python3 -B tfgr.py build/eoc_592_profiles.csv \
  --pore-radius-profile path/to/pore_radius.csv \
  --porosity-profile path/to/porosity.csv \
  --atomic-volume-from-inventory --effective-burnup \
  --effective-burnup-lineage power-history --compare-jernkvist
```

The radius CSV must have `burnup_GWd_tHM,pore_radius_um` columns; the
porosity CSV must have `burnup_GWd_tHM,hbs_porosity`. Both must cover all
active HBS cells. These profiles and the local report scripts are not included
in the repository. `--effective-burnup` is opt-in; its default lineage
`auto` uses the selected assembly's `.ph` history when available and otherwise
the equilibrium `match` proxy. Use `--effective-burnup-lineage power-history`
to require the `.ph` file. See `python3 -B tfgr.py --help` for all options.

The output CSV is a time series in seconds. `tFGR_step` and `FGR_cumulative`
are fractions of the assigned HBS gas; `FGR_of_rod_produced` is a fraction
of total rod-produced gas. With `--compare-jernkvist`, analogous Jernkvist
columns are appended. `--ref-csv` optionally compares the HBS-normalized
fraction to columns 1 and 5 of a reference CSV with increasing times.

## Calculation assumptions and output

- By default, the initial GALILEE assembly is the one containing the node with
  the highest local EOC `Rad_burn` in the `rad_FG` table, across all axial slices
  and radial nodes. Use `--assembly` to select a specific assembly. The RELAP5
  transient is chosen separately and still defaults to `5tm.592`.
- The HBS fraction is interpolated from slide 4 (using local EOC burnup when
  run without `--effective-burnup`). Pass `--effective-burnup` to integrate Barani effective burnup below
  `--hbs-temp-threshold-c` (default `800` °C) from the 3-cycle equilibrium
  `BOC`/`MOC`/`EOC` GALILEE tables in `--data-dir` (lineages `auto`,
  `power-history`, `match`, `batch-avg`, or `hottest`, reconstructing radial $T(r)$ from `TBI`, `TBM`,
  and `TBA`). The gas inventory uses midpoint-bounded annuli, 22 equal
  axial slices, and a solid cylindrical pellet. The share of local stored gas
  assigned to HBS is proportional to its volume fraction; GALILEE does not
  resolve how much stored gas is in HBS pores.
- The ROM uses each active annulus's pore radius and HBS porosity. Supply them
  with `--pore-radius-profile` / `--porosity-profile` CSVs interpolated at local
  burnup; without `--porosity-profile` a uniform 0.05 is used. The NN radius
  training range is 0.60–0.90 µm: by default the NN radius input is clamped to
  `[0.60, 0.90]` µm (while physical radii are retained for Jernkvist capillarity
  and pore counts); pass `--unclamped-rom-radius` to evaluate raw off-grid NN
  extrapolation as a sensitivity. `--atomic-volume-from-inventory` derives a
  **per-annulus** pore-gas atomic volume: each annulus's HBS gas
  ($V_{ij} h_{ij} c^{s}_{ij}$) is distributed into its own pore volume
  ($V_{ij} h_{ij} \phi_{ij}$, equivalently $V_{\mathrm{at}} = \phi_{ij} / (N_A c^{s}_{ij})$),
  instead of the default 150 Å³/atom Noirot reference. The pure-xenon Van Brutzel–Castelier EOS
  receives whichever atomic volume applies, constant during a transient. It
  computes EOC pore pressure from GALILEE `TBA` and transient pore pressure from
  the RELAP outer temperature. GALILEE `PGAS` gives the pre-LOCA external pressure;
  RELAP gap pressure gives the external pressure during LOCA. The NN input is
  the **dimensionless**
  `(p_pore - p_gap) / (rupture_stress + p_gap)` from the elastic correction.
  The default rupture stress is **275 MPa** from the NFIR-V
  annealing calibration. It is a local tensile stress, not a pore pressure.
  Use `--atomic-volume-a3` and `--rupture-stress-mpa` to vary these assumptions.
- The delivered NN checkpoint is `ROM_base/Neural_Network/Script_Neural_Network/assessment/modele_entraine_full.pth`.
  Pass `--rom delaunay` (default `--delaunay ROM_base/Delauney/interp1.pkl`)
  to evaluate FGR with the alternative 3D Delaunay linear interpolator
  (`LinearNDInterpolator`, 85,156 vertices spanning `0.60–0.90 µm × 0.05–0.20`).
  Inside the convex hull it interpolates linearly; outside the `p*` hull it
  maps continuously to `0.0` (below onset) and `1.0` (above full rupture),
  clamping `(r, phi)` to the triangulation bounds. Each active annulus retains
  its peak released fraction and subtracts the ROM fraction evaluated at the
  GALILEE EOC state.

## Jernkvist HBS rupture comparison

`--compare-jernkvist` also works with `--pore-radius-profile`. It adds
`Jernkvist_tFGR_step`, `Jernkvist_FGR_cumulative`, and
`Jernkvist_FGR_of_rod_produced` to the same time series. The comparison
uses equation (22) of [Jernkvist (2019)](https://doi.org/10.1051/epjn/2019030)
(`epjn190024.pdf`), the paper's 21 MPa HBS ligament strength, and its
temperature-dependent capillary term. Both models use the same HBS cells,
gas inventory, pore pressure and gap confinement, with physical pore radii
retained in the Jernkvist capillary term. The threshold model
releases a cell's assigned HBS inventory on first
rupture; it is a comparison of HBS rupture laws rather than a simulation
of all FRAPCON/FRAPTRAN gas-release mechanisms.

`--hbs-matrix-retention` optionally subtracts a specified gas concentration
in µmol/mm³ from the local stored-gas concentration before filling HBS pores;
its default is zero. Simulation results depend on the chosen geometry profiles,
thermal history, lineage, and inventory assumptions; do not compare runs
without recording those inputs.
