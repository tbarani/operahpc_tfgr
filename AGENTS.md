# AGENTS.md

## Run and verify

- From the repo root, install with `python3 -m pip install -r requirements.txt`
  and run `tfgr.py` directly. The older CMake/CTest workflow is obsolete.
- `python3 -B -m unittest discover -s tests` uses synthetic inputs and needs no local
  datasets or checkpoint. Focus the comparator tests with `-k jernkvist`.
- Fixed-radius hot-pin comparison: `mkdir -p build && python3 -B tfgr.py build/eoc_592_fixed_jernkvist.csv --pore-radius-um 0.75 --compare-jernkvist`.
  Do not write that comparison to `build/eoc_592_jernkvist.csv`; the report's
  Jernkvist time series comes from `report/rerun_burnup_0592.py
  --fitted-pore-profiles --atomic-volume-from-inventory`. Default paths resolve
  from the current directory. Keep the MS-13 data in local `wwer/`; the NN
  checkpoint and `ROM_base/Delauney/interp1.pkl` are the only ROM artifacts
  intended for Git. Do not load untrusted pickles.
- Exactly one radius option is required. `--pore-radius-profile` reads
  `burnup_GWd_tHM,pore_radius_um` and interpolates at local EOC burnup. It
  rejects profiles that do not cover every active HBS cell. `--porosity-profile`
  does the same for `burnup_GWd_tHM,hbs_porosity` (default: fixed 0.05).
  `--atomic-volume-from-inventory` derives a per-annulus pore-gas atomic volume
  (each annulus's HBS gas in its own pore volume; default: 150 Å³/atom).
  By default, the NN ROM radius input is clamped to `[0.60, 0.90] µm` while
  physical radii are retained for Jernkvist capillarity and pore counts; pass
  `--unclamped-rom-radius` to evaluate raw off-grid NN extrapolation. Pass
  `--rom delaunay` (default `--delaunay ROM_base/Delauney/interp1.pkl`) to use
  3D Delaunay linear interpolation instead of the neural network. Pass
  `--effective-burnup` (opt-in in `tfgr.py`; default baseline in
  `report/rerun_burnup_0592.py`) to integrate Barani effective burnup below
  `--hbs-temp-threshold-c` (default `800` °C) from the 3-cycle equilibrium
  `BOC`/`MOC`/`EOC` GALILEE tables in `--data-dir`, using
  `--effective-burnup-lineage {auto,power-history,match,batch-avg,hottest}`.
  The default `auto` uses the selected assembly's `.ph` history if available,
  else the `match` proxy. Use `power-history` to require the `.ph` file.
- The fitted HBS pore profiles used in the report live in `build/pore_radius_profile.csv`
  (Spino shifted-power fit to nine average-radius points) and
  `build/porosity_profile.csv` (Hill fit to 46 Spino points, floor 0.05).
  These local profiles and the local report scripts are not included in Git.

## Input and model conventions

- `ms13.py` joins GALILEE EOC tables by assembly and slice; `tfgr.py` computes
  HBS inventory, pressure, and release. The default GALILEE assembly contains
  the radial node with the highest local EOC `Rad_burn` (`_00426` in the supplied data).
  `5tm.592` is still the default RELAP heat structure (059.2). The local
  `report/hot_pin_0592.md` documents this provisional pairing and its limitations.
- Use RELAP `time_s` from the break onward and the **second** temperature block
  (`05`, pellet outer surface, °C). Convert to K; gap pressure is exported in Pa.
  Initialize the EOS with GALILEE `TBA` and use `PGAS` for EOC confinement.
- Gap pressure is positive in compression. The ROM input is dimensionless
  `(p_pore - p_gap) / (sigma_R + p_gap)`. Evaluate the continuous network
  without clipping. Take the running maximum per radial cell, subtract its EOC
  fraction, then weight by HBS gas inventory.
- `--compare-jernkvist` appends the Eq. (22) HBS comparison (`epjn190024.pdf`);
  its 21 MPa ligament strength is distinct from the MMM's 275 MPa rupture stress.
  `--ref-csv` instead checks the MMM HBS-normalized fraction against reference
  columns 1 (seconds) and 5 (fraction), with strictly increasing reference times.

## Local report and slides

- Edit `presentation/hot_pin_0592.md`; its header gives the root-relative
  Pandoc/LuaLaTeX build command for `build/hot_pin_0592_slides.pdf`. The theme
  and logos come from `../operahpc-beamertemplate/`; figures are shared with
  `report/figures/` except for slide-specific figures in `presentation/`. Keep
  the report and presentation local. `python3 -B presentation/plot_radial_release.py`
  regenerates the slide 12 radial figure using the local fitted profiles and
  exact power history.
- State release fractions to **one decimal place** in the report and slides
  (1.7% of HBS gas, 0.6% of rod-produced gas for the local Spino-profile,
  800 °C power-history baseline) and give µmol totals to the nearest µmol; keep the
  exact values in `build/burnup_0592_summary.md`.
- Slide figures are height-limited by `height=...\textheight` in the Markdown;
  keep legends inside the axes (`constrained_layout` does not reserve space for
  legends placed outside) and rerender the affected pages after any edit.
