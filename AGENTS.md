# AGENTS.md

## Run and verify

- From the repo root, install with `python3 -m pip install -r requirements.txt`
  and run `tfgr.py` directly. The older CMake/CTest workflow is obsolete.
- `python3 -B -m unittest discover -s tests` uses synthetic inputs and needs no local
  datasets or checkpoint. Focus the comparator tests with `-k jernkvist`.
- Fixed-radius hot-pin comparison: `mkdir -p build && python3 -B tfgr.py build/eoc_592_jernkvist.csv --pore-radius-um 0.75 --compare-jernkvist`.
  Default paths resolve from the current directory. Keep the MS-13 data in
  local `wwer/`; only the checkpoint used by `tfgr.py` belongs in Git from `ROM_base/`.
- Exactly one radius option is required. `--pore-radius-profile` reads
  `burnup_GWd_tHM,pore_radius_um` and interpolates at local EOC burnup. It
  rejects profiles that do not cover every active HBS cell.

## Input and model conventions

- `ms13.py` joins GALILEE EOC tables by assembly and slice; `tfgr.py` computes
  HBS inventory, pressure, and release. `5tm.592` is RELAP heat structure 059.2;
  `_00554` is a provisional GALILEE pairing based on peak EOC local power.
  See the local `report/hot_pin_0592.md` for the MS-13 §3/§5 mapping and assumptions.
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
  `report/figures/` except for the slide 7 variant in `presentation/`. Keep
  the report and presentation local.
