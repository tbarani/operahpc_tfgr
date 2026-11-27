# operahpc_tfgr

Python estimate of transient fission gas release (tFGR) for one VVER‑1000 fuel rod
during a loss-of-coolant accident. It follows the standalone strategy in
`34bis_Barani_T73_PM2026_v1.pdf`, uses the rupture stress calibrated in
`D6.2`, and loads the trained neural network in `ROM_base/`.

## Calculation assumptions and output

- The HBS fraction is interpolated from slide 4, using local burnup as a proxy
  for effective burnup. The gas inventory uses midpoint-bounded annuli, 22 equal
  axial slices, and a solid cylindrical pellet. The share of local stored gas
  assigned to HBS is proportional to its volume fraction; GALILEE does not
  resolve how much stored gas is in HBS pores.
- The ROM uses each active annulus's pore radius and a uniform HBS porosity of
  0.05. Its radius training range is 0.60–0.90 µm; radii outside it are
  reported and left as extrapolations. The pure-xenon Van Brutzel–Castelier EOS uses a fixed atomic
  volume of 150 Å³/atom (the Noirot reference in the supplied EOS). It computes
  EOC pore pressure from GALILEE `TBA` and transient pore pressure from the
  RELAP outer temperature. GALILEE `PGAS` gives the pre-LOCA external pressure;
  RELAP gap pressure gives the external pressure during LOCA. The NN input is
  the **dimensionless**
  `(p_pore - p_gap) / (rupture_stress + p_gap)` from the elastic correction. 
  The default rupture stress is **275 MPa** from the NFIR-V
  annealing calibration. It is a local tensile stress, not a pore pressure.
  Use `--atomic-volume-a3` and `--rupture-stress-mpa` to vary these assumptions.
- The delivered checkpoint is `ROM_base/Neural_Network/Script_Neural_Network/assessment/modele_entraine_full.pth`.
  The simulator evaluates the continuous network without forced zero/full
  release cutoffs. Outside the training range it uses the network's unvalidated
  extrapolation. Each slice retains its peak released fraction and subtracts
  the ROM fraction evaluated at the GALILEE EOC state.

## Jernkvist HBS rupture comparison

`--compare-jernkvist` also works with `--pore-radius-profile`. It adds
`Jernkvist_tFGR_step`, `Jernkvist_FGR_cumulative`, and
`Jernkvist_FGR_of_rod_produced` to the same time series. The comparison
uses equation (22) of [Jernkvist (2019)](https://doi.org/10.1051/epjn/2019030)
(`epjn190024.pdf`), the paper's 21 MPa HBS ligament strength, and its
temperature-dependent capillary term. Both models use the same HBS cells,
gas inventory, pore pressure and gap confinement. The threshold model 
releases a cell's assigned HBS inventory on first
rupture; it is a comparison of HBS rupture laws rather than a simulation
of all FRAPCON/FRAPTRAN gas-release mechanisms.

At 0.75 µm radius and 5% HBS porosity, the critical pressure in slice 14
at the thermal peak is **454.64 MPa**, while the pore pressure is
**214.98 MPa**. No cell ruptures by the Jernkvist criterion. The continuous
ROM gives **0.00145% of rod-produced gas** in the same fixed-radius run.
