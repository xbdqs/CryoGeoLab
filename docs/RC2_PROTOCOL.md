# RC2: geometry, directed mobility and reproducible sweeps

## Scope
The five RC1 engines are retained. All engineering examples in RC2 are synthetic. A polygon is a *material assignment* inside a fully occupied rectangular domain, not a free slope, air region or cut-cell domain. Coordinates are metres; z increases upward. Later zones override earlier ones at cell centres. Simple polygons are validated; edge centres are included. Area diagnostics use the shoelace area versus assigned cell area. No subcell material averaging is claimed.

## Directional crack transport prototype
For each broken central bond with unit direction n=(nx,nz), the tangential projection contributes nz^2 to the x mobility index and nx^2 to the z index. The nodal sums are divided by the original degree, then averaged over the four corner nodes of each control volume. For the unnotched bridge network, Dx+Dz=D, the original scalar damage. The default scalar multiplier exp(gain D) is unchanged; the optional directional multiplier is (exp(2 gain Dx), exp(2 gain Dz)). The factor 2 is an illustrative normalization so isotropically distributed broken orientations recover the scalar multiplier. The frozen and thawed water equations retain their prior conservation structure. The new factors affect the following accepted step. Damage and its directional components are rolled back on a failed step. This is a diagonal, grid-aligned permeability proxy; no off-diagonal tensor, aperture measurement, cubic law, fracture energy calibration or crack-traction feedback is implied.

## Factorial sweep
Axes JSON specifies existing numeric paths as arrays of keys/indices and their values; every configuration is validated before executing any case. Limit 128 combinations, deterministic Cartesian product order; output directory must not exist. Each case retains its project, fields, metrics, ledger and summary. Run failures are recorded in sweep_results.csv. `--workers` uses independent processes. Only matched case comparisons justify sensitivity statements. End-stage snapshots are not maxima over all time steps.

## Quality gates
- Retain all historic unit tests, add polygon validity/area, orientation partition, sweep validation, small-run plotting checks.
- Run four matching inclined-layer THMD scenarios: scalar, directional, passive and no fracture.
- Six full-factorial TH scenarios varying ks and weak-layer x mobility; report each combination, not a calibrated parameter fit.
- Independently integrate water and heat storage snapshots and sum boundary ledgers for all ten engineering/sweep cases (30 saved snapshots). Audit limits 1e-9 m2 water and 0.02 J/m heat. No claim of mechanical total energy conservation.
- GUI geometry preview and spatial snapshot selector, tested under a Linux virtual display for startup and preview. Interactive full workflow and Windows/macOS GUI remain unverified.
- GitHub Actions workflow supplied, but not pushed or remotely executed. Cross-platform support remains provisional.

## Remaining science
True topographic free boundaries, heterogeneous retention and phase laws, aperture and tensor closure, fully coupled fracture mechanics, realistic roadbed/landslide field data, parameter calibration, fixed-horizon fracture convergence and validated engineering prediction remain open. The original INTERFROST and MRI branches and evidence are preserved. RC2 is a research candidate, not a production engineering certification.
