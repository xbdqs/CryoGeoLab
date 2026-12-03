# v0.5.0 protocol

## Sources
- D001: https://doi.org/10.5281/zenodo.5592825
- D006: https://doi.org/10.5281/zenodo.15548604
- D007: https://doi.org/10.17632/mh76cs6krn.1
- D011: https://doi.org/10.5281/zenodo.19884399

## Benchmark rules
D006: use the five individual CSVs and Qinghai-Tibet spreadsheet, not their aggregate spreadsheet (duplicate risk). Third column is reported relative conductivity; exclude kr=1 anchors from training/scoring. Models anchored at zero undercooling, x=abs(T); no inferred freezing point. Fit nonnegative slope in log10 space. Interior odd-index holdout retaining endpoints; warm/cold tails ceil(20%). Series-level RMSE then median and mean across six series. Provenance of individual reference curves needs source-paper tracing; no independent validation of permeability or ice saturation. Absolute K units not harmonized.

D007: two explicitly named sheets, 50 positive readings at each of five temperature levels. Ignore ambiguous auxiliary sheets. Group mean and sample SD, no assumption of paired specimens. Four negative temperature means only: leave one temperature out, ordinary least squares with intercept, transforms constant/linear/log/sqrt. Preserve reported units; heat capacity type and phase-transition contribution need original-paper confirmation. No extrapolation to zero or thawed conditions. One soil, no independent cross-soil validation.

D011: preserve all six salt-soil blocks and five concentrations. Column labels treated as concentration labels, not converted to mass fraction. Exact repeated zero-salt controls flagged in summary; 26 distinct SFCCs, not 26 independent replicates. Source row and temperature used to match pore water and total water. Residual = capillary + adsorbed - total, no enforced closure. First five observations are a descriptive warm reference (not proof of all-liquid state); last observed point varies in temperature. README categorizes hydraulic conductivity sheets as calculated; exclude from observed-model validation. NMR spectra not quantitatively modeled in this version.

D001: reproduce v0.1 screening, monotone cumulative maximum of binned liquid contents, record adjustments. Monotone PCHIP over observed support, no extrapolation. Integrate latent capacity with quadrature across knots and compare with rho_w L delta theta. This is a mathematical closure test by construction, not an energy balance of a spatial solver or experimental calorimetry. D001 moisture uses dry-soil reference volume; do not interpret energy as per in-situ bulk volume absent conversion. Constant positive sensible capacity 2 MJ/m3/K is illustrative only and is not used for latent-only result.

## Constitutive interfaces
`thermal.py`: solid/liquid/ice/air phase volumes under fixed bulk volume, ice expansion mass conservation and rejection of overfilled pores; arithmetic, geometric, harmonic conductivity; volume-weighted sensible capacity; illustrative ice impedance kr_liquid*10^(-beta*Si); PCHIP enthalpy curve and derivative. SI inputs required. No calibration of mixing/impedance parameters. Coupled flow/heat PDE solver not implemented.

## Limits
No source-specific thermal metadata, no measured paired K–ice saturation data, no independent calorimetric data, no full TH model. Repository licenses and derivative redistribution need verification. Development results for internal use.
