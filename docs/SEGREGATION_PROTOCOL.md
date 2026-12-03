# v0.9.2 protocol: distributed segregated ice

## State and reference balances

Per unit reference bulk volume: matrix water W_m=L+I_p; segregated water-equivalent ice S; total W=W_m+S. All new runs start with S=0. S=G-M where G and M are nonnegative cumulative transfers. Physical opening volume V_s=(rho_w/rho_i)S, J=J_m+V_s. Matrix pore space/retention is unchanged from v091; bulk volume fractions include the separate ice compartment. Heat uses H=H_m+rho_w c_i S T, with zero-degree ice as reference. For each transport substep S is fixed, and fluxes use current distances, series thermal resistance, and a heuristic distributed hydraulic factor (J_m/J)^2. This is not an impermeable discrete lens interface.

After conservative implicit transport, compute growth using r=SP_eff max(dT/dz,0)^2 w(T) J, with SP_eff=SP0 exp(-load/sigma*), w(T)=6 x(1-x)/(Tw-Tc) inside Tc<T<Tw, zero outside, x=(T-Tc)/(Tw-Tc). For constant positive temperature gradient G and resolved band the integral of r over reference depth is SP_eff G. Chosen band [-1,-0.02] °C, stress scale 100 kPa; SP0 in [0,4e-10] m²/(s K) are hypothetical. Growth increment is limited to 25% of local mobile liquid above residual per trial step (numerical availability limiter, not a measured kinetic law). Melt increment S[1-exp(-k_m max(T,0)dt)], k_m=0.02/(s K); this permits transient warm segregated ice due to finite-rate melting. Locally solve for h,T at fixed total W,H following the transfer; no new boundary source or latent source is added. Reject if transfer passes the melting point in the wrong direction. Internal phase redistribution can change pore ice and trigger inherited net-pore-ice-loss collapse; this is not a calibrated mechanism for segregated ice structural collapse. Opening disappears reversibly when S melts. H balance excludes mechanical work and dissipation.

Step doubling controls W, total ice, T, strain, permanent compression, cumulative pore melt, S, cumulative segregated growth and melt and front position where defined. Fork histories are not committed for rejected trials. Boundary water and heat fluxes are from the transport substep; the local projection conserves both storage quantities. No independent nucleation or ice pressure criterion; no saturation or explicit lens discontinuities.

## Experiments

4 cm reference column, initial 2°C, initial water parameter 0.25 or 0.30, 30 min top -3°C then 60 min top +2°C, lower thermal boundary +2°C. Gravity disabled; initial uniform head; preloaded 25/50/100 kPa, constrained modulus 5 MPa. Open cases use initial head at lower boundary; closed cases zero flux. 20 or 40 cells; baseline/strict adaptive controls. D002 slope median from 118 eligible specimens; ice scale 0.2 remains hypothetical. SP=0 verifies recovery of inherited model at matched time control. Constant-gradient quadrature check is a verification of the distributed source integral only, not independent physical validation.

## Sources

- Konrad & Morgenstern, The segregation potential of a freezing soil: https://cir.nii.ac.jp/crid/1363670320221094272
- Field Frost Heave Prediction Related to Ice Segregation Processes During Soil Freezing: https://www.cambridge.org/core/journals/annals-of-glaciology/article/field-frost-heave-prediction-related-to-ice-segregation-processes-during-soil-freezing/E4AE2CF603A702684079E6B5DD72E01A
- Formation and growth of multiple, distinct ice lenses in frost heave: https://doi.org/10.1002/nag.3461

## External data candidates (not downloaded/validated in this release)

- MRI frost heave data: https://doi.org/10.5281/zenodo.15800551 (record lists temperature, water content profiles; confirm license and test conditions before use; page returned HTTP 429 on full fetch).
- Tabbiche 2026, Coupled heat and moisture transfer in sandy soils observed by Magnetic Resonance Imaging: effect of clay content on frost heave and thaw settlement: https://doi.org/10.57745/KQ9Q4N (search metadata lists Etalab Open License 2.0; full page fetch timed out).
- Wei and Zhou 2020, Data for: Ice lens induced interfacial hydraulic resistance in frost heave: https://doi.org/10.17632/wz53gyk9kf.1 (repository describes Figures 8–9 data; CC BY-NC 3.0, review before redistribution).
