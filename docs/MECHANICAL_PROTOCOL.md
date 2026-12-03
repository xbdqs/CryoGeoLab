# v0.9.0 numerical protocol

## State and equations

Downward physical coordinate z and reference coordinate X; J=dz/dX=1+e, positive e denotes extension. Fixed area, incompressible solid; n=(n0+e)/J. Storage per reference volume W_R=r0+(n0+e-r0) S(h), L_R=r0+(n0+e-r0) S(h_l), I_R=W_R-L_R. S is the vG effective saturation and h_l=h+BETA min(T,0). The residual water amount r0 is held fixed per reference volume. Only h<0 is admissible. Actual fractions are solid=(1-n0)/J, liquid=L_R/J, ice=(rho_w/rho_i) I_R/J, and remaining pore air. No clipping of physical overfill.

Uniform total stress increment sigma (compression positive), no body force increment: e= -sigma/M + b rho_w g (h-h0)/M + eta (rho_w/rho_i-1) I_R. The reference pressure proxy h0 is held per material cell. Solve this equation algebraically together with W_R, L_R and I_R. This is a reversible phenomenological law, not a phase-pressure effective stress theory. The default M=2 MPa, b=0.6, eta=0.5 are illustrative; not measured. No pressure dependence of eta, no plastic strain, no lens formation. Reference-geometry stress equilibrium and thermal storage are evaluated at each Newton iterate. The load case begins at its compressed equilibrium; initial water mass is not matched to unloaded case.

The mass and thermal enthalpy residuals are W_R-W_Rold-dt/dX*(q_left-q_right) and H_R-H_Rold-dt/dX*(f_left-f_right), respectively. H_R=J C T+rho_w L_f L_R. Relative-to-solid Darcy fluxes use current half-cell lengths J dX/2, harmonic resistance and gravitational gradient; optional porosity scaling of saturated K via Kozeny-Carman ratio. Conductive heat flux uses actual series thermal resistance. Liquid advective enthalpy follows v087. Mechanical work, pressure work, dissipation, gas transport and solid thermal expansion are absent. The rigid harmonic limit is tested against OpenColumn. Adaptive backward Euler retains two half steps and checks reference water/ice, temperature, strain and current-coordinate front position; no hard single-step front displacement limit.

## Experiments

4 cm reference column, initial 2 C; lower 2 C, top -3 C unless warm control. Initial head hydrostatic in reference geometry, based on .25 water at bottom. 30 min, 20/40 cells; closed, head-supplied, rigid, zero eigenstrain, preloaded 10 kPa, warm and no permeability feedback. The preloaded case is not exactly hydrostatic in current geometry. Report height change from each case's own initial height. For a bottom-fixed interpretation, positive height change corresponds to top uplift; reported displacement profiles are relative to the top. Separate closed zero-gravity freeze 30 min, thaw 60 min.

Terzaghi: independent fixed-geometry excess-pressure diffusion FV, 0.1 m single drainage, cv=1e-7 m2/s, 3600 s, 20–160 cells and 60–7.5 s, uniform initial pressure. Reference v040 average degree analytical series. Settlement assumes illustrative final 1% strain. Not a verification of fully coupled saturated mechanics.

D002: refit log load law excluding highest load for each of 369 archived quality-controlled eligible specimens. Extrapolation explicitly enabled only for held-out final pressure. Increment predicted between last training and test loads. D003 matched stage table is a non-independent corroboration subset, includes disagreements, not used to calibrate. No independent new sample validation. Thaw law is a callable interface, not added to mass/energy solver until a phase-history and irreversible-volume law is established.

Relevant external context: doi:10.1002/nag.3761 (multi-phase effective stress), doi:10.1016/j.coldregions.2013.08.003 (PCHeave). No claim of method novelty or direct calibration to either paper.
