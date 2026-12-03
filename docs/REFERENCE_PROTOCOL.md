# v0.8.4 protocol

## Local stationary reference

Depth positive downward. Use the v0.8.3 SmoothSoil constitutive relation. Given endpoint liquid pressure heads p0,p1, temperature T0,T1, spacing L and gravity switch g, solve dp/dz=g-q/K(p,T(z)), with T linearly prescribed and constant unknown q. The physical-coordinate SciPy solve_bvp solver uses scaled head and flux. A tiny conductivity floor (1e-100 m/s) is a numerical safeguard in the ODE; it is not intended to modify the physical law. Two tolerances (1e-6,1e-8) are checked: relative flux agreement <1e-3 and mid-head difference <1e-3 m. The reference is a numerical local closure only. Four isothermal zero-gravity cases have independent adaptive quadrature references. Twelve controlled cases and 26 deterministically selected faces (13 from each archived 320-cell final profile, including peak and near-zero locations) are attempted. Keep failures. Archive data are model outputs, not observations. The archived face methods are evaluated at 24-point quadrature, including states produced originally at order 12. Relative errors for very small flux must be interpreted alongside absolute flux.

## Manufactured solutions

Smooth unfrozen and frozen profiles h=-1.2+0.12 sin(k z)cos(omega t), T=Tbase+0.012 cos(k z)sin(omega t+0.3), k=2pi/0.3, omega=2pi/7200, Tbase=0.5 or -0.055 C. Source densities are W_t+q_z and H_t+F_z, computed with analytical storage derivatives and exact continuous flux at cell boundaries plus 8-point quadrature of temporal storage rates. Boundary fluxes are prescribed from the exact solution. Production Kirchhoff 24-point flux with backward Euler is retained. Compare center values at 1800 s; jointly refine (20,120),(40,60),(80,30), and independently change dt at n=40. No freezing-point crossing, no saturation crossing; sources are artificial. This is not a physical validation. Coupled accuracy includes space/time/source quadrature and cell-average vs center-value effects.

## Archived Jacobian and sensitivity

Use final 80/160/320 cell states from the uploaded split-path and Kirchhoff adaptive 450 s order-12 baseline. Compute dtheta_liquid/dW at fixed T via analytic retention derivative. The scaled residual Jacobian uses the production arcsinh(h), T variables and scaling (0.1 for water, capacity for energy), dt=450 s and centered finite difference with the production 3-color local stencil. Old-state constants do not alter the derivative. Report singular values and 2-norm condition number, not a failure-time Jacobian. A linearized cell drift/diffusion proxy Pe=dz*abs(d log K/dh*(g-dh_l/dz)) is calculated at fixed T profile; this is not a full coupled stability criterion. Grid-dependent scaling affects condition numbers.

## Replay and tolerance

320 cells, split-path 24-point quadrature, 0.3 m, 48 h, top -3 C and bottom 2 C, sealed water boundaries, initial T=2 C, W=0.25. Record successful accepted substeps from development adaptive nominal dt=450 s; replay exactly without automatic fallback. Checkpoints at 1,6,12,24,48 h. Perturb only first initial pressure head by 1e-12 m. On failure retain completed checkpoints and elapsed time, not a fabricated 48h profile. Six-hour prefix tolerance tests use 1e-10,1e-9,1e-8 and both perturbation conditions. Changing acceptance tolerance changes the numerical problem-solving path; short-run success is not proof of full-time convergence. Preserve defaults. The user's RUN script replays bundled schedule and compares against bundled baseline, not against a newly generated local schedule.

## External benchmark status

INTERFROST T1/TH1 are 1D thermal/constant-advection benchmarks, not a full 2D thermo-hydraulic verification. TH2/TH3 require 2D configurations. See https://wiki.lsce.ipsl.fr/interfrost/interfrost/doku.php?id=test_cases:all and Grenier et al. 2018, Advances in Water Resources, 114, 196–218. These official cases were not run in this release. Dynamic thermal properties and independent transient global solver are deferred.
