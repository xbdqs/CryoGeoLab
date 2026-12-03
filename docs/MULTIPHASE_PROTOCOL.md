# v0.9.3 technical protocol

## Scope and conventions

Gauge pressure, compression-positive stress, tensile-positive strain, water-equivalent reference-volume storage. The existing unsaturated hydraulic/elastic closure remains unchanged. `pressure_diagnostics` calculates p_w = rho_w*g*h_l and p_i = rho_i*(p_w/rho_w - L*T_C/T_m) in cold coexisting-phase states. Given the inherited h_l = h + L*min(T_C,0)/(g*T_m), p_i reduces exactly to rho_i*g*h. The candidate volume-weighted effective stress assumes atmospheric gauge p_a=0, and the candidate lens margin uses p_i minus applied total stress minus hypothetical 10 kPa tensile strength. These outputs are diagnostics, not stresses fed back into the governing solver or a lens nucleation algorithm. Reference: Style et al., Phys Rev E 84, 041402 (2011), DOI 10.1103/PhysRevE.84.041402; generalized Clapeyron equation, see source article (URL https://www.cambridge.org/core/journals/journal-of-glaciology/article/generalized-clapeyron-equation-and-its-application-to-confined-ice-growth/615FED97733CEBEB3CBD2C160FF9B31B).

## Integrated fringe source

Within each segment between centers or physical boundaries, T is reconstructed linearly, with positive downward gradient G. Integral over the cell's physical segment of SP_eff G² w(T) dz equals SP_eff G [F(T_b)-F(T_a)], where F=3x²-2x³, x=clip((T-T_c)/(T_w-T_c),0,1), T_c=-1 C, T_w=-0.02 C. Sum the two half segments and divide by reference thickness to obtain the reference-volume rate. Any source in a warm-centered cell is assigned to the nearest cold-centered cell; if no cold center exists, that unresolved source is omitted. This is a numerical storage projection, not a physical lens location. The inherited local liquid availability cap remains. The analytical source benchmark excludes the projection and availability cap, and uses 3 offsets and 5 meshes in a prescribed linear field.

## Collapse and resistance

New segregated-ice collapse strain is c_s*(rho_w/rho_i)*cumulative_melted_lens_ref. c_s in [0,1] is a hypothetical collapse fraction; test c_s=0.5. The pore-ice collapse ledger remains independent. Trial phase transfer includes the new collapse state before conservative local mass/enthalpy inversion, and the total plastic strain is the sum of pore and lens contributions. The original adaptive controller separately compares cumulative lens melt and pore plastic differences. Resistance test adds R0*(mean actual-volume segregated-ice fraction) to the interior two-half-cell resistance in seconds, with R0=1e8 s an illustrative uncalibrated coefficient, and updates advected heat consistently. It is a distributed resistance, not a measured discrete interface law; no boundary resistance is added. Relevant experimental/theoretical reference: Zhou and Wei, DOI 10.1016/j.coldregions.2019.102964; data https://data.mendeley.com/datasets/wz53gyk9kf/1.

## Independent saturated cell

Initially saturated n0=0.45, mass per reference volume rho_w*n0. For prescribed ice mass fraction x, T<0, phase densities rho_j(p)=rho_j0*(1+p_j/K_j), K_w=2.2 GPa, K_i=8.8 GPa. Liquid and ice volumes are m*(1-x)/rho_w(p_w), m*x/rho_i(p_i). Solve scalar pressure root with GCC and volume closure V_w+V_i=n0+epsilon; rigid epsilon=0 or epsilon=(b*p_mix-delta_sigma)/M, b=1, p_mix volume weighted, M=5 or 50 MPa, delta_sigma=0. It prescribes phase fraction rather than computing equilibrium phase abundance, does not include a heat balance or pressure evolution, and is not integrated into the unsaturated solver. Flag negative absolute liquid pressure, absolute density-linearization increment >5%, strain >15%; flags delimit illustrative parameter domain, not physical validation. Linearized GCC itself assumes near-reference conditions. 36 cases include all flagged cases without clipping.

## Numerical experiments

4-cm column, 30 min freezing and 60 min thaw, top -3 then +2 C, bottom +2 C and fixed initial head. 50 kPa preload, 5 MPa modulus; SP=2e-10 m²/(s K); 20/40 cells. Matched midpoint and integrated runs, collapse and resistance ablations. Historical parameters retained. Compare direct mass/thermal enthalpy budget, ledger closure, history monotonicity, reference/actual geometry and stress closure. Mechanical work and dissipation remain absent. No claims of experimentally validated saturated freezing, fracture or grid convergence beyond tested levels.

## External data

Zenodo record https://zenodo.org/records/15800551, associated paper DOI 10.1139/cgj-2025-0137, lists four test series with frost heave, front, temperature and water profiles. Optional downloader lists 19 small CSVs with published MD5s; raw data not acquired in developer environment (DNS failure). No experimental calibration performed. Mendeley interface-resistance dataset not downloaded. Inspect raw units, load, geometry, and boundary history before calibration; do not fit and validate on the same test. No raw third-party files redistributed.
