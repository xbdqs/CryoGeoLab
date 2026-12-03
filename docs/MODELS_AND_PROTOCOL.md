# Model definitions and benchmark protocol

Let x = -T > 0 K, where T is Celsius temperature relative to 0°C. The benchmark does not account for variable freezing-point depression. All parameters are nonnegative, scale and shape parameters positive. The forms are descriptive temperature-domain analogues rather than direct implementations of a full physical freezing model.

| Code | Formula | Parameter order |
|---|---|---|
| power_residual | a + b x^(-c) | a,b,c |
| exponential_residual | a + b exp(-c x) | a,b,c |
| hill_residual | a + b / (1+(x/t)^d) | a,b,t,d |
| vg_constrained | a + b (1+(x/t)^n)^(-(1-1/n)) | a,b,t,n (n>1) |
| brooks_corey | a + b min(1,(x/t)^(-d)) | a,b,t,d |
| weibull | a + b exp(-(x/t)^d) | a,b,t,d |
| kosugi_lognormal | a + b Φ(-ln(x/t)/d) | a,b,t,d |

Here a is a residual, b amplitude, t a temperature scale (K), Φ the standard-normal CDF. For exponential c has inverse-K units; for the power form x is the numerical value in K. No physical upper cap on D001 predictions is asserted; b is not measured total moisture. Power may diverge approaching zero and must not be used beyond the tested negative-temperature interval. The positive undercooling range of the selected data is 0.05–20 K.

Legacy model optimizer preserved; new models use scaled response (training maximum), bounded least-squares, four deterministic starts, maximum 150 evaluations per start; successful solution of least cost is used. Some fits may fail; all failures retained in the results. This criterion is not proof of identifiability or global optimality. Only complete-case curves enter common model comparisons, not an imputation. Fit parameters can be poorly identified when the temperature span is insufficient. Reference studies: Devoie et al. (2022) https://doi.org/10.5194/essd-14-3365-2022; Kurylyk et al. (2020), cold-region groundwater modeling guidelines https://doi.org/10.1002/wat2.1467; comparative frost heave SFCC study https://doi.org/10.1016/j.coldregions.2025.104498. These are contextual references, not a claim of exact reproduction of every published equation. A model comparison alone is not novel.

D001 inclusion criteria identical to v0.1.0: explicit lab and single branch; known conversion flag; nonnegative finite data in -20 to -0.05 °C, at least eight logarithmic bins and one decade of temperature coverage; exclude curves with >1 raw reported water content pending source review. Values >1 are not inherently errors on a dry-soil volume basis. Each bin uses median x/y; equally weighted within curves. Alternate interior bins held out; both endpoints remain in training. Source-balanced mean is the mean of author–year-specific median curve RMSEs. No source-based holdout has been performed. For experimental tail mode, hold out the first/last ceil(20% of bins), at least two bins; require five training bins. Default results use interior only.

D012: every temperature/saturation pair identified by headers is audited with exact spreadsheet column and row. A generic saturation header with fewer than 100 numeric pairs is a provisional reference candidate; dense and explicitly simulation-like columns are provisional model-like data. This is a heuristic, not verified measured/model provenance. Other sheets contain particle size/suction rather than temperature/saturation; these are outside this parser. D012 saturation in [0,1], selected temperature range and bin count used for exploratory fits; positive temperature and out-of-range values retained in audit. No D001/D012 pooled scores or independent external-validation claim. D012 public demo explicitly lacks full implementation; it is not used.

Data repositories: D001 https://doi.org/10.5281/zenodo.5592825; D012 https://doi.org/10.5281/zenodo.22205885. The local MD5s match the archive-page values (see provenance.csv); license labels were not available in retrieved page text, so public redistribution is not authorized by this audit. The manuscript/figure-level provenance for D012 requires further confirmation.
