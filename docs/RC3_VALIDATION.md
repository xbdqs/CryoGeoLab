# RC3 observational validation protocol

## Data and provenance

Only previously archived standardized observations are used: `results/v060/monthly_observations.csv` (D008 Tibet-Obs upscaled regional products; D009 Alaska; D010 Canada), and `results/v0931/test4_paired.csv` (D012, Tabbiche et al., doi:10.1139/cgj-2025-0137, Zenodo 15800551). Source checksums are in `benchmarks/input_hashes.json`; see `FIELD_PROTOCOL.md` and `cryogeolab/mri_analysis.py` for screening and provenance. The RC3 summary records SHA-256 of the two actual inputs. No fresh acquisition or raw observations rereading was performed; the standardized observational inputs are obtained separately.

## Field experiment

Use accepted finite temperature observations only. Choose the last available block of three complete consecutive calendar years for each adjacent depth pair using coverage alone; no skill-based selection. Use first two years for training and third year for evaluation. One pair contributes one 12-month test period. All models use identical targets. The deep test series is never used for fitting. The lag model initializes training with the first deep observation and initializes the test from the final training deep observation. Monthly mean temperatures are treated as samples on an equal monthly grid; this is not a physically resolved daily heat equation or a forecast without future shallow temperatures. Model forms:

- Climatology: training mean per calendar month of deep temperature.
- Shallow offset: current shallow temperature plus mean training deep-minus-shallow offset.
- Annual harmonic transfer: pooled complex annual gain from the two complete training years with fixed ridge denominator addition 1 degC^2. Add training mean offset to test shallow annual mean; test shallow full annual harmonic supplies forcing. This method uses the full year of shallow observations, including months later than a particular predicted month, so is a retrospective reconstruction comparator rather than causal prediction.
- Lag transfer: y(t)=a*y(t-1)+(1-a)*(x(t)+b), a=exp(-1/tau); tau chosen from 64 logarithmically spaced values between 0.25 and 24 months; b analytical least squares on recursive training simulation. Evaluation uses only current and previous shallow samples and previous predicted deep state after initialization. Tau is effective response time, not calibrated thermal diffusivity.

Calculate RMSE per depth pair; average within each site/region, then equally across sites/regions. Paired site bootstrap (2000 replicates, seed 20261126; not calculated for <10 site/region records). Station records may not be spatially independent or represent unique physical boreholes; bootstrap intervals are descriptive, not spatially corrected confidence intervals. D008 includes one eligible regional record, not a point station. No assertion all records are underlain by permafrost. Availability may create selection bias; the test is chronological, not held-out-site spatial prediction.

## MRI experiment

Test 4 standardized paired temperature and MRI-derived liquid water at elevations 0, 20, 40, 60, 80, 100 mm. For each held-out elevation, fit the model on other five elevations at 35–600 min only. Predict at the held-out elevation for 605–1700 min. Initial measured baseline is median water content over 5–30 min at each elevation, including the held-out elevation; measured temperature at target times is supplied. Models: theta=baseline*[r+(1-r)*exp(-max(-T,0)/s)] and an additional factor exp(-max(t-30,0)/tau) within the exponential term. Least-squares bounds as in source. Same target rows in both models. This is a within-experiment conditional reconstruction with a joint time/elevation holdout, not a fully blind sample, new independent experiment, mechanistic ice segregation law, or prediction beyond the stable-boundary period. Parameter values near bounds and remaining error must be reported; measured water decline alone does not identify mechanism. No calibration of full THMD solver.

## Reproducibility and limitations

Four additional tests verify constant equilibrium, synthetic lag parameter recovery and invariance of predictions under perturbation of test target values in both analyses. The full regression suite is run with `python -m unittest discover -s tests -v` from the source checkout. Existing synthetic engineering and international benchmark limitations remain. Independent field displacement and coupled laboratory validation remain outstanding. Cross-platform results are reported by the repository CI workflow. Figures and CSVs are derived; no raw observation archive is bundled.
