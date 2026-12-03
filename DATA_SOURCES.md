# Data sources

The public distribution includes synthetic JSON examples and one attributed thaw-settlement regression fixture. The remaining observations are obtained separately. The links below identify source datasets; consult the corresponding protocols for screening, units and limitations. A software license does not apply to third-party data.

| ID | Source record | Protocol |
| --- | --- | --- |
| D001 | https://doi.org/10.5281/zenodo.5592825 | [Freezing curves](docs/MODELS_AND_PROTOCOL.md) |
| D002 | https://doi.org/10.5281/zenodo.15192404 (v1.2.1) | [Settlement](docs/SETTLEMENT_PROTOCOL.md) |
| D003 | https://doi.org/10.5683/SP3/JMLW58 | [Settlement](docs/SETTLEMENT_PROTOCOL.md) |
| D006 | https://doi.org/10.5281/zenodo.15548604 | [Transport](docs/TRANSPORT_PROTOCOL.md) |
| D007 | https://doi.org/10.17632/mh76cs6krn.1 | [Transport](docs/TRANSPORT_PROTOCOL.md) |
| D008 | https://doi.org/10.4121/20141567.v1 | [Field](docs/FIELD_PROTOCOL.md) |
| D009 | https://doi.org/10.18739/A2KG55 (PF-AK v0.1) | [Field](docs/FIELD_PROTOCOL.md) |
| D010 | https://doi.org/10.5281/zenodo.18022925 (v0.9.0) | [Field](docs/FIELD_PROTOCOL.md) |
| D011 | https://doi.org/10.5281/zenodo.19884399 | [Transport](docs/TRANSPORT_PROTOCOL.md) |
| D012 (freezing curves) | https://doi.org/10.5281/zenodo.22205885 | [Freezing curves](docs/MODELS_AND_PROTOCOL.md) |
| D012 (MRI) | https://doi.org/10.5281/zenodo.15800551; paper https://doi.org/10.1139/cgj-2025-0137 | [MRI](docs/MRI_OBSERVATION_PROTOCOL.md) |

The original development workflows reused the identifier D012 for two distinct datasets. Use the DOI, not the identifier alone, to distinguish them. Other legacy workflows retain their original source conventions.

## Field and MRI diagnostics

Download the respective source archives and arrange the field inputs in a local directory:

```text
raw/
  D008_TibetObs/<Tibet-Obs archive>.zip
  D009_AlaskaPermafrost/<PF-AK archive>.zip
  D010_CanadaGroundTemperature/individual_csv.zip
```

The Alaska ZIP contains `data/PF_AK_v0.1.csv`; rename the Canadian individual-CSV archive locally to `individual_csv.zip` if distributed with a hyphen. The Tibet-Obs input contains the regional upscaled daily workbooks. From the repository root:

```bash
python -m cryogeolab.field_benchmark --raw raw --out local_results/v060
python -m cryogeolab.mri_analysis --source MRI_ARCHIVE_OR_DIRECTORY --out local_results/v0931
python -m cryogeolab.observation_validation --root local_results --out local_results/rc3
python -m cryogeolab.research_summary --scores local_results/rc3/field_scores.csv --out local_results/depth_gap
```

Use fresh directories. Compare `monthly_observations.csv` and `test4_paired.csv` to the archived SHA-256 values in `benchmarks/input_hashes.json` before claiming reproduction of the archived results. The Canadian compilation contains source-specific terms; respect the data provider's attribution and redistribution requirements. The field and MRI calculations in the RC3 protocol are distinct from subsequent paper-specific experiments.

For INTERFROST reference data, see [the reference protocol](docs/INTERFROST_REFERENCE_PROTOCOL.md). For other historical analyses, consult the corresponding protocol and module command-line interface; archived intermediate inputs may need to be regenerated separately.
