# CryoGeoLab

CryoGeoLab is a Python research framework for numerical experiments and observational analysis in frozen ground science and engineering. Version 1.0.0 provides five project-based engines, additional research solvers, parameter sweeps and an optional Tk desktop workbench.

## Installation

Python 3.11 or later is required. Use a virtual environment or Conda environment, then install from the source checkout:

```bash
python -m pip install -e .
```

The graphical workbench requires Tk and a working display. On Linux, install the system Tk package if it is not available. The numerical solvers and tests do not require a graphical display.

## Quick start

Run these commands from the repository root. Choose a new output directory for each project.

```bash
python -m cryogeolab.project validate examples/column_heat.json
python -m cryogeolab.project run examples/column_heat.json --out outputs/column_heat
python -m cryogeolab.workbench
```

For display diagnostics use `python -m cryogeolab.workbench --diagnose`. The desktop editor supports JSON project configuration, validation, local execution and visualization of saved metrics and spatial fields. The source checkout includes the example files used by its startup preview.

## Models

| Engine | Description |
| --- | --- |
| `heat1d` | One-dimensional heat transfer and phase change |
| `pressure1d` | One-dimensional pressure-based water and heat transport |
| `heat2d` | Two-dimensional heat transfer |
| `hydrothermal2d` | Two-dimensional coupled water and heat transport |
| `damage_thm2d` | Two-dimensional thermo-hydro-mechanical damage and optional fracture-transport feedback |

Additional research modules include soil freezing characteristic curves, thaw settlement, consolidation, gas transport, INTERFROST comparisons and observation-driven ground-temperature and MRI analysis. See [model protocols](docs/) and [project configuration](docs/RC1_PROJECT_PROTOCOL.md). The example domains are synthetic. Polygon zones assign materials inside rectangular domains, not free topographic boundaries.

A parameter sweep can be configured using the JSON files in `examples_rc2/`. See [the sweep protocol](docs/RC2_PROTOCOL.md). The source distribution retains legacy module names to support reproducibility.

## Verification

```bash
python -m unittest discover -s tests -v
python scripts/check_release.py
```

The test suite includes numerical checks and one archived thaw-settlement regression fixture. See [benchmark records](benchmarks/README.md) for provenance and archived conservation diagnostics. The GitHub Actions workflow tests the source checkout on Linux, Windows and macOS; individual CI results are reported by GitHub after execution.

## Data and research use

See [data sources](DATA_SOURCES.md) and the protocols for external inputs. Bulk third-party observations and historical calculation outputs are not included. To reproduce the field or MRI analyses, obtain the specified source datasets and generate the standardized inputs locally. The code provides conditional reconstruction and reduced-order observational diagnostics; it does not establish independent validation of a fully coupled engineering-scale solver.

Cite CryoGeoLab v1.0.0 using its version-specific repository release or archive, together with the relevant source datasets and papers. Third-party data retain their original terms and attribution. CryoGeoLab is research software, not a certified engineering design tool.
