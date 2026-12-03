# Source distribution verification

| Check | Result |
| --- | --- |
| Inherited regression tests | 339 passed, 0 failures, 0 errors (Linux; Python 3.13.5) |
| Source, test, example and fixture checksums | 198 files match the archived v1.0.0 baseline |
| Project configuration validation | 12 examples passed |
| Synthetic `column_heat` run | Completed 60 accepted steps, 0 rejected steps, final time 3600 s |
| Python wheel build | Passed |

The direct dependency versions for this run are in `requirements-tested.txt`. The numerical source files and inherited tests were not modified. The synthetic heat run is a smoke test, not a new physical validation. The remaining historical benchmark simulations and observational analyses were not rerun. Windows and macOS CI results and interactive GUI behavior have not been verified in this run.
