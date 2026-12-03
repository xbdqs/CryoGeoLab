# Benchmark records

`archived/` contains the original synthetic RC2 conservation audit for ten cases (four engineering examples and six parameter combinations). These are archived numerical diagnostics, not new physical validation. The full historical simulation outputs are not distributed here.

`input_hashes.json` records SHA-256 values for the standardized field and MRI inputs used in the RC3 observational protocol. Those inputs are not distributed; see [data sources](../DATA_SOURCES.md).

The regression fixture at `results/v040/eligible_stages.csv` is retained because the inherited `test_data_support` test and the irreversible-collapse benchmark read that exact path. It is a screened derivative of the separately licensed thaw-settlement dataset; see its [attribution](../results/v040/README.md).
