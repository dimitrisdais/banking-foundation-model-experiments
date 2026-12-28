# Results

The [research report](../RESEARCH_REPORT.md) explains these results. This folder holds the numbers and figures behind it.

| File | Content |
|---|---|
| [results.csv](results.csv) | All scores and differences with intervals, one per line |
| [results/](results) | The JSON files the table is built from |
| [figures/](figures) | The five figures of the report |

Rebuild the table and the figures with `python scripts/make_report_assets.py`. No data, weights or GPU are needed.

## Finding a result

| Report section | `source` in results.csv | JSON file |
|---|---|---|
| 6.1 Next event | E02 | `e02_final` |
| 6.2 First use | E03 | `e03_final` |
| 7, 8 Classification, counts, hybrid models | E05-E07 | `downstream_test` |
| 7.3 Change between label budgets | E07 label budget | `label_budget` |
| 9.1 Count forecasts by simulation | E05 matched subset | `generative_test` |
| 9.2, 9.4, 9.5 Distribution, composition, extreme clients | E04 | `e04_final`, `e04_secondary` |
| **9.3 Inactive months** | E04 inactive month | **`e04_secondary`** |
| 9.6 Rare kinds | E04 rare kinds | `e04_final_cases` |
| 9.7 Examples | | `e04_secondary` |
| 10.1 History length | E08 | `context_test` |
| 10.2 Validation and diagnostic scores | E05-E07 | `downstream_val`, `downstream_diag` |

- **Splits:** `test` and `final` are the locked test, October-December 2022. `val` and `dev` are earlier periods used for development. `diag` is new clients in September 2022.
- **Tasks:** `A1` is the transaction count, `B1` the new product with all labels, `B0.1` the same with 10% of the labels.
- **Speed and recovery checks:** `speed_bench`, `sim_bench`, `compile_check`, `dropout_check`, `recovery_check`.

## Two points to know

- **Inactive months:** use `e04_secondary`. The `inactivity` block in `e04_dev` and `e04_final` is the first version of this analysis. It compares the simulation only with a constant, and its `reliability` list leaves out client-months whose calculated approximation is below zero. It is kept because the original run produced it, and no figure or table uses it.
- **The second boosting seed with 10% of the labels** (`Ensemble F + F, other seed`) combines models trained on different clients, 19% of the training clients together. It is not matched to the other ensembles on the number of labels.
