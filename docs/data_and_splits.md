# Data and splits

**Source:** [MBD-mini](https://huggingface.co/datasets/ai-lab/MBD-mini), revision `4b0d5b4c0b014e02af6c2e6b7b27851e6fb0d5c3`, CC BY 4.0. It holds 100,224 bank clients with 38.8 million transactions and 66.3 million location pings (2021-2022), plus monthly labels for four products. Fields are anonymised integer codes, without a public description of their meaning.

## The cutoff rule
Timestamps are in UTC, but the months are Moscow months. A target month starts at 00:00 Moscow time, which is **21:00 UTC on the previous day**. Inputs are strictly earlier than that moment. Cutting at midnight UTC would leak three hours of the target month. The tests cover 20:59:59, 21:00:00 and 23:59:59.

## Tasks
- **Transaction count** (Task A in the code): number of transactions in the target month, counted from the event stream and checked against the raw table.
- **New product** (Task B in the code): a purchase of any of the four products in the target month.

## Splits
The dataset divides clients into five folds. The EventGPT weights used here were pretrained on folds 1-4, so only fold 0 holds clients the model has never seen.

| Split | Folds | Target months | Client-months | Without earlier transactions | New-product cases |
|---|---|---|---:|---:|---:|
| Training | 1-4 | February-August 2022 | 559,272 | 56,609 | 6,928 |
| Validation | 1-4 | September 2022 | 79,896 | 4,595 | 815 |
| **Test (locked)** | 0 | October-December 2022 | 60,984 | 2,068 | 524 |
| Diagnostic (locked) | 0 | September 2022 | 20,328 | 1,137 | 198 |

- **The 10% setting** uses 10% of the training clients with all their months: 7,990 clients and about 700 positives. Each seed draws its own clients; every method gets the same draw for a given seed. The two draws share 833 clients. An ensemble of two boosting models with different seeds has therefore seen 15,147 clients, or 19%. Validation labels are never reduced.
- **Everyone is included.** Clients without earlier transactions get an empty history. EventGPT's own evaluation drops clients who never transact, which uses information from the future.
- **Predictions without labels** (first use, next event, simulation) are developed on fold 0, February-September 2022, and tested on fold 0, October-December. Findings from that development period were never used for the trained models.

## The test lock
Labels of the locked splits sit in separate files. The code reads them only if both conditions hold:
1. `outputs/LOCK.json` exists. It stores checksums of the final settings, the code and every saved prediction. Any later change blocks scoring.
2. Scoring is switched on: `--final` in the runner, or `BFM_FINAL_EVAL=1`.

The labels are public, so the lock prevents accidents, not intent. If you tune anything after seeing test scores, they are no longer test scores.

## Unseen clients or a later period?
All test clients are unseen in training and pretraining. Whether the test months are also new depends on the weights:

| Weights | Pretrained on | Test clients unseen | Test is out of time |
|---|---|---|---|
| `trx-oot-*` | folds 1-4, before February 2022 | yes | yes, except for the vocabulary |
| `aligned-*` | folds 1-4, 2021-2022 | yes | **no** |

Transaction counts, new products, the count forecasts by simulation and history length use `trx-oot-*`. First use, next event and the reliability of simulated months use `aligned-*`.

## Known limits
- Validation shares clients with training and pretraining.
- The weights `trx-oot-*` were pretrained on events before February 2022, but the vocabulary was built on the full period of folds 1-4. For these weights the test is therefore close to out-of-time, not strictly so.
