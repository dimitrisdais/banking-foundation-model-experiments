# EventGPT and the additions in this repository

EventGPT is installed as a dependency at commit `f355337fc13af7539ad019df4a7e3de53add7b08` (Apache-2.0), **unmodified**. Its weights are used at revision `b83680d268102fb539815582372671f7cd1f243f` (CC BY 4.0). MBD-mini is used at revision `4b0d5b4c0b014e02af6c2e6b7b27851e6fb0d5c3` (CC BY 4.0). `scripts/download.py` fetches the weights and the data; neither is copied here. The results in `reports/` are aggregates computed from MBD-mini. Authors and papers are listed in the [README](../README.md#references-and-licences).

| Weights | Events | Pretrained on | Used for |
|---|---|---|---|
| `trx-oot-s42`, `trx-oot-s43` | transactions | folds 1-4, before February 2022 | transaction counts, new products, count forecasts by simulation, history length |
| `aligned-s42`, `aligned-s43` | transactions and location | folds 1-4, full period | first use; next event and simulation (`s42` only) |

Preparing the tokens with upstream's own command reproduces the released vocabulary exactly (fingerprint `babd26a77ae1`).

| Module in `src/egmbd` | What it does | What it reuses from EventGPT |
|---|---|---|
| `rows`, `guard`, `paths` | Splits, both targets, the test lock | Moscow month cutoff |
| `seqs`, `embed` | Batched histories, embeddings | Tokenised histories, readout definitions |
| `finetune` | Training for transaction counts (Task A in the code) and new products (Task B), pretrained or random start, with checkpoint and resume | Model classes |
| `fast` | Reimplementation of the history encoder, quicker for one client per window | Same layers, without the explicit mask |
| `heads`, `gbm`, `features`, `tokcounts`, `simple` | Heads on frozen states, boosting, simple rules | Token-count features |
| `zs`, `e03_eval` | First use without labels | First-use labels, Markov baselines |
| `nextevent`, `sim`, `gen` | Next event, simulated months, count forecasts | Month sampler |
| `metrics`, `evaluate`, `label_budget`, `subset_eval`, `context_eval`, `sensitivity`, `sim_secondary` | Scores, paired intervals, secondary views | |
| `convert` | Published weights in the format of upstream's evaluation scripts; outputs are bit-identical | |
| `demo` | Invented clients for the notebook | Public API |

**Main differences from EventGPT's own fine-tuning:** one task per model instead of all labels together, a target that combines the four products, learning rates chosen in pilot runs, and validation on a later month instead of a random tenth of clients.

**Experiment codes.** Some module and result names use the original numbering: E02 next event, E03 first use, E04 simulated months, E05 transaction count, E06 new products, E07 fine-tuning and label efficiency, E08 history length.
