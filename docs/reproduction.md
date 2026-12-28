# Reproducing the study

Install the package and download the inputs as shown in the [README](../README.md). Then run the stages in order:

```bash
python scripts/reproduce.py --list                  # stages, steps, times
python scripts/reproduce.py --dry-run all           # print every command, run nothing
python scripts/reproduce.py prepare baselines embed # run stages
```

Finished steps are skipped next time, and training resumes from its last checkpoint. Each step logs to `outputs/logs`.

## Stages

| Stage                | What it produces                                        | Needs | Time on a DGX Spark                            |
| -------------------- | ------------------------------------------------------- | ----- | ---------------------------------------------- |
| `prepare`          | Tokens, rows, features                                  | CPU   | 2 min                                          |
| `baselines`        | Simple rules, boosting                                  | CPU   | 1.2 h                                          |
| `embed`            | Frozen states and their heads                           | GPU   | 0.5 h                                          |
| `boost_embeddings` | Boosting on frozen states                               | CPU   | 2.4 h                                          |
| `finetune`         | 12 final runs                                           | GPU   | 14.2 h                                         |
| `simulate`         | Simulated months for the count forecast                 | GPU   | 3.0 h                                          |
| `context`          | 256, 512 and 1,024 tokens                               | GPU   | 0.7 h                                          |
| `development`      | Next event, first use, simulation on February-September | GPU   | 1.0 h                                          |
| `published`        | EventGPT's own benchmark scores                         | GPU   | 2.2 h                                          |
| `validate`         | Validation scores                                       | CPU   | minutes                                        |
| `lock`             | Checksums of settings, code and predictions             | CPU   | minutes                                        |
| `test`             | Locked test scores                                      | GPU   | 0.7 h                                          |
| `report`           | `results.csv` and figures                             | CPU   | seconds                                        |
| **Total**      |                                                         |       | **about 26 h: 22 h GPU, 3.6 h boosting** |

A separate stage, `smoke`, checks an installation with tiny training runs on validation data. Run it after `prepare`; it is not part of the study.

The [compute note](compute_note.md) covers the time spent on the learning-rate search and benchmarks.

- **Machine:** NVIDIA DGX Spark, 20 CPU cores, 14 threads for boosting.
- **GPU memory:** training peaked at 2.9 GB, simulation at 6.3 GB.
- **Disk:** 9 GB after download and `prepare`; allow 50 GB for the full study.
- **Settings:** the runner uses the final settings in [`configs/final_runs.json`](../configs/final_runs.json). The learning-rate search is not included.

Locations can be changed with environment variables: `BFM_DATA` (default `data/`) and `BFM_OUTPUTS` (default `outputs/`).

## EventGPT's published scores

The `published` stage re-runs EventGPT's own evaluation on the four released checkpoints. It does not depend on the training runs:

```bash
python scripts/reproduce.py prepare published     # about 2.2 h on a DGX Spark
```

[Section 5 of the report](../RESEARCH_REPORT.md#5-reproduction-of-published-results) lists the scores to expect.

## The locked test

```bash
python scripts/reproduce.py validate          # review these scores first
python scripts/reproduce.py lock
python scripts/reproduce.py --final test
python scripts/reproduce.py report
```

Scoring stops if the settings, the code or any prediction changed after `lock`. See [data and splits](data_and_splits.md).

## Slurm (optional)

```bash
export BFM_ACTIVATE=$PWD/.venv/bin/activate
sbatch scripts/slurm/job.sbatch prepare smoke
scripts/slurm/submit_campaign.sh --dry-run    # the whole study as a chain of jobs
```

Add your partition and account with `SBATCH_PARTITION` and `SBATCH_ACCOUNT`. The chain stops before the locked test. A job near its time limit saves its state, requeues itself and resumes.
