# Running the study on an NVIDIA DGX Spark

The whole study ran on one desktop machine: a DGX Spark with a GB10 chip, whose 20 ARM cores and GPU share 128 GB of memory. This note covers what it took, what made it faster, and what did not.

## At a glance

|                                  |                                                                          |
| -------------------------------- | ------------------------------------------------------------------------ |
| Model                            | 22.9 million parameters, up to 2,048 tokens per client                   |
| Total time                       | 40.7 hours of scheduled GPU jobs, plus 3.6 hours of boosting in parallel |
| 12 final training runs           | 14.2 GPU hours, no failures                                              |
| One full-length run              | just under 2 hours                                                       |
| Peak GPU memory in training      | 2.9 GB                                                                   |
| Peak memory of the whole machine | 31 GB                                                                    |

**The model is small for this machine.** Speed, not memory, was the limit. A GPU with 8 GB should be enough for training, although this is untested.

## Where the hours went

| Step                                                              |          Hours |
| ----------------------------------------------------------------- | -------------: |
| 12 final training runs                                            |           14.2 |
| Learning-rate search: 18 pilots, 12 extension and control runs    |           15.4 |
| 2 further control runs                                            |            1.2 |
| Embeddings, simulation, history length, published and test scores |        about 8 |
| Benchmarks, checks, start-up of runs                              |        about 2 |
| **Scheduled GPU jobs**                                      | **40.7** |
| Boosting on the CPU, in parallel                                  |            3.6 |

**Settling the settings took more GPU time than the final training.** The times per stage are in [reproduction.md](reproduction.md).

## What made training faster

Same batches for every setting, 200 measured steps, two repeats:

| Setting                                    | Rows per second |  Peak GPU memory |
| ------------------------------------------ | --------------: | ---------------: |
| Original                                   |             331 |           2.9 GB |
| Original, larger microbatches              |             317 |           7.0 GB |
| Attention without an explicit mask         |             342 |           2.9 GB |
| **The same, with `torch.compile`** |   **401** | **2.9 GB** |

- **Filling memory did not help.** Larger microbatches were 4-6% slower. In simulation, 64 clients at a time were 19% slower than 32.
- **Half precision (BF16) did,** when computing embeddings: 900 rows per second against 489, with cosine similarity of at least 0.9999.
- **Sorting clients by history length** kept padding at 1.3% of the tokens.

The speed-up was introduced during the study, after the first learning-rate pilots. Its outputs and gradients match those of the original implementation. All 12 final runs use it, and it is the setting used in this repository.

## Long jobs

- **Save everything:** model, optimiser, schedule and random states. A job requeued through Slurm resumed at step 100 of 400 and finished.
- **Use `--requeue` and `--open-mode=append`,** so the log survives, and mark finished steps so they are skipped.
- **Do not share the GPU** between a benchmark and another job; the timings become meaningless.
- **Log usage** with [`monitor.py`](../scripts/compute/monitor.py): GPU, CPU, memory and temperature every 30 seconds.

[`speed_bench.py`](../scripts/compute/speed_bench.py) and [`sim_bench.py`](../scripts/compute/sim_bench.py) contain the speed measurements above. The scripts are specific to this model, but the pattern can be reused.
