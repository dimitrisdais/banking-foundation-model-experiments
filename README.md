# Banking Foundation Model Experiments

[![Medium article](https://img.shields.io/badge/Medium-article-000000?logo=medium)](https://medium.com/@dimitrisdais/what-do-foundation-models-add-to-banking-analytics-bf66b2a1a56d)

**Controlled experiments with a pretrained model of bank clients' event histories**

Banks record what their clients do as long sequences of events: payments, transfers, withdrawals, visits. Most predictive models never see those sequences. For each question, analysts typically turn the history into features, collect labels and train a separate model. Features and pipelines can be reused, but each new question still needs its own labels and its own model.

A **reusable representation** would change this. One model learns from many unlabelled histories, and what it has learned then serves several tasks. This is attractive where histories are plentiful but labels are scarce, as with rare product purchases. Models of this kind are often called **banking foundation models**.

This repository asks:

> What does a pretrained model of banking events provide, and how much of it comes from the pretraining itself?

It evaluates one public model, **[EventGPT](https://github.com/deburky/EventGPT)**, on a public dataset of about 100,000 bank clients, **[MBD-mini](https://huggingface.co/datasets/ai-lab/MBD-mini)**. The model is used without task labels, through frozen embeddings, after fine-tuning, combined with gradient boosting, and as a simulator of future months. The same network trained from a random start shows what the pretraining adds. All settings were fixed before the test was scored.

The project implements downstream fine-tuning, controlled comparisons with randomly initialised networks and with gradient boosting on engineered features, simulation of future months, and the evaluation pipeline. All experiments ran on one NVIDIA DGX Spark.

### [Read the research report](RESEARCH_REPORT.md)

**[Quickstart notebook](notebooks/quickstart.ipynb)** · **[Saved results](reports/README.md)** · **[Reproduce the study](docs/reproduction.md)**

<p align="center">
  <img src="assets/banking-foundation-model-overview.webp"
       alt="Transactions feed a foundation model, which supports new product prediction, transaction counts, first-time behaviour and simulation of future activity"
       width="600">
</p>

<p align="center"><em>Banking foundation models learn reusable representations of customer behaviour from historical transactions, supporting multiple predictive and generative tasks.</em></p>

## Contents

- [Background and motivation](#background-and-motivation)
- [The model and the dataset](#the-model-and-the-dataset)
- [Research questions](#research-questions)
- [Results at a glance](#results-at-a-glance)
- [Getting started](#getting-started)
- [Repository structure](#repository-structure)
- [References and licences](#references-and-licences)

## Background and motivation

Pretraining teaches a model general patterns from raw histories, without labels, by predicting each next event. Every later task starts from what the model already learned.

Several institutions have described such models, including [Revolut](https://arxiv.org/abs/2604.08649), [Nubank](https://arxiv.org/abs/2507.23267) and [Visa](https://arxiv.org/abs/2511.08939). Their data and weights are not public. EventGPT and MBD-mini are, so the approach can be examined and the measurements repeated.

A good score from a pretrained model does not show what the pretraining contributed. The network design, the training procedure or simple averaging with another model could explain it. The experiments here are built to separate these explanations.

## The model and the dataset

### EventGPT

EventGPT is a transformer for sequences of banking events, with 22.9 million parameters. It is **not** a language model: it does not read or write text, and it knows nothing about finance beyond the event histories it was trained on.

Each event becomes a short list of tokens. A transaction, for example, is described by its type, the time since the previous event, its subtype, an amount range and codes for the parties:

```text
[EVT]  name=trx_<type>  dt=<time gap>  sub=<subtype>  amt_bin=<amount range>  ...
```

The model is trained to predict these tokens one after another, for every next event in a client's history. This is **self-supervised learning**: the history itself supplies the correct answers, so no labels are needed.

After training, the model offers three things:

- **probabilities** for the next event;
- an **embedding**, a list of 384 numbers that summarises a client's history up to a chosen date;
- **simulated futures**, by sampling one event after another.

### MBD-mini

MBD-mini contains two years (2021-2022) of anonymised data for 100,224 clients of one bank: 38.8 million transactions, 66.3 million location pings and monthly records of four product purchases. Categorical fields are anonymised integer codes, and transaction amounts are rescaled.

It was chosen because it is public, large enough for a realistic test, and the dataset EventGPT was pretrained on. Its clients are divided into five groups. The published weights used here never saw one of these groups, so the test can use clients who are new to the model.

## Research questions

1. Does pretraining improve classification performance, particularly when labelled data is limited?
2. Can the pretrained model predict first-time client behaviour without task-specific training?
3. Does pretraining improve regression performance, and how do frozen embeddings and fine-tuning compare?
4. Does EventGPT complement gradient boosting beyond the benefits of model ensembling?
5. How accurate and well calibrated are generative forecasts of future client behaviour?

## Results at a glance

The scores in sections 1-5 come from a locked test: October-December 2022, on clients who were part of neither pretraining nor training. Gradient boosting uses 350 engineered features. **Bold marks the best score in a column, not a proven difference**; the [research report](RESEARCH_REPORT.md) gives the 95% intervals.

Each supervised model was trained twice, and the reported score is the mean of the two test scores. The two runs differ in their random seed and, for EventGPT, in the released pretrained checkpoint. With 10% of the labels, each run also uses a different random draw of training clients, the same for all methods. The training, validation and test splits never change.

In sections 1, 3 and 4, EventGPT starts from weights pretrained on events before February 2022, so the test is also later in time. Only the vocabulary was built on the full period.

### 1. Does pretraining improve classification performance, particularly when labelled data is limited?

The task is to predict whether a client will take a new banking product in the following month, using 10% or 100% of the training labels.

| Model                      |    10% of labels |   100% of labels |
| -------------------------- | ---------------: | ---------------: |
| Fine-tuned EventGPT        | **0.0331** |           0.0404 |
| Same network, random start |           0.0228 |           0.0391 |
| Gradient boosting          |           0.0294 | **0.0420** |

*Average precision (AP); higher is better. Random ranking scores 0.0086.*

**Finding:** With 10% of the labels, pretraining raises average precision from 0.0228 to 0.0331, an improvement of about 45%. With all labels there is no clear difference. An advantage over gradient boosting is not established at either budget. On ROC-AUC with all labels, boosting is ahead of fine-tuned EventGPT (0.781 against 0.770).

Only two label budgets were evaluated, and the full validation labels remained available in both.

![Average precision with 10% and 100% of the labels, and paired differences](reports/figures/label_budget.png)

### 2. Can the pretrained model predict first-time client behaviour without task-specific training?

For each transaction kind a client has never used before, the task is to estimate how likely they are to use it next month. EventGPT scores this directly from its pretrained next-event probabilities, without fine-tuning. The scores are also adjusted for recent activity, by multiplying them by one plus the number of transactions in the last 30 days, and compared with simple statistical baselines.

| Approach | ROC-AUC |
|---|---:|
| EventGPT + recent activity | **0.793** |
| EventGPT alone | 0.774 |
| Markov model + recent activity | 0.727 |
| Recent activity alone | 0.693 |

*Average across 58 transaction kinds; higher is better.*

**Finding:** EventGPT ranks the likelihood of first-time behaviour better than the statistical baselines, without task-specific training. Supervised classifiers for individual transaction kinds were not evaluated.

Test clients were unseen during pretraining, although the model had seen other clients' transactions from the same calendar period.

![Zero-shot prediction of first use](reports/figures/first_use.png)

*Blue: held-out test results. Orange: earlier development results.*

### 3. Does pretraining improve regression performance, and how do frozen embeddings and fine-tuning compare?

The task is to predict how many transactions a client will make in the following month. *Frozen* means that EventGPT stays unchanged and only a small model is trained on its embedding; fine-tuning trains the whole network further.

| Model                         |             MAE |
| ----------------------------- | --------------: |
| Fine-tuned EventGPT           | **4.489** |
| Same network, random start    |           4.575 |
| Gradient boosting             |           4.582 |
| Frozen EventGPT + small model |           4.596 |

*Mean absolute error (MAE); lower is better.*

**Finding:** Pretraining lowers the error slightly compared with a random start. Fine-tuning scores better than frozen embeddings, but the difference is inconclusive over all clients. The comparison with gradient boosting is inconclusive and depends on a few extremely active clients: without them (0.5% of the test rows), boosting is best, at 4.200 against 4.306 for fine-tuned EventGPT.

### 4. Does EventGPT complement gradient boosting beyond the benefits of model ensembling?

The predictions of gradient boosting are averaged with those of a second model, using all training labels.

| Model                           | Transaction count (MAE) | New product (AP) |
| ------------------------------- | ----------------------: | ---------------: |
| Gradient boosting               |                   4.582 |           0.0420 |
| Boosting + random-start network |                   4.489 |           0.0422 |
| Boosting + frozen EventGPT      |         **4.425** |           0.0435 |
| Boosting + fine-tuned EventGPT  |                   4.473 | **0.0443** |

**Finding:** Combining models improves the count forecasts, but most of the gain from adding fine-tuned EventGPT does not require pretraining: the random-start network gives 0.093 of the 0.109, and the remaining difference is inconclusive. For new products, the improvements over boosting alone are inconclusive.

### 5. How accurate and well calibrated are generative forecasts of future client behaviour?

EventGPT simulates the following month 16 times per client, event by event, and the simulations are compared with what happened.

| Point forecast of the transaction count |            MAE |
| --------------------------------------- | -------------: |
| Fine-tuned EventGPT                     | **4.45** |
| Gradient boosting                       |           4.69 |
| Last month repeated                     |           4.76 |
| EventGPT simulation, median             |           5.50 |

| Range forecast of the transaction count | Outcomes inside the 80% interval | Mean interval width |
| --------------------------------------- | -------------------------------: | ------------------: |
| EventGPT simulation                     |                    **76%** |                12.7 |
| Poisson rule, last 90 days              |                              65% |                 7.5 |
| Client's last six months                |                              60% |                 9.3 |

*The two tables use different samples and weights. Point forecasts: 10,000 client-months, so the scores differ from section 3, with the same weights as there, pretrained on events before February 2022. Ranges: 2,000 client-months, with weights pretrained on other clients' events from the same period; no 95% intervals were computed for this table.*

**Finding:** As point forecasts, the simulations are less accurate than the trained models. Of the three range forecasts, theirs has coverage closest to the intended 80%, but also the widest intervals. For predicting inactive months, a simple Poisson rule performs comparably or slightly better.

### Scope

The results describe one model on one dataset from one bank, with 524 new-product cases in the test (client-months with at least one purchase). They do not measure transfer to another bank or suitability for production. The [research report](RESEARCH_REPORT.md) covers all analyses and limitations.

## Getting started

Reading the report and the saved scores needs no installation. For the rest you need Linux and Python 3.12 or newer; only repeating the experiments needs a GPU.

```bash
git clone https://github.com/dimitrisdais/banking-foundation-model-experiments.git && cd banking-foundation-model-experiments
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[notebook,dev]"
```

**Rebuild the results table and figures** from the saved scores, without data or weights:

```bash
python scripts/make_report_assets.py
```

**Try the pretrained model** in a notebook with three invented clients (runs on a CPU; downloads 0.4 GB of weights):

```bash
python scripts/download.py --weights
jupyter lab notebooks/quickstart.ipynb
```

**Repeat the experiments** (needs a CUDA GPU):

```bash
python scripts/download.py                       # 1.9 GB of data, plus the weights
python scripts/reproduce.py prepare              # minutes, CPU
python scripts/reproduce.py smoke                # checks the installation, validation data only
python scripts/reproduce.py --list               # all stages, with the time each took
```

**Time.** The stages add up to about 26 hours on an NVIDIA DGX Spark: 22 GPU hours, of which 14 for the 12 training runs, and just under 4 hours of boosting on the CPU. The [reproduction guide](docs/reproduction.md) lists the time per stage.

[docs/reproduction.md](docs/reproduction.md) describes each stage and the test lock. No fine-tuned weights are released; the training stage recreates them. If you need the weights, please contact the author of this work.

**Hardware.** The study ran on one NVIDIA DGX Spark. Slurm is optional. Other machines are untested.

## Repository structure

| Path                                                    | Content                                                                                                                                                              |
| ------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [RESEARCH_REPORT.md](RESEARCH_REPORT.md)                 | The complete study: methods, results, limitations                                                                                                                    |
| [reports/](reports)                                      | [Guide to the results](reports/README.md), [all scores as a table](reports/results.csv), the underlying [JSON files](reports/results) and the [figures](reports/figures) |
| [assets/](assets) | Overview illustration |
| [notebooks/quickstart.ipynb](notebooks/quickstart.ipynb) | The pretrained model in five steps                                                                                                                                   |
| [src/egmbd/](src/egmbd)                                  | Experiment code (*EventGPT on MBD*)                                                                                                                                |
| [scripts/](scripts)                                      | Download, stage runner and figures; optional [Slurm](scripts/slurm) and [compute](scripts/compute) tools                                                               |
| [configs/final_runs.json](configs/final_runs.json)       | Settings of the 12 final training runs                                                                                                                               |
| [tests/](tests)                                          | Checks of the month boundary, test lock, metrics and model equivalence                                                                                               |

| Documentation                                               | Content                                     |
| ----------------------------------------------------------- | ------------------------------------------- |
| [docs/data_and_splits.md](docs/data_and_splits.md)           | Dataset, cutoff rule, splits and test lock  |
| [docs/reproduction.md](docs/reproduction.md)                 | Stages, times and the locked test |
| [docs/upstream_and_changes.md](docs/upstream_and_changes.md) | What is EventGPT's and what was added       |
| [docs/compute_note.md](docs/compute_note.md)                 | Running the study on a DGX Spark            |

## References and licences

- **EventGPT:** D. Burakov, *EventGPT: Next-Event Pretraining on Banking Customer Histories*, 2026. [Paper](https://arxiv.org/abs/2611.03302), [code](https://github.com/deburky/EventGPT), [weights](https://huggingface.co/deburky/EventGPT).
- **MBD:** D. Mollaev et al., *Multimodal Banking Dataset: Understanding Client Needs through Event Sequences*, 2024. [Paper](https://arxiv.org/abs/2409.17587), [MBD-mini](https://huggingface.co/datasets/ai-lab/MBD-mini).

Please cite both when you use these results, together with this repository ([CITATION.cff](CITATION.cff)).

| Material                                             | Licence                  |
| ---------------------------------------------------- | ------------------------ |
| Code in this repository, including notebook code     | [Apache-2.0](LICENSE)     |
| Text, figures and result tables in this repository   | [CC BY 4.0](LICENSE-docs) |
| EventGPT code, installed as a dependency             | Apache-2.0               |
| EventGPT weights and MBD-mini, downloaded separately | CC BY 4.0                |

Neither EventGPT's weights nor the MBD-mini data are copied here. [docs/upstream_and_changes.md](docs/upstream_and_changes.md) lists the exact versions used and what builds on EventGPT.

**Related article:** [What do foundation models add to banking analytics?](https://medium.com/@dimitrisdais/what-do-foundation-models-add-to-banking-analytics-bf66b2a1a56d) on Medium. **Author's website:** [dimitrisdais.github.io](https://dimitrisdais.github.io/).
