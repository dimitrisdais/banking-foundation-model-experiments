# What Does a Banking Foundation Model Add to Predictive Analytics in Banking?

## Abstract

Banking foundation models learn from unlabelled client histories by predicting events, and are then reused for several tasks. This study examines one such model with public code and weights, EventGPT (Burakov, 2026), on MBD-mini, a public dataset of about 100,000 clients of one bank. The model is evaluated without task labels, with frozen embeddings, after fine-tuning, in combination with gradient boosting, and as a simulator of future months. Two controls separate the effect of pretraining from other effects: the same network trained from a random start, and ensembles in which that network, or a second boosting model, replaces EventGPT. The test covers 20,328 clients who were part of neither training nor pretraining, over October-December 2022, and was scored after all settings had been fixed. For the supervised comparisons these months also lie after the pretraining data; for first use, next events and most simulation results they do not.

With 10% of the labels, pretraining raises the average precision of new-product prediction from 0.023 to 0.033 (difference 0.010, 95% interval 0.004 to 0.019). With all labels the difference is 0.001 (-0.006 to 0.009). The gain is larger at 10% by 0.009 (0.001 to 0.018), in a comparison added after test scoring, over two label budgets and two seeds, with all validation labels available. An advantage over gradient boosting on engineered features is not established at either budget. Averaging EventGPT with boosting lowers the error of transaction-count forecasts, but most of this gain does not require pretraining. Without labels, EventGPT ranks the first use of 58 transaction kinds with a mean ROC-AUC of 0.774, or 0.793 after an adjustment for recent activity, against 0.727 for the best simple rule. Simulated months give less accurate count forecasts than boosting. Their count intervals cover more of the outcomes than those of simple rules, while a Poisson rule predicts inactive months at least as well. The results rest on one dataset, one group of test clients and two training seeds.

## Contents

1. [Introduction](#1-introduction)
2. [EventGPT](#2-eventgpt)
3. [Dataset](#3-dataset)
4. [Experimental methodology](#4-experimental-methodology)
5. [Reproduction of published results](#5-reproduction-of-published-results)
6. [Pretrained capabilities](#6-pretrained-capabilities)
7. [Downstream adaptation](#7-downstream-adaptation)
8. [Hybrid models](#8-hybrid-models)
9. [Generative modelling](#9-generative-modelling)
10. [Sensitivity analysis](#10-sensitivity-analysis)
11. [Summary of findings](#11-summary-of-findings)
12. [Limitations](#12-limitations)
13. [Reproducibility](#13-reproducibility)

[References](#references) · Appendices: [A. Settings](#appendix-a-settings), [B. Methodological decisions](#appendix-b-methodological-decisions), [C. Results by activity and by product](#appendix-c-results-by-activity-and-by-product), [D. Compute](#appendix-d-compute)

## 1. Introduction

### 1.1 Background

Predictive models in banking are usually built per question. Transactions are aggregated into features, and a supervised model is trained on labels for that question. A pretrained event model starts from the raw sequence instead. It learns to predict events from unlabelled histories, and later tasks reuse its probabilities or its internal representation.

Revolut (PRAGMA), Nubank (nuFormer) and Visa (TransactionGPT) have described models of this type, evaluated on private data. EventGPT was released with code and weights and trained on a public dataset, so its results can be checked and extended by others.

A pretrained model and gradient boosting on engineered features differ in several ways at once: the pretraining, the architecture, the training procedure and the inputs. A direct comparison does not show which of these causes a difference in performance.

### 1.2 Research questions

1. Does pretraining improve classification performance, particularly when labelled data is limited? ([Section 7](#7-downstream-adaptation))
2. Can the pretrained model predict first-time client behaviour without task-specific training? ([Section 6.2](#62-first-use-of-a-transaction-kind-new))
3. Does pretraining improve regression performance, and how do frozen embeddings and fine-tuning compare? ([Section 7](#7-downstream-adaptation))
4. Does EventGPT complement gradient boosting beyond the benefits of model ensembling? ([Section 8](#8-hybrid-models))
5. How accurate and well calibrated are generative forecasts of future client behaviour? ([Section 9](#9-generative-modelling))

Under questions 1 and 3, EventGPT is also compared with gradient boosting and simple rules. Three supporting analyses complete the study: the reproduction of published scores (Section 5), next-event prediction (Section 6.1) and the effect of history length (Section 10.1).

### 1.3 Status of the results

| Label                  | Meaning                                                      |
| ---------------------- | ------------------------------------------------------------ |
| **[published]**  | Reported in the EventGPT paper; quoted, not re-run           |
| **[reproduced]** | Computed here with EventGPT's own code, protocol and weights |
| **[new]**        | Computed here with the protocol of Section 4                 |

Published and reproduced scores use other months, client selections and targets than the new ones. The groups are not directly comparable.

## 2. EventGPT

### 2.1 Input and training objective

A client's history is represented as a sequence of events, beginning with a profile event containing four anonymised client attributes. Each subsequent event is encoded as a sequence of tokens representing its attributes:

| Event       | Tokens                                                                                                   |
| ----------- | -------------------------------------------------------------------------------------------------------- |
| Transaction | type, time since the previous event, subtype, amount range, currency if unusual, four counterparty codes |
| Location    | time since the previous event, two location codes; one event per day                                     |

Time gaps are grouped into 141 ranges and amounts into 21. The vocabulary has 12,828 tokens.

The model is trained to predict each next token. This objective is self-supervised: the sequence supplies the targets.

### 2.2 Architecture

The network has 22.9 million parameters, a width of 384 and three stages, trained together:

1. **Event encoder** (2 layers): turns the tokens of one event into one vector.
2. **History decoder** (6 layers): reads the event vectors in order. Positions follow elapsed time instead of event number.
3. **Token decoder** (2 layers): predicts the tokens of the next event from the state of the history.

The state of the history decoder at a chosen date is the client **embedding** (384 numbers). A closing "now" event records the time since the last activity, so two clients with the same events but different silence get different embeddings.

### 2.3 Released checkpoints

| Checkpoints                      | Events                    | Pretraining data                       | Use in this study                                     |
| -------------------------------- | ------------------------- | -------------------------------------- | ----------------------------------------------------- |
| `trx-oot-s42`, `trx-oot-s43` | transactions              | client folds 1-4, before February 2022 | supervised tasks, count forecasts, history length     |
| `aligned-s42`, `aligned-s43` | transactions and location | client folds 1-4, 2021-2022            | first use (both); next event and simulation (`s42`) |

**Unseen clients and unseen period are separate properties.** Both groups of weights were pretrained without the test clients. Only `trx-oot` was also pretrained without the test months, apart from its vocabulary (Section 12). The `aligned` weights saw other clients' events from October-December 2022. They can therefore have learned what was specific to those months, and their results measure performance on unseen clients, not out-of-time performance.

`s42` and `s43` are two pretraining seeds. They were released already pretrained; the pretraining was not repeated.

### 2.4 Uses of the pretrained model

- **Next-event probabilities** can be read directly for questions about future events.
- **Embeddings** can feed a separate supervised model.
- **Fine-tuning** adapts all weights to one task.
- **Sampling** event by event gives possible futures.

### 2.5 Published findings

The EventGPT paper reports, among others [published]:

- Zero-shot ROC-AUC of 0.79 to 0.92 on five first-use targets. Boosting needs 10,000 to 300,000 labelled client-months to match four of them and stays below the fifth.
- A mean ROC-AUC of 0.787 for frozen embeddings over four product targets, against 0.808 for engineered features.
- A gain of 0.014 to 0.017 from averaging EventGPT, profile fields and token counts with the engineered features, of which 0.007 to 0.016 is attributed to EventGPT.
- No change in the product score (0.788) from one fine-tuning run.

## 3. Dataset

### 3.1 MBD-mini

MBD-mini (Mollaev et al., 2024) holds 100,224 clients of one bank: 38.8 million transactions (January 2021 to December 2022), 66.3 million location pings, support dialogues, and monthly indicators for four products. Fields are anonymised integer codes and amounts are rescaled. The dialogues were not used.

### 3.2 Targets

| Task                        | Target for the next month                  | Type              | Main measure                               |
| --------------------------- | ------------------------------------------ | ----------------- | ------------------------------------------ |
| **Transaction count** | Number of transactions                     | Regression        | Mean absolute error (MAE), lower is better |
| **New product**       | Any of the four products taken             | Classification    | Average precision (AP), higher is better   |
| **First use**         | A transaction kind used for the first time | Zero-shot ranking | ROC-AUC, higher is better                  |

A *kind* is a combination of transaction type and subtype. For new products a random ranking has an AP of about 0.009, because 0.86% of the test client-months are positive. ROC-AUC is 0.5 for a random ranking at any share of positives.

### 3.3 Time cutoff

Inputs end strictly before the start of the target month in Moscow time, which is 21:00 UTC on the previous day. A cut at midnight UTC would let three hours of the target month into the inputs.

### 3.4 Splits

| Split                   | Clients          | Target months (2022)       |    Client-months | New-product cases |
| ----------------------- | ---------------- | -------------------------- | ---------------: | ----------------: |
| Training                | folds 1-4        | February-August            |          559,272 |             6,928 |
| Validation              | folds 1-4        | September                  |           79,896 |               815 |
| **Locked test**   | **fold 0** | **October-December** | **60,984** |     **524** |
| Diagnostic, also locked | fold 0           | September                  |           20,328 |               198 |

- Fold 0 was used in neither pretraining nor training. For the supervised models, which start from `trx-oot`, the test changes both the clients and the period.
- For the results based on `aligned`, the test changes the clients relative to pretraining, but not the period (Section 2.3).
- The diagnostic split has new clients but the validation month, which helps to separate these two changes.
- Every client is kept, including those without earlier transactions (2,068 test client-months).
- Zero-shot and simulation methods were developed on fold 0, February-September 2022, and tested on the same clients in October-December. Findings from that development period did not influence the supervised models.

Further details: [data and splits](docs/data_and_splits.md).

### 3.5 Preparation

Raw events were converted to tokens with EventGPT's own procedure; the resulting vocabulary is identical to the released one. Two feature sets were computed for the boosting models:

- **350 engineered features:** counts, amounts, transaction types and kinds, counterparties, recency and trends over several periods, and the profile attributes. Lists of types and kinds come from the training folds.
- **609 token-count features:** counts of EventGPT's own tokens over several periods, and the profile attributes. This gives boosting the same vocabulary as EventGPT.

## 4. Experimental methodology

### 4.1 Methods

| Name in this report    | Description                                                                                                         |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------- |
| Simple rule            | Count: the best of nine rules on the client's past counts. Product: the best of four rankings. Chosen on validation |
| Boosting, engineered   | LightGBM on the 350 engineered features                                                                             |
| Boosting, token counts | LightGBM on the 609 token-count features                                                                            |
| Frozen EventGPT        | Pretrained network unchanged; a linear or one-layer model on the embedding of up to 2,048 tokens                    |
| Fine-tuned EventGPT    | All weights trained further on the task                                                                             |
| Random start           | The same network and training, starting from random weights                                                         |
| Boosting + X           | Average of the predictions of boosting (engineered) and method X                                                    |

The diagram shows how the methods relate. The random start and boosting do not use the pretrained weights.

```mermaid
flowchart TD
    H["Histories of 80% of the clients<br/>(no labels)"] --> P["Self-supervised pretraining<br/>(released with EventGPT)"]
    P --> M["EventGPT, released weights"]
    M --> Z["Zero-shot scores"]
    M --> G["Simulated months"]
    M --> E["Frozen embeddings<br/>+ small model"]
    M --> F["Fine-tuning"]
    R["Same network,<br/>random start"] --> T["Same training"]
    B["Engineered features<br/>+ boosting"]
    Z --> C{{"Locked test:<br/>20,328 other clients,<br/>October-December 2022"}}
    G --> C
    E --> C
    F --> C
    T --> C
    B --> C
    F -. "averaged" .- X["Hybrid models"]
    B -. "averaged" .- X
    X --> C
```

### 4.2 What each comparison isolates

| Comparison                                          | Question it answers                                                                                    |
| --------------------------------------------------- | ------------------------------------------------------------------------------------------------------ |
| Fine-tuned EventGPT against random start            | Effect of the pretrained weights, with architecture and training fixed                                 |
| Fine-tuned against frozen EventGPT                  | Effect of adapting the representation                                                                  |
| Fine-tuned EventGPT against boosting                | Difference between complete approaches                                                                 |
| Boosting + EventGPT against boosting                | Total gain from combining                                                                              |
| Boosting + EventGPT against boosting + random start | Part of that gain that needs pretraining                                                               |
| Boosting + second boosting seed against boosting    | Gain from averaging alone; with 10% of the labels, also from additional labelled clients (Section 4.5) |

### 4.3 Training

**Fine-tuning and random start** share every setting except the starting weights and the learning rate, which was tuned for each. A linear output is added to the embedding. Training uses AdamW with batches of 64 client-months, up to 4 passes over the data (10 with 10% of the labels), 12 validation checks and early stopping after 4 checks without improvement.

**Learning rates** were chosen in short pilot runs on validation data: one pass, or six with 10% of the labels, one seed, and the same number of pilots for both starting points. [Appendix A](#appendix-a-settings) lists the outcome.

**Boosting** used six configurations per feature set, and for counts several objectives. The selected configuration was refitted with a second seed. **Models on frozen embeddings** used 12 configurations, 24 for counts.

**Transaction counts** are modelled as a deviation from the client's recent activity, both by boosting and by the neural networks. Without this, a single extreme client would decide the comparison ([Appendix B](#appendix-b-methodological-decisions)).

**Two seeds.** Every trained model was built twice, as seed 0 and seed 1. Each version is scored separately, and the reported score is the mean of the two; their predictions are not combined. The seeds change more than the training randomness:

| What differs between seed 0 and seed 1 | Fine-tuned EventGPT                                     | Frozen EventGPT + small model                                                      | Random start        | Boosting                      |
| -------------------------------------- | ------------------------------------------------------- | ---------------------------------------------------------------------------------- | ------------------- | ----------------------------- |
| Starting point                         | Released checkpoint: `trx-oot-s42` or `trx-oot-s43` | Released checkpoint, as for fine-tuning                                            | Random weights      | None                          |
| Configuration                          | Same                                                    | Chosen per checkpoint                                                              | Same                | Same                          |
| Training randomness                    | Data order, dropout                                     | Small model: data order, and with a hidden layer also starting weights and dropout | Data order, dropout | Sampling of rows and features |
| Labelled clients, 100%                 | Same                                                    | Same                                                                               | Same                | Same                          |
| Labelled clients, 10%                  | Different draw                                          | Different draw                                                                     | Different draw      | Different draw                |

Within a seed, all methods use the same labelled clients. The training, validation and test splits are identical for both seeds. For fine-tuning, random start and boosting on engineered features, one configuration per task and label budget serves both seeds. Models that use frozen embeddings were configured separately for each checkpoint. Stopping points and ensemble weights were chosen per seed. With 10% of the labels, a difference between seeds therefore mixes training randomness with the choice of clients, and the two cannot be separated.

### 4.4 Label budgets

The 10% setting uses all months of 10% of the training clients: 7,990 clients with about 700 new-product cases. Each seed draws different clients, and all methods receive the same draw. Only the classification task was run at both budgets.

The validation month was available in full at both budgets, for choosing settings and stopping points. Its 815 positive cases outnumber the roughly 700 in a 10% training set. The 10% setting therefore measures scarce *training* labels, not scarce labels overall.

### 4.5 Ensembles

Predictions are averaged as ranks (products) or on a logarithmic scale (counts). The weight of the second model was chosen on validation in steps of 0.1, separately per seed.

The two controls differ in how closely they are matched:

- **Boosting + random start** is trained on the same labelled clients as boosting + EventGPT, at both budgets.
- **Boosting + second boosting seed** is matched with all labels, where the two models differ only in their random seed. With 10% of the labels each seed also draws its own clients. The two draws share 833 of 7,990 clients, so the pair has seen 15,147 labelled clients, or 19% of the training clients. At this budget it is **not a strictly matched control for the total number of labels,** and its gain can come from averaging, from the extra labels, or from both.

### 4.6 Zero-shot prediction

*Zero-shot* means that no labels of the task were used to train or adjust the model. The question must correspond to a future event that the model can score.

For first use, two scores are reported:

- **Raw:** the probability that the next event is of the given kind.
- **Activity-adjusted:** the raw score multiplied by one plus the client's number of transactions in the last 30 days. The raw score concerns the *next* event, the target a whole *month*; the factor accounts for the number of events to expect. It is an added rule, not an output of the model. The paper introduced a scaling of this form after seeing its test scores. Here it was fixed before the test months were scored.

Simulation (Section 9) also uses no task labels.

### 4.7 Test lock and statistics

Settings, code, predictions and the headline comparisons were fixed before any test label was scored, and the fixed evaluation was run once. Two analyses were added afterwards from saved predictions, without new model runs: the matched comparison for inactive months (Section 9.3) and the test of the change between label budgets (Section 7.3). The simple-rule scores for simulated distributions without extreme rows (Section 9.2) were also computed afterwards. All are marked where they appear.

- **Seeds:** scores of trained models are the mean of two seeds (Section 4.3). The first-use score is the mean over two pretraining seeds. The next-event results and Sections 9.2 to 9.7 use one checkpoint.
- **Intervals:** 95%, from resampling clients, with the same draws for all methods: 1,000 resamples, 300 for first use and 500 for next event.
- **Not covered by the intervals:** variation between training runs. The intervals are also not corrected for the number of comparisons.
- **Extreme clients:** a few clients dominate the MAE. A secondary view leaves out client-months whose busiest month in the past year exceeded 196 transactions, the 99.9th percentile of the training data. The primary results include every client.
- **Reading:** an interval that includes zero is reported as inconclusive, not as evidence of no effect.

## 5. Reproduction of published results

**Product prediction with frozen embeddings,** mean ROC-AUC over the four products:

| Checkpoint      | [published] |     [reproduced] |
| --------------- | ----------: | ---------------: |
| `aligned-s42` |       0.786 |           0.7867 |
| `aligned-s43` |       0.788 | **0.7818** |
| `trx-oot-s42` |       0.790 |           0.7898 |
| `trx-oot-s43` |       0.788 |           0.7883 |

Three of four match within 0.001. `aligned-s43` is 0.006 lower, about one standard error of a single score. The cause is unknown. In this study it is used only for first use, as one of two averaged seeds.

**First use, zero-shot,** ROC-AUC of `aligned-s42`:

| Kind  | Cases | EventGPT [published] | EventGPT [reproduced] | Simple rule [published] | Simple rule [reproduced] |
| ----- | ----: | -------------------: | --------------------: | ----------------------: | -----------------------: |
| 48/31 |    59 |                0.906 |                 0.906 |                   0.882 |                    0.882 |
| 23/49 |   195 |                0.916 |                 0.916 |                   0.860 |                    0.860 |
| 26/28 |   252 |                0.823 |                 0.823 |                   0.833 |                    0.833 |
| 48/10 |   290 |                0.777 |                 0.777 |                   0.791 |                    0.791 |
| 50/19 |   770 |                0.906 |                 0.906 |                   0.811 |                    0.811 |

The simple rule is a Markov chain multiplied by recent activity. All values match to three decimals.

## 6. Pretrained capabilities

This section addresses question 2 (Section 6.2) and next-event prediction as a supporting analysis (Section 6.1). No task labels are used. All results come from the `aligned` weights: the test clients are unseen, but the test months are not out of time (Section 2.3).

### 6.1 Next event [new]

The model predicts the fields of each transaction from the history before it, and later fields also from earlier ones in the same event. The controls are frequency tables: the client's own past, transitions between event types, and overall frequencies. The strongest control is shown for each field. Test: 111,184 transactions of 4,732 clients.

| Measure                          | EventGPT | Best control | Difference              |
| -------------------------------- | -------: | -----------: | ----------------------- |
| Transaction type, top-1 accuracy |    53.1% |        52.6% | +0.5 points [0.2, 0.8]  |
| Transaction type, log loss       |    1.378 |        1.409 | -0.031 [-0.042, -0.016] |
| Time to the event, log loss      |    3.400 |        3.845 | -0.445 [-0.455, -0.436] |
| Amount range, log loss           |    2.647 |        2.805 | -0.157 [-0.166, -0.149] |

For the type, the control is a mixture of 90% client habits and 10% transitions, and EventGPT's advantage is small. It is larger for timing and amounts.

### 6.2 First use of a transaction kind [new]

**Who is counted.** A client who has already used a kind cannot use it for the first time. Only clients who can are scored. Including everyone inflates the score: the rule "has never used it" alone would reach 0.56.

**Which kinds.** Every kind with at least 200 first uses in the training folds, plus the five from the paper. 58 of them have at least 20 cases in the test.

![First use](reports/figures/first_use.png)

*Figure 1. Mean ROC-AUC per method, each kind weighted equally, with 95% intervals. The development period contains 65 kinds, the test 58.*

| Locked test                                     | 58 kinds, ROC-AUC    | 58 kinds, AP | Paper's kinds (4 of 5), ROC-AUC |
| ----------------------------------------------- | -------------------- | -----------: | ------------------------------- |
| EventGPT, raw                                   | 0.774 [0.767, 0.781] |        0.024 | 0.833 [0.802, 0.862]            |
| EventGPT, activity-adjusted                     | 0.793 [0.786, 0.800] |        0.028 | 0.852 [0.822, 0.877]            |
| Best simple rule: recent transitions x activity | 0.727 [0.717, 0.734] |        0.017 | 0.780 [0.744, 0.810]            |
| Activity only                                   | 0.693 [0.683, 0.700] |        0.008 | 0.735 [0.703, 0.767]            |

- **Raw score against the best simple rule:** +0.047 [0.038, 0.056], although the rule contains an activity factor and the raw score does not.
- **Activity-adjusted score against the best simple rule:** +0.067 [0.060, 0.074]. This is the more even comparison, since both use activity. It exceeds every simple rule on 54 of 58 kinds.
- **Effect of the adjustment:** +0.020 [0.016, 0.023].
- **Development and test agree:** 0.793 (raw) and 0.810 (adjusted) against 0.747 on February-September.
- **AP is low in absolute terms,** because first uses are rare.
- The fifth kind from the paper (48/31) had 16 test cases, below the minimum of 20.

**Relation to the paper.** The paper scores 74 kinds with a median ROC-AUC of 0.825 [published], counting all clients over twelve months. This study counts only clients who can still have a first use and reports means over three months, so the numbers are not comparable. Classifiers trained per kind were not evaluated here.

## 7. Downstream adaptation

This section addresses questions 1 and 3, and compares EventGPT with gradient boosting and simple rules. All results are [new].

### 7.1 Scores on the locked test

| Method                 |      Count, MAE | Count, MAE without extreme clients |      Product, AP | Product, ROC-AUC |  Product 10%, AP | Product 10%, ROC-AUC |
| ---------------------- | --------------: | ---------------------------------: | ---------------: | ---------------: | ---------------: | -------------------: |
| Simple rule            |           4.738 |                              4.540 |           0.0178 |            0.649 |           0.0178 |                0.649 |
| Boosting, engineered   |           4.582 |                    **4.200** | **0.0420** |  **0.781** |           0.0294 |      **0.763** |
| Boosting, token counts |           4.592 |                              4.367 |           0.0403 |            0.777 |           0.0292 |                0.753 |
| Frozen EventGPT        |           4.596 |                              4.325 |           0.0357 |            0.766 |           0.0265 |                0.748 |
| Fine-tuned EventGPT    | **4.489** |                              4.306 |           0.0404 |            0.770 | **0.0331** |                0.752 |
| Random start           |           4.575 |                              4.365 |           0.0391 |            0.764 |           0.0228 |                0.716 |

*Product 10%: trained with 10% of the clients. Bold marks the best score per column among single models, not a statistical finding. Hybrid models follow in Section 8.*

![Main differences](reports/figures/headline_differences.png)

*Figure 2. The headline comparisons fixed before test scoring. Values to the right favour the first-named method. Count differences are shown as reductions in error.*

| Difference                | Count, MAE (negative is better)   | Product, AP                          | Product 10%, AP                      |
| ------------------------- | --------------------------------- | ------------------------------------ | ------------------------------------ |
| Fine-tuned - random start | **-0.086** [-0.134, -0.054] | +0.0013 [-0.0063, 0.0092]            | **+0.0102** [0.0039, 0.0185]   |
| Fine-tuned - frozen       | -0.107 [-0.331, 0.016]            | +0.0047 [-0.0013, 0.0117]            | **+0.0066** [0.0017, 0.0139]   |
| Fine-tuned - boosting     | -0.093 [-0.518, 0.135]            | -0.0016 [-0.0086, 0.0065]            | +0.0037 [-0.0024, 0.0112]            |
| Frozen - boosting         | +0.013 [-0.191, 0.134]            | **-0.0063** [-0.0125, -0.0003] | -0.0029 [-0.0083, 0.0016]            |
| Random start - boosting   | -0.007 [-0.392, 0.201]            | -0.0029 [-0.0106, 0.0055]            | **-0.0065** [-0.0119, -0.0014] |

*Bold: the interval excludes zero. Boosting is the engineered version.*

### 7.2 Frozen embeddings and fine-tuning

- **Classification:** fine-tuning improves on the frozen model with 10% of the labels (+0.0066 AP). With all labels the estimate is also positive, but inconclusive.
- **Regression:** the difference is inconclusive over all clients. Without extreme clients fine-tuning is slightly better: -0.019 MAE [-0.032, -0.003].
- **Against the paper:** its single fine-tuning run left the mean ROC-AUC unchanged at 0.788 [published]. The full-label result here is consistent with that. The gain at 10% is an additional observation, with a different target, inputs and measure.

### 7.3 Pretraining and the number of labels

![Label budgets](reports/figures/label_budget.png)

*Figure 3. New-product prediction at two label budgets. Dots are means of two seeds with 95% intervals over clients; ticks below them are the individual seeds. The right panel shows paired differences, which are more precise than a comparison of the separate intervals on the left.*

| Product, AP                   | 10%, seed 0 | 10%, seed 1 | 100%, seed 0 | 100%, seed 1 |
| ----------------------------- | ----------: | ----------: | -----------: | -----------: |
| Fine-tuned EventGPT           |      0.0321 |      0.0340 |       0.0387 |       0.0421 |
| Random start                  |      0.0230 |      0.0227 |       0.0391 |       0.0392 |
| Boosting, engineered          |      0.0258 |      0.0330 |       0.0419 |       0.0422 |
| *Fine-tuned - random start* | *+0.0091* | *+0.0113* |  *-0.0003* |  *+0.0029* |
| *Fine-tuned - boosting*     | *+0.0064* | *+0.0010* |  *-0.0031* |  *-0.0001* |

- **Pretraining against random start:** the gain at 10% appears in both seeds. At 100% it is small and changes sign between seeds.
- **Change between budgets:** the gain is larger at 10% than at 100% by **0.0090 AP [0.0013, 0.0180]**. This direct comparison was added after test scoring.
- **Pretrained network against boosting:** inconclusive at both budgets. At 10% the two boosting seeds, which draw different clients, differ by 0.007. The change between budgets is also inconclusive: +0.0053 [-0.0017, 0.0134].
- **ROC-AUC gives a different order.** At 10%, pretraining improves on random start here too (+0.036 [0.020, 0.051]), but boosting has the highest value. At 100%, boosting is ahead of fine-tuned EventGPT by 0.012 [0.002, 0.022]. AP emphasises the top of the ranking, ROC-AUC the whole of it.

**Limits of this result.** Two budgets do not describe a learning curve, and they do not show where the gain disappears. Two seeds give little information on training variation. All validation labels were available at both budgets, so the result concerns scarce training labels only.

### 7.4 Transaction counts and extreme clients

| Count, MAE           | Seed 0 | Seed 1 |
| -------------------- | -----: | -----: |
| Fine-tuned EventGPT  |  4.525 |  4.454 |
| Random start         |  4.665 |  4.485 |
| Boosting, engineered |  4.670 |  4.495 |

The pretrained network has a lower error than the random start in both seeds. The seeds of one method differ by up to 0.18, more than most differences between methods.

The comparison with boosting depends on a few clients. Without 312 of the 60,984 client-months:

- fine-tuned EventGPT is **0.106 MAE worse** than boosting [0.081, 0.135];
- pretraining still improves on random start: -0.059 [-0.068, -0.049].

By activity, fine-tuned EventGPT has the lower error only for clients without transactions in the last month and for those with more than 100 ([Appendix C](#appendix-c-results-by-activity-and-by-product)).

### 7.5 Clients whose activity drops

A secondary analysis ranks clients by the risk that their activity falls below half of its three-month median. It covers 33,760 client-months with a median of at least 5, of which 8.4% show such a drop. No interval was computed.

| Method               | ROC-AUC |
| -------------------- | ------: |
| Frozen EventGPT      |   0.800 |
| Fine-tuned EventGPT  |   0.795 |
| Random start         |   0.783 |
| Boosting, engineered |   0.768 |
| Last month           |   0.704 |

The neural models rank these clients somewhat better than boosting. The random start accounts for about half of that difference.

## 8. Hybrid models

This section addresses question 4. All results are [new].

### 8.1 Averaged predictions

| Method                           |      Count, MAE | Count, MAE without extreme clients |      Product, AP |  Product 10%, AP | Product 10%, ROC-AUC |
| -------------------------------- | --------------: | ---------------------------------: | ---------------: | ---------------: | -------------------: |
| Boosting alone                   |           4.582 |                              4.200 |           0.0420 |           0.0294 |                0.763 |
| + second boosting seed (control) |           4.629 |                              4.196 |           0.0422 | **0.0317** |      **0.774** |
| + random start (control)         |           4.489 |                              4.157 |           0.0422 |           0.0290 |                0.763 |
| + frozen EventGPT                | **4.425** |                    **4.151** |           0.0435 |           0.0287 |                0.768 |
| + fine-tuned EventGPT            |           4.473 |                              4.154 | **0.0443** |           0.0315 |                0.771 |

*With 10% of the labels, the second boosting seed was trained on other clients than the first. That row therefore uses 19% of the training clients, the others 10%.*

| Difference                                                | Count, MAE                        | Product, AP               | Product 10%, AP           |
| --------------------------------------------------------- | --------------------------------- | ------------------------- | ------------------------- |
| Boosting + fine-tuned - boosting                          | **-0.109** [-0.209, -0.051] | +0.0022 [-0.0011, 0.0072] | +0.0021 [-0.0022, 0.0056] |
| Boosting + random start - boosting                        | **-0.093** [-0.169, -0.049] | +0.0002 [-0.0010, 0.0014] | -0.0004 [-0.0027, 0.0023] |
| Boosting + second seed - boosting                         | +0.046 [-0.015, 0.157]            | +0.0002 [-0.0009, 0.0012] | +0.0024 [-0.0002, 0.0050] |
| **Boosting + fine-tuned - boosting + random start** | -0.016 [-0.043, 0.001]            | +0.0021 [-0.0008, 0.0064] | +0.0025 [-0.0015, 0.0063] |

- **Counts:** combining helps, but most of the gain does not require pretraining: the random-start network gives 0.093 of the 0.109. Averaging two boosting models does not lower the error, so averaging as such does not explain the gain. Without extreme clients the two combinations are practically equal: -0.003 [-0.007, 0.002].
- **New products, all labels:** inconclusive. The test can reliably detect differences of about 0.004 to 0.005 AP for these ensembles; the estimates are near 0.002.
- **New products, 10% of the labels:** inconclusive on AP, also against the control with the same labelled clients (+0.0025). The second boosting seed gives a similar estimate to EventGPT (+0.0024 against +0.0021), but with more labelled clients. The two are not comparable at an equal number of labels.
- **On ROC-AUC at 10%,** boosting + EventGPT is ahead of boosting + random start by 0.008 [0.001, 0.015]. The second boosting seed also raises ROC-AUC, by 0.011 [0.009, 0.012], with the same reservation.

### 8.2 Embeddings as additional features

Two further designs give the embedding to boosting as input:

| Design                                           | Compared with                         | Count, MAE                        | Product, AP               | Product 10%, AP           |
| ------------------------------------------------ | ------------------------------------- | --------------------------------- | ------------------------- | ------------------------- |
| Engineered features + compressed embedding       | the same with compressed token counts | -0.055 [-0.170, 0.008]            | -0.0012 [-0.0049, 0.0019] | -0.0005 [-0.0041, 0.0032] |
| Token counts + embedding, averaged with boosting | the same without the embedding        | **-0.044** [-0.061, -0.033] | 0 (weight 0 in both)      | 0.0000 [-0.0036, 0.0033]  |

The embedding adds a small gain for counts in the second design. For new products neither design shows a gain. The paper likewise reports that embeddings used as features inside the table leave its product scores unchanged or lower [published].

### 8.3 Relation to the published ensemble

The paper finds a gain of 0.007 to 0.016 mean ROC-AUC that it attributes to EventGPT, over five test folds [published]. This study does not contradict that result, and does not repeat it. It uses one test fold, one combined target and AP as the main measure. It also averages boosting with EventGPT alone, whereas the published ensemble adds profile fields and token counts to the EventGPT side. In ROC-AUC with all labels, boosting + fine-tuned EventGPT exceeds boosting + random start by 0.002 [-0.001, 0.004].

## 9. Generative modelling

This section addresses question 5. All results are [new] unless marked. Each client-month is simulated 16 times, event by event, up to 400 events. Clients without any history are not simulated; the forecast sample uses the simple rule for them. Two samples of the locked test were used. The clients are unseen in both; only the forecast sample is also out of time (Section 2.3):

| Sample             | Client-months | Checkpoint              | Out of time | Used for                                                           |
| ------------------ | ------------: | ----------------------- | ----------- | ------------------------------------------------------------------ |
| Forecast sample    |        10,000 | `trx-oot`, both seeds | yes         | Comparison with trained models (9.1)                               |
| Reliability sample |         2,000 | `aligned-s42`         | no          | Intervals, inactivity, composition, rare kinds, examples (9.2-9.7) |

### 9.1 Count forecasts

| Forecast sample          | MAE               | MAE without 44 extreme rows |
| ------------------------ | ----------------- | --------------------------- |
| Simulation, median of 16 | 5.50 [4.69, 6.90] | 4.75 [4.60, 4.93]           |
| Last month repeated      | 4.76 [4.56, 4.97] | 4.64 [4.47, 4.83]           |
| Fine-tuned EventGPT      | 4.45 [4.23, 4.69] | 4.28 [4.13, 4.44]           |
| Boosting, engineered     | 4.69 [4.15, 5.63] | 4.16 [4.01, 4.31]           |

- The simulation's error is 0.81 higher than that of boosting [0.49, 1.36].
- Against repeating last month the difference is +0.74 [-0.00, 2.12]. Without extreme rows it is +0.11 [0.01, 0.20].
- One client-month accounts for 12% of the simulation's absolute error.

### 9.2 Distribution and intervals

| Reliability sample            | 80% interval: covered | 80% interval: mean width | 50% interval: covered | CRPS, all rows | CRPS without 12 extreme rows |
| ----------------------------- | --------------------: | -----------------------: | --------------------: | -------------: | ---------------------------: |
| Simulation                    |         **76%** |                     12.7 |                   54% |           7.36 |               **3.85** |
| Poisson, client's 90-day rate |                   65% |                      7.5 |                   46% | **4.41** |                         4.17 |
| Client's last six months      |                   60% |                      9.3 |                   49% |           4.49 |                         4.27 |

*CRPS measures the error of a whole predicted distribution; lower is better. The baselines without extreme rows were computed after test scoring. No intervals were computed for this table.*

The simulated 80% intervals are slightly too narrow, but closest to their target. They are also the widest. On CRPS the order depends on 12 extreme client-months.

![Simulated months](reports/figures/simulation.png)

*Figure 4. Reliability sample. Left: predicted probability of an inactive month against the observed share, for the simulation (calculated approximation, limited to 0-1) and the Poisson rule (exact). Right: share of actual counts inside the predicted intervals.*

### 9.3 Inactive months

20.1% of the client-months in the reliability sample have no transactions. The probability of such a month can be obtained in two ways, and the two must not be mixed when methods are compared:

- **Sampled:** the share of the 16 simulated months without a transaction. For the Poisson rule, 16 random draws.
- **Calculated:** from the probabilities themselves. The Poisson rule has an exact formula. For the simulation the value is an **approximation:** one minus the summed chances of a first transaction, averaged over the 16 paths. That sum can exceed one on a path. With only 16 paths, the result is not guaranteed to lie between 0 and 1.

The approximation falls below zero for 393 of the 2,000 client-months. It is therefore reported both as computed and limited to 0-1. Limiting it makes the values usable as probabilities, but it remains an approximation and raises the mean prediction from 0.185 to 0.207 (observed: 0.201).

| Same 2,000 client-months      | Brier score (lower is better)     | ROC-AUC                        |
| ----------------------------- | --------------------------------- | ------------------------------ |
| *Sampled*                   |                                   |                                |
| Simulation                    | 0.0758 [0.0676, 0.0843]           | 0.932 [0.919, 0.946]           |
| Poisson, client's 90-day rate | 0.0731 [0.0639, 0.0823]           | 0.932 [0.917, 0.946]           |
| *Calculated*                |                                   |                                |
| Simulation, as computed       | 0.0790 [0.0721, 0.0869]           | 0.935 [0.921, 0.948]           |
| Simulation, limited to 0-1    | 0.0741 [0.0669, 0.0814]           | 0.934 [0.921, 0.948]           |
| Poisson, client's 90-day rate | **0.0712** [0.0625, 0.0799] | **0.947** [0.936, 0.958] |
| *Other references*          |                                   |                                |
| Client's last six months      | 0.0794 [0.0712, 0.0883]           | 0.923 [0.908, 0.937]           |
| Last 30 days repeated         | 0.0900 [0.0773, 0.1024]           | 0.854 [0.832, 0.876]           |
| Constant at the observed rate | 0.1606 [0.1499, 0.1718]           | 0.500                          |

| Simulation - Poisson       | Brier score                     | ROC-AUC                           |
| -------------------------- | ------------------------------- | --------------------------------- |
| Sampled                    | +0.003 [-0.003, 0.009]          | 0.000 [-0.011, 0.012]             |
| Calculated, limited to 0-1 | +0.003 [-0.002, 0.008]          | **-0.013** [-0.023, -0.002] |
| Calculated, as computed    | **+0.008** [0.003, 0.013] | **-0.012** [-0.023, -0.002] |

The simulation identifies inactive months far better than a constant, but **not better than the Poisson rule**. With matching calculations the Brier scores show no clear difference, and the Poisson rule ranks slightly better on the calculated version. The higher Brier score of the simulation as computed, 0.079, comes from the values below zero.

This comparison was added after test scoring. The paper reports a similar pattern: on its inactivity target, simulated months score 0.846, the days since the last transaction 0.842 and recent activity 0.884 [published].

**Calibration.** The simulation predicts too much inactivity at low probabilities: 24% predicted against 11% observed in one group. Above 40% it mostly predicts too little. The Poisson rule shows roughly the opposite pattern (Figure 4).

### 9.4 Composition and validity

- **Mix of transactions:** a simulated month shares 0.46 of its transactions with the real month, by kind. Repeating the client's last month gives 0.56 and Poisson draws from recent history 0.52. The paper reports 0.459, 0.545 and 0.506 [published].
- **Malformed events:** 8% of 45,780 checked events break the expected token order, almost all of them location events. Transactions are nearly always valid.
- **Path limit:** 0.13% of the paths in the reliability sample and 0.01% in the forecast sample reach 400 events.

### 9.5 Extreme clients

| Reliability sample, MAE | All 2,000 rows | Without 12 extreme rows |
| ----------------------- | -------------: | ----------------------: |
| Simulation, median      |           8.62 |                    5.10 |
| Last month repeated     |           5.34 |                    5.00 |
| Boosting, engineered    |           6.92 |                    4.67 |

One client-month with 7,141 transactions causes 39% of the simulation's total error, because paths stop at 400 events. Without extreme rows the simulation's difference from repeating last month is +0.10 [-0.10, 0.32].

### 9.6 Rare transaction kinds

Simulated months can also score first use. First uses are too rare in the random sample, so up to 100 real first uses per kind were simulated and compared with the clients of the reliability sample who can still have one.

| Kind  | Cases | Simulated month, summed probabilities | Simulated month, share of paths | One-step, raw | One-step x activity | Simulated - one-step x activity |
| ----- | ----: | ------------------------------------: | ------------------------------: | ------------: | ------------------: | ------------------------------- |
| 48/31 |    16 |                                 0.863 |                           0.531 |         0.873 |               0.871 | -0.008 [-0.036, 0.011]          |
| 23/49 |    54 |                                 0.919 |                           0.698 |         0.909 |               0.918 | 0.000 [-0.008, 0.010]           |
| 26/28 |    86 |                                 0.842 |                           0.581 |         0.802 |               0.822 | **+0.020** [0.006, 0.034] |
| 48/10 |   100 |                                 0.788 |                           0.641 |         0.756 |               0.777 | +0.011 [-0.006, 0.028]          |
| 50/19 |   100 |                                 0.933 |                           0.852 |         0.912 |               0.917 | **+0.016** [0.006, 0.026] |

*ROC-AUC. In this table only, activity is counted over 90 days.*

Summing probabilities along the simulated month improves on the raw one-step score for three of five kinds, and on the activity-adjusted score for two. Counting how many of 16 paths contain a rare kind works poorly.

### 9.7 Representative examples

**Selection.** The examples follow a fixed rule. The reliability sample, without extreme rows, is grouped by the client's transactions in the last month. Within each group, *typical* is the client-month with the median absolute error of the simulated median, and *poor* the one at the 95th percentile. Ties go to the first row.

| Transactions last month | Example | Last month | **Actual** | Simulated median (10-90%) | Boosting |
| ----------------------- | ------- | ---------: | ---------------: | ------------------------- | -------: |
| 1-5                     | typical |          3 |      **2** | 3 (1-5)                   |      2.0 |
| 1-5                     | poor    |          2 |      **2** | 8.5 (3-19)                |      2.3 |
| 6-15                    | typical |          6 |      **1** | 4 (1-6)                   |      3.1 |
| 6-15                    | poor    |          8 |     **18** | 5.5 (3-11)                |      8.4 |
| 16-40                   | typical |         24 |     **17** | 22 (18-30)                |     22.8 |
| 16-40                   | poor    |         29 |     **14** | 33.5 (27-42)              |     30.9 |
| 41-100                  | typical |         42 |     **59** | 49.5 (43-60)              |     48.0 |
| 41-100                  | poor    |         71 |     **92** | 48 (37-64)                |     86.1 |
| over 100                | typical |        101 |     **95** | 109 (94-130)              |    104.6 |
| over 100                | poor    |        104 |     **60** | 112 (61-378)              |     66.2 |

The rule also yields two examples without transactions in the last month: 0 actual against a simulated median of 0 (typical), and 4 against 1.5 (poor).

The examples illustrate the size of the errors. They were selected by the simulation's error, so they do not support a comparison with boosting.

## 10. Sensitivity analysis

### 10.1 History length [new]

Frozen EventGPT was evaluated with shorter histories. The settings were chosen at 2,048 tokens and reused.

![History length](reports/figures/history_length.png)

*Figure 5. Frozen EventGPT with 256 to 2,048 tokens of history, on validation and locked test, with 95% intervals.*

| 2,048 tokens against | Count, MAE                        | Product, AP               | Product 10%, AP           |
| -------------------- | --------------------------------- | ------------------------- | ------------------------- |
| 256                  | -0.084 [-0.204, 0.130]            | -0.0012 [-0.0063, 0.0043] | -0.0009 [-0.0046, 0.0025] |
| 512                  | -0.078 [-0.135, 0.016]            | -0.0006 [-0.0060, 0.0035] | -0.0011 [-0.0040, 0.0016] |
| 1,024                | **-0.053** [-0.104, -0.021] | +0.0007 [-0.0016, 0.0037] | +0.0006 [-0.0010, 0.0024] |

On validation, longer histories helped both tasks: 2,048 against 256 tokens gave +0.0036 AP [0.0002, 0.0079] with all labels. The test confirms only the small gain for counts over 1,024 tokens. Even at 2,048 tokens, 41% of the test histories are cut. The paper finds no gain in its product score from 4,096 or 8,192 tokens [published].

### 10.2 From validation to test [new]

| Difference                                                   | Validation: same clients, September | Diagnostic: new clients, September | Test: new clients, October-December |
| ------------------------------------------------------------ | ----------------------------------- | ---------------------------------- | ----------------------------------- |
| Count: fine-tuned - random start                             | -0.159 [-0.360, -0.041]             | -0.064 [-0.100, -0.034]            | -0.086 [-0.134, -0.054]             |
| Count: fine-tuned - boosting                                 | +0.113 [0.072, 0.151]               | -0.090 [-0.480, 0.133]             | -0.093 [-0.518, 0.135]              |
| Count: boosting + fine-tuned - boosting + random start       | -0.048 [-0.117, -0.008]             | -0.012 [-0.032, 0.004]             | -0.016 [-0.043, 0.001]              |
| Product 10%: fine-tuned - random start                       | +0.0094 [0.0065, 0.0134]            | +0.0103 [0.0029, 0.0252]           | +0.0102 [0.0039, 0.0185]            |
| Product 10%: boosting + fine-tuned - boosting                | +0.0046 [0.0018, 0.0079]            | +0.0074 [0.0004, 0.0163]           | +0.0021 [-0.0022, 0.0056]           |
| Product 10%: boosting + fine-tuned - boosting + random start | +0.0046 [0.0017, 0.0079]            | +0.0073 [-0.0001, 0.0155]          | +0.0025 [-0.0015, 0.0063]           |

The gain of pretraining with 10% of the labels is stable over new clients and later months. The ensemble gains are not: they were clear on validation and are inconclusive on the test. Ensemble weights were chosen on validation, which favours those scores. These models start from `trx-oot`, so the last column is both a new-client and an out-of-time evaluation. The two September columns contain different clients, and the diagnostic split has only 198 new-product cases.

### 10.3 Variation between training runs

Repeating the same count pilot with different random draws during training moved its validation error by 0.10 to 0.12 MAE. That is as large as several differences in Section 7.

## 11. Summary of findings

| Question                                                                                                  | Finding on the locked test                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| --------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1. Does pretraining improve classification performance, particularly when labelled data is limited?       | Yes with 10% of the labels: +0.010 AP over a random start. With all labels the difference is +0.001 and inconclusive. The change between budgets is 0.009 [0.001, 0.018], tested after test scoring, over two budgets and two seeds, with all validation labels available. Fine-tuning is better than frozen embeddings with 10% of the labels; with all labels the difference is inconclusive. No advantage over boosting is established at either budget; on ROC-AUC with all labels, boosting is ahead by 0.012 [0.002, 0.022] |
| 2. Can the pretrained model predict first-time client behaviour without task-specific training?           | Yes, better than simple rules: ROC-AUC 0.774 raw and 0.793 activity-adjusted, against 0.727 for the best simple rule                                                                                                                                                                                                                                                                                                                                       |
| 3. Does pretraining improve regression performance, and how do frozen embeddings and fine-tuning compare? | Pretraining lowers the count error (-0.086 MAE). Fine-tuning against frozen embeddings is inconclusive over all clients. No advantage over boosting is established; boosting is better for all but extreme clients. Counts were not tested with 10% of the labels                                                                                                                                                                                          |
| 4. Does EventGPT complement gradient boosting beyond the benefits of model ensembling?        | Not established. Most of the count gain does not require pretraining, and the product gain is inconclusive                                                                                                                                                                                                                                                                                                                                                 |
| 5. How accurate and well calibrated are generative forecasts of future client behaviour?                  | Point forecasts are less accurate than boosting. The 80% intervals cover 76%, more than simple rules, and are wider. Inactive months are predicted about as well as by a Poisson rule, or slightly worse                                                                                                                                                                                                                                                   |

| Supporting analysis              | Finding                                                                          |
| -------------------------------- | -------------------------------------------------------------------------------- |
| Reproduction of published scores | Three of four checkpoints match within 0.001 ROC-AUC; the fourth is 0.006 lower  |
| Next-event prediction            | A small advantage over client habits for the type, larger for timing and amounts |
| History length                   | No clear improvement from 256 to 2,048 tokens on the locked test                 |

Questions 1, 3 and 4 were tested on unseen clients in months after the pretraining data. Question 2, next-event prediction, and question 5 except for the point forecasts, were tested on unseen clients only.

## 12. Limitations

**Statistical**

- The test contains 524 new-product cases. Differences below about 0.004 to 0.009 AP, depending on the comparison, cannot be detected reliably.
- Each model was trained with two seeds. The intervals do not include training variation, which is considerable for counts and for boosting with few labels.
- Many comparisons were made without correction. Secondary findings call for particular caution.
- Two analyses and one set of simple-rule scores were added after the test had been scored (Section 4.7).

**Methodological**

- Learning rates came from single short runs. For the random start with all labels, the lowest rate tested was the best, so these models may be understated and the effect of pretraining overstated. With 10% of the labels, the pilots for the random start were unstable: the selected rate scored 0.026 AP in its first pilot and 0.020 in a repeat with the faster implementation.
- The final count runs scored worse on validation than the shorter pilots. A shorter schedule might suit EventGPT better; this was not tested.
- In one pretrained new-product run the validation score collapsed briefly and recovered. The selected checkpoint precedes the dip.
- Validation shares its clients with training, and was also used for stopping, configurations and ensemble weights. Its labels were not reduced in the 10% setting.
- With 10% of the labels there is no averaging control with the same total number of labels as boosting + EventGPT that also gives its second model real weight. The random-start network received a weight of 0.0 and 0.1, and the second boosting seed brings other labelled clients.
- The calculated probability of an inactive month is an approximation for the simulation (Section 9.3).
- The boosting models had no location features and no past product purchases. Stronger baselines are possible.

**Data and scope**

- The study covers one public dataset from one bank. EventGPT was also pretrained on this dataset, on other clients.
- The vocabulary was built on the full period of the pretraining clients. For the supervised comparisons the test is therefore close to out of time, not strictly so.
- The `aligned` checkpoints were pretrained on other clients' events from the test months. First use, next event and the reliability sample are evaluations on unseen clients, not out of time. The paper compares pretraining with and without this overlap for its product scores, 0.793 against 0.789 [published]; this study made no such comparison.
- The vocabulary consists of this bank's codes. The paper states that the weights do not carry over to another institution [published]; transfer was not studied here.
- Fraud, credit risk, fairness, privacy and operation in production were not evaluated.

## 13. Reproducibility

- **Code and settings:** this repository contains the experiment code, a stage runner and the [settings of the final runs](configs/final_runs.json). EventGPT, its weights and MBD-mini are downloaded at fixed versions.
- **Results:** the aggregate scores and intervals of Sections 6 to 10 are in [reports/results.csv](reports/results.csv) and [reports/results/](reports/results). The reproduced scores of Section 5 are listed only in this report; the `published` stage computes them. The figures are generated from these files.
- **Models:** no fine-tuned weights are released. The `finetune` stage recreates them. If you need the weights, please contact the author of this work.
- **Test lock:** scoring refuses to run if the code, the settings or a prediction changed after the lock ([data and splits](docs/data_and_splits.md)).
- **Time:** the stages add up to about 26 hours on the machine used here. The settings search and benchmarks are not included ([Appendix D](#appendix-d-compute)).
- **Randomness:** training is not bit-reproducible. A repeated run should agree within the variation described in Section 10.3.
- **Environment:** one NVIDIA DGX Spark, Python 3.12, PyTorch 2.12 in NVIDIA's container, LightGBM 4.7. Engineering details are in the [compute note](docs/compute_note.md).

## References

1. D. Burakov. *EventGPT: Next-Event Pretraining on Banking Customer Histories.* 2026. [arXiv:2611.03302](https://arxiv.org/abs/2611.03302). [Code](https://github.com/deburky/EventGPT), [weights](https://huggingface.co/deburky/EventGPT).
2. D. Mollaev et al. *Multimodal Banking Dataset: Understanding Client Needs through Event Sequences.* 2024. [arXiv:2409.17587](https://arxiv.org/abs/2409.17587). [MBD-mini](https://huggingface.co/datasets/ai-lab/MBD-mini).
3. *PRAGMA* (Revolut). [arXiv:2604.08649](https://arxiv.org/abs/2604.08649).
4. *nuFormer* (Nubank). [arXiv:2507.23267](https://arxiv.org/abs/2507.23267).
5. *TransactionGPT* (Visa). [arXiv:2511.08939](https://arxiv.org/abs/2511.08939).

## Appendix A. Settings

**Learning rates of the final runs**

| Task                   | Pretrained |         Random start | Range tested, pretrained | Range tested, random start |
| ---------------------- | ---------: | -------------------: | ------------------------ | -------------------------- |
| Count                  |       3e-4 | 3e-5 (lowest tested) | 3e-5 to 1e-3             | 3e-5 to 6e-4               |
| Product, all labels    |       3e-5 | 3e-5 (lowest tested) | 1e-5 to 3e-4             | 3e-5 to 6e-4               |
| Product, 10% of labels |     5.5e-5 |                 6e-4 | 3e-5 to 3e-4             | 1e-4 to 1.2e-3             |

**Shared training settings**

| Setting                           | Value                                                                    |
| --------------------------------- | ------------------------------------------------------------------------ |
| Optimiser                         | AdamW, weight decay 0.01, gradient norm limited to 1                     |
| Learning rate of the output layer | 1e-3                                                                     |
| First 500 steps                   | output layer only                                                        |
| Batch                             | 64 client-months, up to 2,048 tokens each                                |
| Loss                              | counts: absolute error on log(1 + count); products: binary cross-entropy |

**Weight of the second model in the ensembles** (seed 0, seed 1)

| Boosting +          | Count    | Product  | Product 10% |
| ------------------- | -------- | -------- | ----------- |
| Fine-tuned EventGPT | 0.2, 0.5 | 0.1, 0.4 | 0.7, 0.5    |
| Frozen EventGPT     | 0.4, 0.4 | 0.3, 0.4 | 0.3, 0.5    |
| Random start        | 0.2, 0.3 | 0.0, 0.1 | 0.0, 0.1    |

For new products, validation gave the random-start network almost no weight. That control is therefore close to boosting alone. With all labels, the second boosting seed is the more informative reference. With 10% of the labels it is not strictly matched, because it brings additional labelled clients (Section 4.5).

## Appendix B. Methodological decisions

All decisions were taken before test scoring, except the last.

1. **MAE is the main measure for counts.** On validation, one client-month causes 98% of the squared error of a last-month forecast.
2. **Neural count models start from recent activity,** as boosting does. One validation client has 57,578 transactions in a month. Without a common starting point, that row alone could decide the comparison.
3. **The final runs use a faster implementation of the same network.** Outputs and gradients were compared with the original, also with dropout. Pretrained and random-start runs use the same implementation.
4. **The learning-rate search was extended once and then stopped.** Repeated runs differed by more than the gains a further round would have looked for. Two groups, the random start for counts and for products with all labels, still had their best rate at the edge of the range.
5. **Count forecasts by simulation use a random sample** of 10,000 test client-months, because simulating all of them would take too long. The trained models were scored on the same rows.
6. **The view without extreme clients** was added to the simulation comparison after the validation forecasts and before the lock.
7. **After test scoring,** two analyses were added from saved predictions: the matched baselines for inactive months and simulated distributions, and the change between label budgets. An earlier version of the inactivity analysis compared the simulation only with a constant.

## Appendix C. Results by activity and by product

**Count, MAE by number of transactions in the last month** (no intervals computed)

| Last month | Client-months |       Boosting |      Fine-tuned | Random start | Boosting + fine-tuned | Last month repeated |
| ---------- | ------------: | -------------: | --------------: | -----------: | --------------------: | ------------------: |
| 0          |        13,309 |           0.78 |  **0.59** |         0.60 |                  0.70 |                0.60 |
| 1-5        |        15,594 |           1.90 |            1.91 |         1.97 |        **1.86** |                2.07 |
| 6-15       |        12,144 | **3.75** |            3.98 |         4.05 |                  3.77 |                4.34 |
| 16-40      |        12,699 |           6.38 |            6.63 |         6.72 |        **6.35** |                7.15 |
| 41-100     |         6,480 |          11.84 |           12.26 |        12.42 |       **11.73** |               12.72 |
| over 100   |           758 |          47.75 | **31.89** |        33.40 |                 42.32 |               34.36 |

**ROC-AUC per product, for models trained on "any product"** (no intervals computed)

| Product | Test cases | Boosting | Fine-tuned | Random start | Boosting, 10% | Fine-tuned, 10% | Random start, 10% |
| ------- | ---------: | -------: | ---------: | -----------: | ------------: | --------------: | ----------------: |
| 1       |        197 |    0.751 |      0.740 |        0.731 |         0.734 |           0.723 |             0.704 |
| 2       |         36 |    0.799 |      0.785 |        0.780 |         0.756 |           0.752 |             0.743 |
| 3       |        177 |    0.772 |      0.769 |        0.757 |         0.762 |           0.747 |             0.689 |
| 4       |        134 |    0.817 |      0.792 |        0.798 |         0.791 |           0.785 |             0.745 |

## Appendix D. Compute

| Step                                                              |            Hours |
| ----------------------------------------------------------------- | ---------------: |
| 12 final training runs                                            |             14.2 |
| Learning-rate search: 18 pilots, 12 extension and control runs    |             15.4 |
| 2 further control runs                                            |              1.2 |
| Embeddings, simulation, history length, published and test scores |          about 8 |
| Benchmarks, checks, start-up of runs                              |          about 2 |
| **Scheduled GPU jobs**                                            |         **40.7** |
| Boosting on the CPU, in parallel                                  |              3.6 |

Everything ran on one NVIDIA DGX Spark (GB10). Training used at most 2.9 GB of GPU memory. The study includes 48 small models on frozen embeddings and 54 boosting models. No final run failed. Speed measurements and recovery of long runs are covered in the [compute note](docs/compute_note.md).
