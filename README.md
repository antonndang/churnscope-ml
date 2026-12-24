# ChurnScope · Bank customer retention

[![Validation](https://github.com/antonndang/churnscope-ml/actions/workflows/validation.yml/badge.svg?branch=main)](https://github.com/antonndang/churnscope-ml/actions/workflows/validation.yml)
[Notebook](ChurnScope.ipynb) · [Download interactive report](https://github.com/antonndang/churnscope-ml/raw/refs/heads/main/reports/index.html) · [Metrics](reports/metrics.json) · [Data guide](DATA.md)

**If a retention team can review 200 out of 2,000 customers, how many exits would it find?** Ranking by the model score identifies 169 observed exits. Random selection would find about 41 in expectation. The other 31 flagged customers stayed, and 238 exits fall outside that budget.

![Cumulative gains for the held-out bank data](reports/capture.svg)

## Try the analysis in two minutes

Open [the notebook](ChurnScope.ipynb) on GitHub to see the saved outputs without installing anything. For a local demo, open [reports/index.html](reports/index.html) in a browser after cloning the repository. Move the slider from 10% to 20%. Reviewing 200 more customers finds 87 more exits and adds 113 false alarms.

To check the arithmetic without downloading either dataset, run `python3 review.py --recall 0.60` from the project root. It reads [the published test results](reports/metrics.json) using only the Python standard library. The smallest tested budget meeting that target is 400 reviews.

## Where the data came from

| Sample | Source | How it was used |
| --- | --- | --- |
| 10,000 customers | `Churn_Modelling.csv` ([source and checksum](DATA.md)). [Churn Modelling on Kaggle](https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling) is a public reference for the same schema. | 8,000 rows for development and 2,000 for testing |
| 165,034 synthetic rows | [Kaggle Playground Series S4E1](https://www.kaggle.com/competitions/playground-series-s4e1/data), labeled training file from a [public mirror](https://github.com/aaronteork/kaggle-binary_classification_bank_churn/blob/911becd02278325cfaeaaeb8bb55e79bb9635a66/data/train.csv) | 13,415 rows retained for a separate training experiment |

The [data notes](DATA.md) include file fingerprints, filtering rules and download instructions. No customer records or individual scores are published here.

## Did the extra data help?

The augmented model ranked slightly better by ROC AUC but found one fewer exit at the 200-review limit. Both runs used the same gradient boosting settings and the same 2,000 original test customers.

| Training rows | Average precision | ROC AUC | Brier score ↓ | Exits in top 200 |
| --- | ---: | ---: | ---: | ---: |
| 8,000 original | **0.7222** | 0.8701 | **0.0987** | **169** |
| 8,000 original + 13,415 synthetic | 0.7179 | **0.8743** | 0.0992 | 168 |

The change in average precision was −0.0042. Its paired 95% bootstrap interval spans −0.0151 to +0.0066. The evidence for an improvement is weak, so the original model remains the reference. This is an exploratory comparison on a reused holdout. [Full comparison](reports/augmentation.json)

## Experiment design

The reference CSV has 10,000 unique customers, including 2,037 exits. A stratified 80/20 split with seed 42 reserves 2,000 rows before fitting. The four candidates use identical development folds. Encoders and scalers fit inside the pipeline. ID, surname and row number are excluded. Zero balance, tenure divided by age and categorical product count supplement the ten original predictors.

| Candidate | Five-fold average precision ↑ | ROC AUC ↑ | Brier score ↓ |
| --- | ---: | ---: | ---: |
| Histogram gradient boosting | **0.6974** | **0.8636** | **0.1024** |
| Random forest | 0.6831 | 0.8578 | 0.1049 |
| Neural network, 48 → 24 hidden units | 0.6775 | 0.8523 | 0.1063 |
| Logistic regression | 0.6202 | 0.8315 | 0.1157 |

The selection metric is pooled out-of-fold average precision. It measures ranking quality for the minority class across precision–recall operating points. Always predicting “stays” already gives 79.6% accuracy on the full sample.

Only the selected gradient boosting model was refit on all 8,000 development rows for the primary test. **Test AP was 0.7222** (95% bootstrap interval 0.6817–0.7596), **ROC AUC was 0.8701** (0.8463–0.8886) and Brier score was 0.0987. The intervals use 500 paired resamples of the same test predictions. They exclude training variability.

### Two decisions, two ways to use a score

For a hard budget, sort scores and take the top k. For a fixed cutoff, compare the default with the F1-maximizing threshold learned on development predictions.

| Cutoff | True positives | False positives | Missed exits | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.500 | 201 | 58 | 206 | 77.6% | 49.4% | 0.604 |
| 0.328 (rounded) | 257 | 145 | 150 | 63.9% | 63.1% | 0.635 |

Lowering the cutoff catches 56 additional exits at the cost of 87 more false alarms. The tuned cutoff flags 402 people, exceeding a 200-person budget.

## Run locally

Use Python 3.12. The published results and tests work without the raw files.

```bash
git clone https://github.com/antonndang/churnscope-ml.git
cd churnscope-ml
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python stress.py
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. The interactive report test runs separately with `node tests/dashboard.cjs` on Node 20+.

To reproduce training, follow the [data guide](DATA.md) and put the input at `data/Churn_Modelling.csv`. For Jupyter, install the notebook interface separately with `python -m pip install jupyterlab`, then run `python -m jupyterlab ChurnScope.ipynb`. Set `REFIT = True` to train the four candidates. Section 6 has a separate `REPEAT_COMPARISON` switch for the Kaggle experiment. Both switches default to reading saved results.

```bash
python churnscope.py train
# Optional batch scoring with your own unlabeled rows
python churnscope.py score --data data/new_customers.csv
```

Check the training run against the reference values of 0.7222 AP and 0.8701 ROC AUC. Small floating-point differences are possible. Training writes the dashboard, metrics and fitted pipeline to `artifacts/`. Scoring uses that local model and returns zero-based row offsets, scores and flags in `artifacts/scores.csv`. The flag uses the development F1 cutoff. For a fixed 10% review list, sort by score in descending order and take the top tenth instead. Only load models you trained yourself. Keep individual scores and raw data private.

### Explore the trade-offs without a training run

```bash
python review.py --recall 0.60 --false-alarm 1 --missed-exit 3 --field Geography
```

At a 60% recall target the smallest tested budget is 400 reviews. The tuned cutoff costs 595 hypothetical units against 676 for the default if a miss costs three times as much as a false alert. The difference between the highest and lowest country false-positive rates is 10.40 percentage points. Change the assumptions to see how the choice changes.

To repeat the Kaggle comparison, put the labeled file in `data/s4e1/train.csv` and run `python augment.py` after the training command above.

## Automated checks

- Pushes and pull requests to main run Python tests, check the dashboard logic and run a synthetic stress test without private data.
- At **07:00 America/Los_Angeles** daily, the workflow trains a small test model on simulated data and checks what happens if activity flags are shuffled on the same test set. Each Seattle date gives a reproducible random seed.
- After checks pass, only a changed aggregate `stress.json` is committed to [automation/robustness](https://github.com/antonndang/churnscope-ml/tree/automation/robustness). The branch has independent history. The same publishing path runs on manual dispatch from main and main commits prefixed with `release: `. No force push or empty commit is used.
- Run it on demand in [Actions](https://github.com/antonndang/churnscope-ml/actions/workflows/validation.yml) → **Run workflow**. GitHub may queue scheduled runs. The public simulation tests the pipeline. It cannot detect drift in private bank data.

## Limitations

Age and product count produced the largest permutation drops in test AP. These dependencies do not establish causes. At the tuned cutoff the false-positive rate is about 17.0% in Germany and 6.6% in Spain. Gender and geography are predictors, so group disparities warrant review. No timestamps, intervention outcomes or independent later cohort are available. This educational benchmark does not establish future performance or preventable exits. Do not use it to make decisions about individual customers.
