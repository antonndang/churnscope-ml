# ChurnScope · Bank customer retention

[![Validation](https://github.com/antonndang/churnscope-ml/actions/workflows/validation.yml/badge.svg?branch=main)](https://github.com/antonndang/churnscope-ml/actions/workflows/validation.yml)
[Notebook](ChurnScope.ipynb) · [Download interactive report](https://github.com/antonndang/churnscope-ml/raw/refs/heads/main/reports/index.html) · [Metrics](reports/metrics.json) · [Data guide](DATA.md)

**If a retention team can review 200 out of 2,000 customers, how many exits would it find?** Ranking by the model score identifies 169 observed exits. Random selection would find about 41 in expectation. The other 31 flagged customers stayed, and 238 exits fall outside that budget.

![Cumulative gains for the held-out bank data](reports/capture.svg)

Open the downloaded HTML locally to move the capacity slider from 5% to 50%. It works offline and contains only aggregates. The [notebook](ChurnScope.ipynb) also shows the complete capacity table.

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

Use Python 3.12. The published results and tests work without the private file.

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

To reproduce training, follow the [data guide](DATA.md) and put the input at `data/Churn_Modelling.csv`. For notebook use, select this environment as the Jupyter kernel and set `REFIT = True` in the first cell.

```bash
python churnscope.py train
# Optional batch scoring with your own unlabeled rows
python churnscope.py score --data data/new_customers.csv
```

Training writes the dashboard, metrics and fitted pipeline to `artifacts/`. Scoring uses that local model and returns zero-based row offsets, scores and flags in `artifacts/scores.csv`. Only load models you trained yourself. Keep individual scores and raw data private.

## Automated checks

- Pushes and pull requests to main run Python tests, check the dashboard logic and run a synthetic stress test without private data.
- At **07:00 America/Los_Angeles** daily, the workflow trains a small test model on simulated data and checks what happens if activity flags are shuffled on the same test set. Each Seattle date gives a reproducible random seed.
- After checks pass, only a changed aggregate `stress.json` is committed to [automation/robustness](https://github.com/antonndang/churnscope-ml/tree/automation/robustness). The branch has independent history. The same publishing path runs on manual dispatch from main and main commits prefixed with `release: `. No force push or empty commit is used.
- Run it on demand in [Actions](https://github.com/antonndang/churnscope-ml/actions/workflows/validation.yml) → **Run workflow**. GitHub may queue scheduled runs. The public simulation tests the pipeline. It cannot detect drift in private bank data.

For a separate, opt-in **Codex development queue** on your own machine, see [local automation](automation/README.md). It tests small analysis extensions and pushes each to a review branch. This helper is disabled by default.

## Limitations and provenance

Age and product count produced the largest permutation drops in test AP. These dependencies do not establish causes. At the tuned cutoff the false-positive rate is about 17.0% in Germany and 6.6% in Spain. Gender and geography are predictors, so group disparities warrant review. No timestamps, intervention outcomes or independent later cohort are available. This educational benchmark does not establish future performance or preventable exits. Do not use it to make decisions about individual customers.

Inspired by the bank exercise in [Real World Auto Machine Learning Bootcamp](https://www.udemy.com/course/real-world-automated-machine-learning-projects/). This implementation adds a shared validation protocol, model selection, threshold and capacity analysis, subgroup diagnostics, an offline dashboard, a separate augmentation experiment and automated testing. The course notebook, course imagery, raw tables and fitted model are excluded.
