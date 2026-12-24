# Data sources and reproducibility

## 1. Bank churn reference sample

The primary input was the copy of `Churn_Modelling.csv` distributed with the [bank churn exercise](https://www.udemy.com/course/real-world-automated-machine-learning-projects/). The analysis here uses its own preprocessing, model comparison and reporting code. [Shruti Iyyer's Churn Modelling on Kaggle](https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling) is a public reference with a compatible schema. Copies can differ in row order, encoding and missing values. Use the file hash below to verify an exact match.

The reference file has 10,000 rows, 14 columns, 10,000 distinct customer IDs, 2,037 positive labels and zero missing cells.

| Role | Columns |
| --- | --- |
| Numeric predictors | CreditScore, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary |
| Categorical predictors | Geography, Gender |
| Training label | Exited (1 for exit, 0 for stay) |
| Identity check | CustomerId |
| Ignored | Surname, RowNumber, id and other extra fields |

The reference sample requires unique IDs and profiles. Missing required values are rejected. Batch scoring needs only the predictors.

## 2. Additional Kaggle training sample

[Kaggle Playground Series S4E1](https://www.kaggle.com/competitions/playground-series-s4e1/data) provides synthetic bank churn data. The experiment used the labeled `train.csv` from [this public snapshot](https://github.com/aaronteork/kaggle-binary_classification_bank_churn/blob/911becd02278325cfaeaaeb8bb55e79bb9635a66/data/train.csv). It has 165,034 rows, 23,221 distinct customer IDs and 34,921 positive labels. The competition test set is unlabeled and was excluded.

The following checks ran before combining the training rows. The label is excluded from the profile comparison.

| Filter in execution order | Rows removed | Rows left |
| --- | ---: | ---: |
| Start with the labeled Kaggle training file | 0 | 165,034 |
| Remove IDs found anywhere in the original sample | 141,586 | 23,448 |
| Remove later occurrences of the same ID and all rows with a repeated predictor profile | 10,027 | 13,421 |
| Remove exact predictor matches against the original sample | 6 | 13,415 |

A synthetic ID can repeat without representing the same person. The conservative filter reduces direct overlap but may change the sample distribution. The generator may also have learned from related bank records. The study measures sensitivity to augmentation on this split. Validation on a different population or time period remains open.

## Reproduce both runs

1. Use local copies of the data under the applicable source terms. Save the original table as `data/Churn_Modelling.csv`.
2. On Kaggle, open the competition Data tab, sign in and accept the rules if prompted. Extract the labeled file to `data/s4e1/train.csv`.
3. From the project root, with the [environment](README.md#run-locally) active, run the following commands.

```bash
shasum -a 256 data/Churn_Modelling.csv data/s4e1/train.csv
python churnscope.py train
python augment.py
python review.py --report artifacts/metrics.json
```

| Input | SHA-256 of the exact file used |
| --- | --- |
| Original | `3996cd1fa372e0db0cd9c0ebac35bbd4e8e3c65fb942bb010c826e7b1eeef0a0` |
| Kaggle S4E1 | `ff1e0eb402d364adaf0c3f9cc8b2351cde0657642bf4cb3ed56efcf31b67d1b0` |

The comparison fits histogram gradient boosting on 8,000 original rows and then on 21,415 combined rows. Both runs use the same original 2,000-row holdout. The paired bootstrap draws the same test indices for each model 500 times. It captures uncertainty in these fixed predictions only. The original run remains the primary benchmark.

The [comparison file](reports/augmentation.json) records counts, top-decile performance, metric differences and intervals. Rerunning writes local results in `artifacts/`. The dashboard updates when the reference metrics match. No combined CSV is written. Keep raw files, scores and trained estimators out of version control.

## 3. Daily simulation

The daily workflow is independent of both datasets. [stress.py](stress.py) generates fictional rows from a documented formula, then shuffles activity flags in the simulated test set and measures the drop in ranking quality. This checks sensitivity to input corruption. It does not monitor a bank's live customers.
