# Data and reproduction

## Reference run

Use the original course file you have permission to use, or obtain a compatible copy from [Churn Modelling on Kaggle](https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling). Different mirrors can differ in row order, encoding and missing values. No raw data ships with the repository.

1. Create `data/` in the repository root.
2. Copy `Churn_Modelling.csv` there. For exact reproduction check the original file with `shasum -a 256 data/Churn_Modelling.csv` on macOS.
3. Run `python churnscope.py train`. Inspect `artifacts/index.html`.

The reference file has 10,000 rows, 14 columns, 10,000 distinct IDs, 2,037 positive labels and zero missing cells. Its SHA-256 is `3996cd1fa372e0db0cd9c0ebac35bbd4e8e3c65fb942bb010c826e7b1eeef0a0`.

| Role | Columns |
| --- | --- |
| Numeric predictors | CreditScore, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary |
| Categorical predictors | Geography, Gender |
| Training label | Exited (1 for exit, 0 for stay) |
| Training identity check | CustomerId |
| Ignored | Surname, RowNumber, id and other extra fields |

The reference file must have unique IDs and profiles. Missing required values are rejected. Batch scoring requires only the predictors. Use anonymized, authorized inputs locally. Do not commit input files, fitted estimators or scores.

## Optional experiment with extra training data

The [Kaggle Playground Series S4E1 bank churn dataset](https://www.kaggle.com/competitions/playground-series-s4e1/data) provides a related synthetic training set. Use only the labeled `train.csv`. Test labels are unavailable in the competition test file.

1. Sign in to Kaggle, read the data terms and accept the competition rules if prompted.
2. Download the data from the Data tab and extract `train.csv` to `data/s4e1/train.csv`.
3. From the repository root run `python augment.py`.
4. Inspect `artifacts/augmentation.json`. Check rows retained after filtering, AP, ROC AUC and Brier score for both runs.

The script removes matching customer IDs and exact feature profiles against the complete reference file, filters repeated synthetic profiles and keeps at most one example per remaining ID. It compares the same fixed gradient boosting model trained with and without the retained synthetic rows. All test rows come from the original 20% split. No combined raw CSV is written.

The synthetic generator may have learned properties of the original population. Matching IDs may also be artificial. These checks reduce direct overlap but cannot establish independence. Use this paired comparison for sensitivity analysis only. It is excluded from the primary published numbers. For another round of model selection, reserve a fresh, independent evaluation cohort.

## Public CI data

`stress.py` generates fictional features and labels from an explicit formula and a date seed. It never reads the course CSV or Kaggle file. Comparing scores before and after shuffling activity flags tests sensitivity to input corruption. Synthetic metrics cannot be compared directly with the reference benchmark.
