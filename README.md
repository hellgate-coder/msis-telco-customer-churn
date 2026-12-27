# Telco Customer Churn: Comparing Five Machine-Learning Classifiers

A side-by-side benchmark of five classifiers (Logistic Regression, K-Nearest Neighbors, Decision Tree, Random Forest, and a neural network) for predicting customer churn in a public telecom dataset, with accuracy, precision, recall, F1, ROC-AUC, and a discussion of the cost of missed churners versus unnecessary retention offers.

**Course:** BIS 581, Central Michigan University (M.S. Information Systems)
**Term:** December 2026
**Tools:** Python, pandas, scikit-learn, matplotlib, Jupyter

## Problem

Which machine-learning model best identifies telecom customers who are likely to churn, and what do the results mean for retention decisions?

## Dataset

`telco-customer-churn-dataset.csv`: 7,043 customers and 21 columns. After removing 11 customers with a blank `TotalCharges` (all had tenure 0, so they had not yet been billed), 7,032 records remain. The churn rate is 26.6% after cleaning.

## Method

1. Clean the data: convert `TotalCharges` to numeric and drop the 11 blank rows.
2. Encode binary Yes/No fields and gender as 0/1, and one-hot encode the remaining categorical fields. This produces 40 features.
3. Split 80/20 with stratification on churn and `random_state=42`: 5,625 training rows and 1,407 test rows, both with a churn rate near 26.6%.
4. Standardize features for Logistic Regression, KNN, and the neural network. Tree models use unscaled features.
5. Train the five models with the settings below.
6. Evaluate on the test set using accuracy, precision, recall, F1, confusion matrices, and ROC-AUC. Run 5-fold stratified cross-validated F1 on the training set as a stability check.

**Model settings**

| Model | Settings |
|---|---|
| Logistic Regression | scikit-learn defaults (L2), `max_iter=2000` |
| K-Nearest Neighbors | `n_neighbors=11` |
| Decision Tree | `max_depth=6`, `min_samples_leaf=20` |
| Random Forest | 300 trees, `max_depth=10`, `min_samples_leaf=5` |
| Neural Network (MLP) | hidden layers (32, 16), ReLU, `alpha=0.001`, Adam, early stopping |

## Results

**Test set (n = 1,407, threshold 0.5)**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.804 | 0.648 | 0.575 | 0.609 | 0.836 |
| Random Forest | 0.792 | 0.638 | 0.508 | 0.565 | 0.836 |
| Decision Tree | 0.791 | 0.618 | 0.561 | 0.588 | 0.819 |
| Neural Network (MLP) | 0.790 | 0.620 | 0.537 | 0.576 | 0.829 |
| K-Nearest Neighbors | 0.754 | 0.538 | 0.527 | 0.532 | 0.796 |

**Five-fold cross-validated F1 on training data (mean ± SD)**

| Model | CV F1 | SD |
|---|---|---|
| Logistic Regression | 0.595 | 0.023 |
| Random Forest | 0.578 | 0.014 |
| Neural Network (MLP) | 0.572 | 0.020 |
| Decision Tree | 0.568 | 0.035 |
| K-Nearest Neighbors | 0.556 | 0.016 |

**Confusion matrices (test set; TN, FP / FN, TP)**

| Model | TN | FP | FN | TP |
|---|---|---|---|---|
| Logistic Regression | 916 | 117 | 159 | 215 |
| K-Nearest Neighbors | 864 | 169 | 177 | 197 |
| Decision Tree | 903 | 130 | 164 | 210 |
| Random Forest | 925 | 108 | 184 | 190 |
| Neural Network (MLP) | 910 | 123 | 173 | 201 |

**Top Random Forest features (mean decrease in impurity)**

1. `tenure` (0.146)
2. `Contract_Month-to-month` (0.128)
3. `TotalCharges` (0.122)
4. `MonthlyCharges` (0.081)
5. `TechSupport_No` (0.055)
6. `OnlineSecurity_No` (0.053)
7. `InternetService_Fiber optic` (0.052)
8. `PaymentMethod_Electronic check` (0.044)
9. `Contract_Two year` (0.036)

**Descriptive churn rates (cleaned data)**

- Month-to-month contract: 42.7%. One-year: 11.3%. Two-year: 2.8%.
- Fiber-optic internet: 41.9%. DSL: 19.0%. No internet: 7.4%.

## Interpretation

- **Logistic Regression performs best on this dataset.** It has the highest accuracy, precision, and F1 score. Its ROC-AUC is effectively tied with Random Forest's.
- **Random Forest is the most conservative model.** It makes the fewest false alarms (108) but misses the most churners (184), so its recall is the lowest of the five.
- **The models rank customers about equally well.** ROC curves for Logistic Regression and Random Forest are nearly identical. Differences show up mainly in how each model trades recall for precision at the 0.5 threshold.
- **Contract type, tenure, and charges drive churn.** Month-to-month customers and high-charge customers are at highest risk. Long tenure and multi-year contracts are protective.
- **Support services and fiber-optic service are linked to churn.** Customers without tech support or online security churn more, and fiber-optic customers churn at more than twice the DSL rate. These are associations, not causes.
- **Business cost depends on the threshold.** Logistic Regression misses 159 churners and makes 117 false alarms. If a missed churner costs much more than an unnecessary offer, a lower threshold that favors recall is the better choice. The threshold should be set from the provider's own cost figures.

## Limitations

- The dataset is a single snapshot, so it cannot show how churn risk changes over time.
- It has no data on satisfaction, complaints, or usage.
- All models use default thresholds and mostly default hyperparameters. Tuning could change the ranking.
- The dataset is public and may not match any specific provider's customers.
- Ethical note: gender and senior-citizen status are predictors. A production model should be audited for unfair offer allocation.

## Files

- `telco-customer-churn.ipynb`: the full pipeline, from cleaning to figures
- `telco-customer-churn-paper.docx`: the written paper, with numeric corrections listed in `CORRECTIONS.md`
- `telco-customer-churn-dataset.csv`: the dataset
- `telco-churn-results.csv`: test-set metrics and confusion-matrix counts
- `telco-churn-rf-importance.csv`: Random Forest feature importances
- `telco-churn-info.json`: dataset and split summary
- `figs/`: confusion matrices, ROC curves, and feature-importance chart

## Running it

```bash
pip install pandas numpy scikit-learn matplotlib jupyter
jupyter notebook telco-customer-churn.ipynb
```

The notebook reads the CSV from the same folder and saves figures to `figs/`.
