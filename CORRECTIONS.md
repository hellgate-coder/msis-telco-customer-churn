# Corrections to the paper

The paper in this repository (`telco-customer-churn-paper.docx`) was corrected against `telco-churn-results.csv` and the notebook output. Changes:

| Location | Original | Corrected | Reason |
|---|---|---|---|
| Abstract, Section 4.1 | Random Forest ROC-AUC 0.8361 | 0.8357 | `telco-churn-results.csv` gives 0.835686 |
| Section 5.1 | AUC difference 0.0005 | 0.0001 | 0.8357 minus 0.8356 |
| Table 1 and Section 4.1 | Random Forest accuracy 0.793 | 0.792 | `telco-churn-results.csv` gives 0.792466 |
| Table 1, Section 4.2, Section 6 | Random Forest recall 0.511; 183 missed churners | 0.508; 184 | FN = 184, recall = 190/374 |
| Table 2 | Random Forest CV SD 0.017 | 0.014 | `telco-churn-results.csv` gives 0.014474 |
| Section 4.1 | SD range 0.016 to 0.035 | 0.014 to 0.035 | Follows from the corrected SD |
| Table 1, Section 4.3 | KNN ROC-AUC 0.795 | 0.796 | `telco-churn-results.csv` gives 0.795686 |
| Section 4.1 | CV F1 "lower than test F1 for every model" and "ordering the same in both" | Restated | KNN and Random Forest score higher in CV; the orderings differ |
| Section 3.2 | Eighteen categorical variables | Sixteen | Three numeric plus sixteen categorical make the 19 predictors |
| Section 6 | Network limited to 32 and 16 units "to match the size of the training set" | Phrase removed | Not supported by the notebook |

The original file is unchanged. Results in the tables and figures were not re-run; only the text and table values were corrected to match the notebook output.
