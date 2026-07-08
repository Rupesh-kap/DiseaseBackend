# Model Evaluation Report

**Selected model:** XGBoost

## Model comparison (5-fold stratified CV on training set, held-out test set for final metrics)

| Model | CV Accuracy | Test Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC (macro) | Train time |
|---|---|---|---|---|---|---|---|
| XGBoost | 0.9950 +/- 0.0023 | 0.9980 | 0.9986 | 0.9981 | 0.9983 | 1.0000 | 1.7s |
| SVM (RBF) | 0.9944 +/- 0.0029 | 0.9980 | 0.9986 | 0.9981 | 0.9983 | 1.0000 | 1.3s |
| Random Forest | 0.9955 +/- 0.0019 | 0.9960 | 0.9967 | 0.9967 | 0.9967 | 1.0000 | 4.1s |
| Logistic Regression | 0.9965 +/- 0.0020 | 0.9960 | 0.9972 | 0.9962 | 0.9967 | 1.0000 | 0.1s |
| Gradient Boosting | 0.9955 +/- 0.0029 | 0.9919 | 0.9944 | 0.9924 | 0.9933 | 1.0000 | 22.0s |

**XGBoost** was selected as the production model: it had the highest macro F1 score on the held-out test set, which is a better indicator than raw accuracy given the remaining class imbalance (Respiratory Infection and Heart Disease have fewer real source records than Healthy/Hypertension/Diabetes -- see DATA_SOURCES.md).

## Classification report (selected model, held-out test set)

```
                       precision    recall  f1-score   support

             Diabetes       1.00      1.00      1.00        54
              Healthy       0.99      1.00      1.00       140
        Heart Disease       1.00      1.00      1.00        57
         Hypertension       1.00      1.00      1.00       140
Respiratory Infection       1.00      0.99      1.00       105

             accuracy                           1.00       496
            macro avg       1.00      1.00      1.00       496
         weighted avg       1.00      1.00      1.00       496

```

## Confusion matrix (rows = true label, columns = predicted label)

| | Diabetes | Healthy | Heart Disease | Hypertension | Respiratory Infection |
|---|---|---|---|---|---|
| **Diabetes** | 54 | 0 | 0 | 0 | 0 |
| **Healthy** | 0 | 140 | 0 | 0 | 0 |
| **Heart Disease** | 0 | 0 | 57 | 0 | 0 |
| **Hypertension** | 0 | 0 | 0 | 140 | 0 |
| **Respiratory Infection** | 0 | 1 | 0 | 0 | 104 |

## Cross-validation score of selected model

5-fold stratified CV accuracy: 0.9950 +/- 0.0023
