# Telco Customer Churn Prediction

Final Project, COMP6140001 Data Mining, BINUS University.

**Group (Kelompok 2, class LD01):**

- Lionel Benedict Vincentino (2802419111)
- Adrian Marques (2802429440)
- Thomson Keinnencaro Winata (2802426174)
- Enrico Damario (2802426123)

## 1. Overview

This project applies the full Knowledge Discovery in Databases (KDD) process to
predict customer churn for a telecommunications company. Using the IBM Telco
Customer Churn dataset, we build and compare six classification models to
identify which customers are likely to stop using the service, so the company
can target retention efforts before the customer leaves. Every model is trained
twice: once with baseline settings and once after hyperparameter tuning, so the
effect of tuning can be measured.

Churn prediction is a binary classification task: for each customer, predict
whether they will churn (Yes) or stay (No).

## 2. Dataset

- Name: Telco Customer Churn (IBM Sample Data Sets)
- Records: 7,043 customers, 21 columns (20 features plus the target `Churn`)
- Target: `Churn` (Yes or No), about 26.6 percent positive (imbalanced)
- Source: Kaggle, https://www.kaggle.com/datasets/blastchar/telco-customer-churn
- The dataset is adapted from the IBM sample data sets and is intended for
  educational and research use. It describes a fictional telecom company in
  California in one quarter (Q3). There is no date column, the only time
  attribute is `tenure` in months, and `Churn` means the customer left within
  the last month.

A copy of the CSV is included in `data/` so the dataset link points to this
repository (publicly accessible, no login).

## 3. Project structure

```
telco-churn-datamining/
  data/
    Telco-Customer-Churn.csv        raw dataset
  src/
    churn_analysis.py               full KDD pipeline (load to evaluation)
  figures/                          all generated charts (PNG)
    eda_overview.png
    model_comparison.png            F1 vs ROC-AUC after tuning
    roc_curves.png
    confusion_matrix_best.png
    feature_importance.png
    before_after_tuning.png         F1 and recall before vs after tuning
  results/
    model_comparison.csv            metrics after tuning (final)
    model_comparison_baseline.csv   metrics with baseline settings
    best_params.txt                 hyperparameters chosen by the search
    best_model_classification_report.txt
    feature_importance_top.csv
  slides/
    Telco_Churn_Presentation.pptx   presentation deck
  requirements.txt
  README.md
```

## 4. How to run

```bash
pip install -r requirements.txt
python src/churn_analysis.py
```

All figures are written to `figures/` and all result tables to `results/`.
The tuning step takes a few minutes.

## 5. Method summary

1. Data selection: load the raw CSV.
2. Preprocessing: convert `TotalCharges` to numeric (11 blank rows removed),
   drop `customerID`, encode the target.
3. Transformation: one-hot encode categorical features, standardize numeric
   features, stratified 80/20 train and test split, and SMOTE on the training
   folds only to handle class imbalance.
4. Data mining: train six models, five classic ones (Logistic Regression,
   Decision Tree, k-NN, Naive Bayes, Random Forest) plus XGBoost as a modern
   method for the data mining trends learning outcome. Each model is trained
   first with baseline settings, then tuned with RandomizedSearchCV (25
   combinations per model, F1 as the objective, 5-fold stratified CV on the
   training data only). SMOTE settings are tuned together with the model.
5. Evaluation: accuracy, precision, recall, F1, and ROC-AUC on the test set,
   plus 5-fold cross-validated F1 and ROC-AUC. The best model is the one with
   the highest test F1 (ROC-AUC breaks ties).
6. Interpretation: model comparison table, ROC curves, confusion matrix, and
   feature importance.

## 6. Results snapshot

Tuning raised the F1 score of five of the six models, and the best F1 went
from 0.606 (baseline Logistic Regression) to 0.632. The best model is the tuned
Random Forest (F1 0.632, recall 0.741, ROC-AUC 0.832), which catches 277 of the
374 churners in the test set. The top churn drivers are month-to-month
contracts, short tenure, no tech support or online security, and
electronic-check payment. Full numbers are in `results/model_comparison.csv`
and `results/model_comparison_baseline.csv`.

## 7. Mapping to the report chapters

- Chapter 1 Introduction: Section 1 of this README plus the business problem.
- Chapter 2 Theoretical Basis: the six models and the evaluation metrics.
- Chapter 3 Methods: Section 5 above, the preprocessing, pipeline, and tuning.
- Chapter 4 Implementation and Evaluation: `results/` and `figures/`.
- Chapter 5 Conclusion and Suggestions: the findings and retention recommendations.
- Chapter 6 Appendix: public links to slides, this repository, and the dataset.
