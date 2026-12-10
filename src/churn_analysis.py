"""
Telco customer churn prediction
Final project COMP6140001 Data Mining, BINUS University

Run from the project folder:  python src/churn_analysis.py
The tuning part takes a few minutes.
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import loguniform, randint, uniform

from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                     cross_validate, RandomizedSearchCV)
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve,
                             confusion_matrix, classification_report)

from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
RANDOM_STATE = 42

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH  = os.path.join(BASE_DIR, "data", "Telco-Customer-Churn.csv")
FIG_DIR    = os.path.join(BASE_DIR, "figures")
RESULT_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)


# load data
print("Loading data...")
df = pd.read_csv(DATA_PATH)
print(f"{df.shape[0]} rows, {df.shape[1]} columns")
print(df["Churn"].value_counts())


# cleaning
print("\nCleaning...")
# TotalCharges has 11 blank rows, all new customers with 0 tenure
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
n_missing = df["TotalCharges"].isna().sum()
print(f"removed {n_missing} rows with blank TotalCharges")
df = df.dropna(subset=["TotalCharges"]).reset_index(drop=True)

df = df.drop(columns=["customerID"])  # just an ID, no predictive value
df["Churn"] = (df["Churn"] == "Yes").astype(int)

churn_rate = df["Churn"].mean()
print(f"after cleaning: {df.shape[0]} rows, churn rate {churn_rate:.1%}")

numeric_features = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
categorical_features = [c for c in df.columns
                        if c not in numeric_features + ["Churn"]]

X = df.drop(columns=["Churn"])
y = df["Churn"]


# quick look at the data
print("\nMaking EDA plots...")
fig, axes = plt.subplots(2, 2, figsize=(13, 10))

# (a) target balance
sns.countplot(x="Churn", data=df, ax=axes[0, 0], palette="Set2")
axes[0, 0].set_title("Churn Distribution (0 = Stay, 1 = Churn)")
axes[0, 0].set_xticklabels(["Stay", "Churn"])

# (b) churn rate by contract type
contract_churn = df.groupby("Contract")["Churn"].mean().sort_values()
sns.barplot(x=contract_churn.index, y=contract_churn.values,
            ax=axes[0, 1], palette="Set2")
axes[0, 1].set_title("Churn Rate by Contract Type")
axes[0, 1].set_ylabel("Churn rate")

# (c) tenure distribution split by churn
sns.histplot(data=df, x="tenure", hue="Churn", bins=30,
             ax=axes[1, 0], palette="Set1", element="step")
axes[1, 0].set_title("Tenure Distribution by Churn")

# (d) monthly charges split by churn
sns.boxplot(x="Churn", y="MonthlyCharges", data=df,
            ax=axes[1, 1], palette="Set2")
axes[1, 1].set_title("Monthly Charges by Churn")
axes[1, 1].set_xticklabels(["Stay", "Churn"])

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "eda_overview.png"), dpi=150)
plt.close()
print("Saved figures/eda_overview.png")


# scaling + one-hot encoding, then train/test split
print("\nPreparing features...")
preprocessor = ColumnTransformer(transformers=[
    ("num", StandardScaler(), numeric_features),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
     categorical_features),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
print(f"train {X_train.shape[0]} rows, test {X_test.shape[0]} rows")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def make_pipeline(model):
    # SMOTE sits inside the pipeline so it only touches the training data
    return ImbPipeline(steps=[
        ("prep", preprocessor),
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("model", model),
    ])


def evaluate(name, pipe):
    # 5-fold CV on the training data, then one final check on the test set
    cv_scores = cross_validate(pipe, X_train, y_train, cv=cv,
                               scoring=["f1", "roc_auc"], n_jobs=-1)
    pipe.fit(X_train, y_train)
    y_pred  = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]
    row = {
        "Model":     name,
        "Accuracy":  accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall":    recall_score(y_test, y_pred),
        "F1":        f1_score(y_test, y_pred),
        "ROC-AUC":   roc_auc_score(y_test, y_proba),
        "CV F1 (mean)":      cv_scores["test_f1"].mean(),
        "CV ROC-AUC (mean)": cv_scores["test_roc_auc"].mean(),
    }
    print(f"  {name:<20} F1={row['F1']:.3f}  Recall={row['Recall']:.3f}  "
          f"ROC-AUC={row['ROC-AUC']:.3f}")
    return row, pipe, roc_curve(y_test, y_proba)


def sort_results(rows):
    # F1 is the main metric, ROC-AUC breaks ties
    return (pd.DataFrame(rows)
            .sort_values(["F1", "ROC-AUC"], ascending=False)
            .reset_index(drop=True))


# train the models with default settings first (baseline)
print("\nTraining baseline models...")

# 5 classic models + XGBoost as the newer one
baseline_models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "Decision Tree":       DecisionTreeClassifier(max_depth=6, random_state=RANDOM_STATE),
    "k-NN":                KNeighborsClassifier(n_neighbors=15),
    "Naive Bayes":         GaussianNB(),
    "Random Forest":       RandomForestClassifier(n_estimators=300, max_depth=12,
                                                  random_state=RANDOM_STATE, n_jobs=-1),
    "XGBoost":             XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05,
                                         subsample=0.9, colsample_bytree=0.9,
                                         eval_metric="logloss", random_state=RANDOM_STATE),
}

baseline_rows = []
for name, clf in baseline_models.items():
    row, _, _ = evaluate(name, make_pipeline(clf))
    baseline_rows.append(row)
baseline_df = sort_results(baseline_rows)


# tuning: search each model's settings to get a higher F1
# the search only uses the training data (5-fold CV), the test set stays untouched
print("\nTuning models (this takes a few minutes)...")

# SMOTE settings are tuned too, how far to oversample and how many neighbours to use
smote_space = {
    "smote__sampling_strategy": [0.6, 0.8, 1.0],
    "smote__k_neighbors": [3, 5, 7],
}

search_spaces = {
    "Logistic Regression": (
        LogisticRegression(max_iter=2000, solver="liblinear", random_state=RANDOM_STATE),
        {"model__C": loguniform(1e-3, 10), "model__penalty": ["l1", "l2"]}),
    "Decision Tree": (
        DecisionTreeClassifier(random_state=RANDOM_STATE),
        {"model__max_depth": randint(3, 13),
         "model__min_samples_leaf": randint(1, 80),
         "model__criterion": ["gini", "entropy"]}),
    "k-NN": (
        KNeighborsClassifier(),
        {"model__n_neighbors": randint(5, 80),
         "model__weights": ["uniform", "distance"],
         "model__p": [1, 2]}),
    "Naive Bayes": (
        GaussianNB(),
        {"model__var_smoothing": loguniform(1e-12, 1)}),
    "Random Forest": (
        RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1),
        {"model__n_estimators": randint(200, 601),
         "model__max_depth": [4, 6, 8, 10, 12, 16, None],
         "model__min_samples_leaf": randint(1, 25),
         "model__max_features": ["sqrt", "log2", 0.3, 0.5]}),
    "XGBoost": (
        XGBClassifier(eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=1),
        {"model__n_estimators": randint(100, 601),
         "model__max_depth": randint(2, 7),
         "model__learning_rate": loguniform(0.01, 0.2),
         "model__subsample": uniform(0.6, 0.4),
         "model__colsample_bytree": uniform(0.5, 0.5),
         "model__min_child_weight": randint(1, 11),
         "model__gamma": uniform(0, 5)}),
}

tuned_rows = []
roc_data = {}
fitted_pipelines = {}
best_params = {}

for name, (clf, space) in search_spaces.items():
    search = RandomizedSearchCV(make_pipeline(clf), {**space, **smote_space},
                                n_iter=25, scoring="f1", cv=cv,
                                random_state=RANDOM_STATE, n_jobs=-1)
    search.fit(X_train, y_train)
    best_params[name] = search.best_params_

    row, pipe, (fpr, tpr, _) = evaluate(name, search.best_estimator_)
    tuned_rows.append(row)
    fitted_pipelines[name] = pipe
    roc_data[name] = (fpr, tpr)

results_df = sort_results(tuned_rows)


# evaluation
print("\nEvaluating...")

# (a) comparison tables, before and after tuning
results_df.to_csv(os.path.join(RESULT_DIR, "model_comparison.csv"), index=False)
baseline_df.to_csv(os.path.join(RESULT_DIR, "model_comparison_baseline.csv"), index=False)
print("\nBaseline (default settings):")
print(baseline_df.round(3).to_string(index=False))
print("\nAfter tuning (sorted by F1):")
print(results_df.round(3).to_string(index=False))

with open(os.path.join(RESULT_DIR, "best_params.txt"), "w") as f:
    for name, params in best_params.items():
        f.write(f"{name}\n")
        for key, value in params.items():
            if isinstance(value, float):
                value = f"{value:.4g}"
            f.write(f"  {key.split('__')[1]} ({key.split('__')[0]}): {value}\n")
        f.write("\n")
print("Saved results/best_params.txt")

# (b) F1 vs ROC-AUC bar chart
plot_df = results_df.melt(id_vars="Model", value_vars=["F1", "ROC-AUC"],
                          var_name="Metric", value_name="Score")
plt.figure(figsize=(11, 6))
sns.barplot(data=plot_df, x="Model", y="Score", hue="Metric", palette="Set2")
plt.title("Model Comparison After Tuning  -  F1 vs ROC-AUC (test set)")
plt.xticks(rotation=20, ha="right")
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "model_comparison.png"), dpi=150)
plt.close()
print("Saved figures/model_comparison.png")

# (c) ROC curves overlay
plt.figure(figsize=(8, 7))
for name, (fpr, tpr) in roc_data.items():
    auc = results_df.loc[results_df["Model"] == name, "ROC-AUC"].values[0]
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
plt.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves - All Models (after tuning)")
plt.legend(loc="lower right", fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "roc_curves.png"), dpi=150)
plt.close()
print("Saved figures/roc_curves.png")

# (d) confusion matrix for the best model
best_name = results_df.iloc[0]["Model"]
best_pipe = fitted_pipelines[best_name]
cm = confusion_matrix(y_test, best_pipe.predict(X_test))
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Stay", "Churn"], yticklabels=["Stay", "Churn"])
plt.title(f"Confusion Matrix - {best_name} (best by F1)")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "confusion_matrix_best.png"), dpi=150)
plt.close()
print(f"Saved figures/confusion_matrix_best.png  (best model: {best_name})")

# (e) feature importance from the tuned Random Forest
rf_pipe = fitted_pipelines["Random Forest"]
feat_names = rf_pipe.named_steps["prep"].get_feature_names_out()
importances = rf_pipe.named_steps["model"].feature_importances_
imp_df = (pd.DataFrame({"feature": feat_names, "importance": importances})
          .sort_values("importance", ascending=False).head(15))
imp_df.to_csv(os.path.join(RESULT_DIR, "feature_importance_top.csv"), index=False)
print("Saved results/feature_importance_top.csv")
plt.figure(figsize=(9, 7))
sns.barplot(data=imp_df, x="importance", y="feature", palette="viridis")
plt.title("Top 15 Feature Importances (Random Forest)")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "feature_importance.png"), dpi=150)
plt.close()
print("Saved figures/feature_importance.png")

# (f) classification report of the best model
report_txt = classification_report(y_test, best_pipe.predict(X_test),
                                   target_names=["Stay", "Churn"])
with open(os.path.join(RESULT_DIR, "best_model_classification_report.txt"), "w") as f:
    f.write(f"Best model: {best_name}\n\n{report_txt}\n")
print("\nBest model classification report:\n")
print(report_txt)

# (g) F1 and recall before vs after tuning
before = baseline_df.set_index("Model")
after = results_df.set_index("Model")
order = list(results_df["Model"])
fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
for ax, metric in zip(axes, ["F1", "Recall"]):
    compare = pd.DataFrame({
        "Model": order * 2,
        "Version": ["Before tuning"] * len(order) + ["After tuning"] * len(order),
        metric: list(before.loc[order, metric]) + list(after.loc[order, metric]),
    })
    sns.barplot(data=compare, x="Model", y=metric, hue="Version",
                palette=["#b0b7c3", "#0d9488"], ax=ax)
    ax.set_title(f"{metric} before vs after tuning (test set)")
    ax.set_ylim(0, 1)
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=20)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=7, padding=2)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "before_after_tuning.png"), dpi=150)
plt.close()
print("Saved figures/before_after_tuning.png")

print("Done, check the figures and results folders.")
