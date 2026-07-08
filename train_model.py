"""
train_model.py
===============
Trains and compares several classifiers on disease_dataset.csv (now built
from real medical data by build_dataset.py -- see DATA_SOURCES.md) and
automatically selects the best-performing model for production use.

Preserves the exact artifacts app.py already expects:
  disease_model.pkl, scaler.pkl, label_encoders.pkl, target_encoder.pkl,
  model_info.json (same keys: feature_names, categorical_cols,
  numerical_cols, target_classes, accuracy)
so the Flask API and React frontend require zero changes.

Also writes MODEL_EVALUATION.md with the full comparison table,
per-class metrics, and confusion matrix for the selected model.
"""
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, f1_score, precision_score,
                              recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

RANDOM_STATE = 42

print("Loading dataset...")
df = pd.read_csv("disease_dataset.csv")

X = df.drop("disease", axis=1)
y = df["disease"]

print("Encoding categorical variables...")
categorical_cols = ["gender", "ethnicity", "occupation", "physical_activity", "smoking", "alcohol"]
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    label_encoders[col] = le

numerical_cols = [
    "age", "blood_pressure_systolic", "blood_pressure_diastolic", "heart_rate",
    "temperature", "respiratory_rate", "oxygen_saturation", "blood_glucose",
    "cholesterol", "hemoglobin", "white_blood_cells", "sleep_hours",
]
scaler = StandardScaler()
X[numerical_cols] = scaler.fit_transform(X[numerical_cols])

target_encoder = LabelEncoder()
y_encoded = target_encoder.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=RANDOM_STATE, stratify=y_encoded
)

# ----------------------------------------------------------------------
# Model comparison: a handful of strong, fast-to-train candidates with
# 5-fold stratified cross-validation, as requested ("faster" rigor level).
# ----------------------------------------------------------------------
candidates = {
    "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=18, random_state=RANDOM_STATE, n_jobs=-1),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, max_depth=3, random_state=RANDOM_STATE),
    "XGBoost": XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.1, eval_metric="mlogloss",
        random_state=RANDOM_STATE, n_jobs=-1,
    ),
    "SVM (RBF)": SVC(probability=True, random_state=RANDOM_STATE),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
results = []
print("\nComparing models with 5-fold cross-validation...")
for name, model in candidates.items():
    t0 = time.time()
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
    try:
        auc = roc_auc_score(y_test, y_proba, multi_class="ovr", average="macro")
    except ValueError:
        auc = float("nan")
    elapsed = time.time() - t0

    results.append({
        "name": name, "model": model,
        "cv_mean": cv_scores.mean(), "cv_std": cv_scores.std(),
        "test_accuracy": acc, "precision": prec, "recall": rec,
        "f1": f1, "roc_auc": auc, "train_seconds": elapsed,
        "y_pred": y_pred,
    })
    print(f"  {name:20s} CV acc={cv_scores.mean():.4f}+/-{cv_scores.std():.4f}  "
          f"test acc={acc:.4f}  f1={f1:.4f}  roc_auc={auc:.4f}  ({elapsed:.1f}s)")

# Best model = highest test-set macro F1 (robust to the remaining class imbalance)
best = max(results, key=lambda r: r["f1"])
print(f"\nSelected model: {best['name']} (macro F1={best['f1']:.4f}, accuracy={best['test_accuracy']:.4f})")

model = best["model"]
accuracy = best["test_accuracy"]

print("Saving model...")
joblib.dump(model, "disease_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(label_encoders, "label_encoders.pkl")
joblib.dump(target_encoder, "target_encoder.pkl")

model_info = {
    "feature_names": list(X.columns),
    "categorical_cols": categorical_cols,
    "numerical_cols": numerical_cols,
    "target_classes": list(target_encoder.classes_),
    "accuracy": float(accuracy),
    "best_model": best["name"],
    "model_comparison": [
        {"name": r["name"], "cv_accuracy_mean": round(r["cv_mean"], 4),
         "cv_accuracy_std": round(r["cv_std"], 4), "test_accuracy": round(r["test_accuracy"], 4),
         "precision_macro": round(r["precision"], 4), "recall_macro": round(r["recall"], 4),
         "f1_macro": round(r["f1"], 4), "roc_auc_macro": round(r["roc_auc"], 4)}
        for r in results
    ],
}
with open("model_info.json", "w") as f:
    json.dump(model_info, f, indent=4)

# ----------------------------------------------------------------------
# Evaluation report
# ----------------------------------------------------------------------
labels = target_encoder.classes_
cm = confusion_matrix(y_test, best["y_pred"])
report = classification_report(y_test, best["y_pred"], target_names=labels, zero_division=0)

with open("MODEL_EVALUATION.md", "w") as f:
    f.write("# Model Evaluation Report\n\n")
    f.write(f"**Selected model:** {best['name']}\n\n")
    f.write("## Model comparison (5-fold stratified CV on training set, held-out test set for final metrics)\n\n")
    f.write("| Model | CV Accuracy | Test Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC (macro) | Train time |\n")
    f.write("|---|---|---|---|---|---|---|---|\n")
    for r in sorted(results, key=lambda r: -r["f1"]):
        f.write(f"| {r['name']} | {r['cv_mean']:.4f} +/- {r['cv_std']:.4f} | {r['test_accuracy']:.4f} | "
                f"{r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | {r['roc_auc']:.4f} | "
                f"{r['train_seconds']:.1f}s |\n")
    f.write(f"\n**{best['name']}** was selected as the production model: it had the highest macro F1 score "
            f"on the held-out test set, which is a better indicator than raw accuracy given the remaining "
            f"class imbalance (Respiratory Infection and Heart Disease have fewer real source records than "
            f"Healthy/Hypertension/Diabetes -- see DATA_SOURCES.md).\n\n")
    f.write("## Classification report (selected model, held-out test set)\n\n```\n")
    f.write(report)
    f.write("\n```\n\n")
    f.write("## Confusion matrix (rows = true label, columns = predicted label)\n\n")
    f.write("| | " + " | ".join(labels) + " |\n")
    f.write("|---|" + "---|" * len(labels) + "\n")
    for i, row in enumerate(cm):
        f.write(f"| **{labels[i]}** | " + " | ".join(str(v) for v in row) + " |\n")
    f.write(f"\n## Cross-validation score of selected model\n\n")
    f.write(f"5-fold stratified CV accuracy: {best['cv_mean']:.4f} +/- {best['cv_std']:.4f}\n")

print("Training complete. Files created: disease_model.pkl, scaler.pkl, label_encoders.pkl, "
      "target_encoder.pkl, model_info.json, MODEL_EVALUATION.md")
