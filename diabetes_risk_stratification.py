"""
Diabetes Risk Stratification using Machine Learning
=====================================================
Dataset: Pima Indians Diabetes Dataset (free, public domain)
Source used here: raw.githubusercontent.com/jbrownlee/Datasets
Original source: National Institute of Diabetes and Digestive and Kidney
Diseases (NIDDK), distributed via UCI Machine Learning Repository / Kaggle.

Goal: Predict a patient's probability of developing/having diabetes, then
stratify patients into Low / Moderate / High risk tiers that a clinician
can act on -- this is the essence of "risk stratification" as opposed to
plain binary classification.
"""

import numpy as np
import pandas as pd
import os
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (roc_auc_score, roc_curve, confusion_matrix,
                              classification_report, brier_score_loss)
import matplotlib.pyplot as plt

RANDOM_STATE = 42

# ---------------------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------------------
columns = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
           "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"]
#df = pd.read_csv("diabetes.csv", names=columns)
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, "diabetes_pima_dataset.csv")

df = pd.read_csv(csv_path, names=columns)
print("Shape:", df.shape)
print(df["Outcome"].value_counts(normalize=True).rename("proportion"))

# ---------------------------------------------------------------------
# 2. CLEAN DATA
#    In this dataset, 0 is used as a missing-value placeholder for
#    physiologically impossible zeros (e.g. Glucose = 0, BMI = 0).
# ---------------------------------------------------------------------
zero_as_missing = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
df[zero_as_missing] = df[zero_as_missing].replace(0, np.nan)

X = df.drop(columns=["Outcome"])
y = df["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# ---------------------------------------------------------------------
# 3. BUILD PIPELINES (impute -> scale -> model)
#    Three models representative of the methods used in the lecture:
#    interpretable (Logistic Regression) vs. ensemble (RF, GBM)
# ---------------------------------------------------------------------
models = {
    "Logistic Regression": Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced",
                                    random_state=RANDOM_STATE)),
    ]),
    "Random Forest": Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("clf", RandomForestClassifier(n_estimators=300, max_depth=5,
                                        class_weight="balanced",
                                        random_state=RANDOM_STATE)),
    ]),
    "Gradient Boosting": Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("clf", GradientBoostingClassifier(n_estimators=200, max_depth=3,
                                            learning_rate=0.05,
                                            random_state=RANDOM_STATE)),
    ]),
}

# ---------------------------------------------------------------------
# 4. TRAIN + CROSS-VALIDATE + EVALUATE (AUC is the key metric for
#    risk stratification because we care about ranking risk, not just
#    a single threshold decision)
# ---------------------------------------------------------------------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
results = {}

for name, pipe in models.items():
    cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]
    test_auc = roc_auc_score(y_test, proba)
    results[name] = {"pipe": pipe, "proba": proba,
                      "cv_auc_mean": cv_auc.mean(), "cv_auc_std": cv_auc.std(),
                      "test_auc": test_auc}
    print(f"\n{name}")
    print(f"  5-fold CV AUC : {cv_auc.mean():.3f} +/- {cv_auc.std():.3f}")
    print(f"  Held-out AUC  : {test_auc:.3f}")
    print(f"  Brier score   : {brier_score_loss(y_test, proba):.3f}")

# Pick the best model by held-out AUC
best_name = max(results, key=lambda k: results[k]["test_auc"])
best = results[best_name]
print(f"\nBest model: {best_name} (AUC = {best['test_auc']:.3f})")

y_pred = (best["proba"] >= 0.5).astype(int)
print("\nClassification report @ 0.5 threshold:")
print(classification_report(y_test, y_pred, target_names=["No Diabetes", "Diabetes"]))

# ---------------------------------------------------------------------
# 5. RISK STRATIFICATION -- turn a continuous probability into
#    clinically actionable tiers (this is the real deliverable, not
#    just a yes/no prediction)
# ---------------------------------------------------------------------
def stratify_risk(prob):
    """Map predicted probability of diabetes to a risk tier."""
    if prob < 0.20:
        return "Low"
    elif prob < 0.50:
        return "Moderate"
    elif prob < 0.75:
        return "High"
    else:
        return "Very High"

test_report = X_test.copy()
test_report["TrueOutcome"] = y_test.values
test_report["PredictedProbability"] = best["proba"]
test_report["RiskTier"] = test_report["PredictedProbability"].apply(stratify_risk)

print("\nRisk tier distribution on held-out patients:")
print(test_report["RiskTier"].value_counts())

print("\nDiabetes prevalence (true positive rate) observed within each tier:")
print(test_report.groupby("RiskTier")["TrueOutcome"].mean().round(2))

# Example: score a brand-new patient
new_patient = pd.DataFrame([{
    "Pregnancies": 2, "Glucose": 150, "BloodPressure": 78,
    "SkinThickness": 32, "Insulin": 130, "BMI": 31.5,
    "DiabetesPedigreeFunction": 0.55, "Age": 44
}])
prob_new = best["pipe"].predict_proba(new_patient)[0, 1]
print(f"\nNew patient predicted probability of diabetes: {prob_new:.2f}")
print(f"New patient risk tier: {stratify_risk(prob_new)}")

# ---------------------------------------------------------------------
# 6. PLOTS: ROC curve + calibration-style risk tier chart (used in slides)
# ---------------------------------------------------------------------
plt.figure(figsize=(6, 5))
for name, r in results.items():
    fpr, tpr, _ = roc_curve(y_test, r["proba"])
    plt.plot(fpr, tpr, label=f"{name} (AUC={r['test_auc']:.2f})")
plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves - Diabetes Risk Models")
plt.legend()
plt.tight_layout()
plt.savefig("roc_curve.png", dpi=150)
plt.close()

tier_order = ["Low", "Moderate", "High", "Very High"]
prevalence = test_report.groupby("RiskTier")["TrueOutcome"].mean().reindex(tier_order)
plt.figure(figsize=(6, 5))
prevalence.plot(kind="bar", color=["#2C5F2D", "#97BC62", "#F9A825", "#C62828"])
plt.ylabel("Observed diabetes rate")
plt.title("Observed Diabetes Rate by Predicted Risk Tier")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("risk_tier_chart.png", dpi=150)
plt.close()

print("\nSaved: roc_curve.png, risk_tier_chart.png")
