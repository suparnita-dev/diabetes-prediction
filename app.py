# =====================================================
# COMPLETE ADVANCED DIABETES PREDICTION PROJECT
# Basic + High Version Combined
# =====================================================

# -----------------------------
# IMPORT LIBRARIES
# -----------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# -----------------------------
# LOAD DATASET
# -----------------------------

columns = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
    "Outcome"
]

df = pd.read_csv("diabetes.csv", names=columns)

print("\n===================================")
print(" DATASET LOADED SUCCESSFULLY ")
print("===================================\n")

# -----------------------------
# BASIC DATA ANALYSIS
# -----------------------------

print("FIRST 5 ROWS:\n")
print(df.head())

print("\n===================================")
print(" DATASET SHAPE ")
print("===================================\n")

print(df.shape)

print("\n===================================")
print(" DATASET INFORMATION ")
print("===================================\n")

print(df.info())

print("\n===================================")
print(" MISSING VALUES ")
print("===================================\n")

print(df.isnull().sum())

# -----------------------------
# DATA CLEANING
# -----------------------------

replace_columns = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

for column in replace_columns:
    df[column] = df[column].replace(0, df[column].median())

print("\n===================================")
print(" DATA CLEANING COMPLETED ")
print("===================================\n")

# -----------------------------
# DATA VISUALIZATION
# -----------------------------

# Heatmap
plt.figure(figsize=(10,8))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("heatmap.png")
plt.close()

# Outcome Count
plt.figure(figsize=(6,4))
sns.countplot(x="Outcome", data=df)
plt.title("Diabetes Outcome Count")
plt.savefig("outcome_count.png")
plt.close()

# Glucose Distribution
plt.figure(figsize=(8,5))
sns.histplot(df["Glucose"], kde=True)
plt.title("Glucose Distribution")
plt.savefig("glucose_distribution.png")
plt.close()

# BMI Distribution
plt.figure(figsize=(8,5))
sns.histplot(df["BMI"], kde=True)
plt.title("BMI Distribution")
plt.savefig("bmi_distribution.png")
plt.close()

print("VISUALIZATIONS SAVED SUCCESSFULLY!")

# -----------------------------
# FEATURE & TARGET SPLIT
# -----------------------------

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# -----------------------------
# FEATURE SCALING
# -----------------------------

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# -----------------------------
# TRAIN TEST SPLIT
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42
)

# =====================================================
# MODEL 1 : LOGISTIC REGRESSION
# =====================================================

print("\n===================================")
print(" TRAINING LOGISTIC REGRESSION ")
print("===================================\n")

lr_model = LogisticRegression(max_iter=1000)

lr_model.fit(X_train, y_train)

lr_pred = lr_model.predict(X_test)

lr_accuracy = accuracy_score(y_test, lr_pred)

lr_auc = roc_auc_score(y_test, lr_pred)

print(f"Accuracy: {lr_accuracy * 100:.2f}%")

print(f"ROC-AUC Score: {lr_auc:.2f}")

print("\nCLASSIFICATION REPORT:\n")

print(classification_report(y_test, lr_pred))

print("\nCONFUSION MATRIX:\n")

print(confusion_matrix(y_test, lr_pred))

# Logistic Regression Confusion Matrix
plt.figure(figsize=(5,4))
sns.heatmap(
    confusion_matrix(y_test, lr_pred),
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Logistic Regression Confusion Matrix")

plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig("logistic_confusion_matrix.png")
plt.close()

# =====================================================
# MODEL 2 : RANDOM FOREST
# =====================================================

print("\n===================================")
print(" TRAINING RANDOM FOREST ")
print("===================================\n")

rf_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

rf_accuracy = accuracy_score(y_test, rf_pred)

rf_auc = roc_auc_score(y_test, rf_pred)

print(f"Accuracy: {rf_accuracy * 100:.2f}%")

print(f"ROC-AUC Score: {rf_auc:.2f}")

print("\nCLASSIFICATION REPORT:\n")

print(classification_report(y_test, rf_pred))

print("\nCONFUSION MATRIX:\n")

print(confusion_matrix(y_test, rf_pred))

# Random Forest Confusion Matrix
plt.figure(figsize=(5,4))
sns.heatmap(
    confusion_matrix(y_test, rf_pred),
    annot=True,
    fmt="d",
    cmap="Greens"
)

plt.title("Random Forest Confusion Matrix")

plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig("randomforest_confusion_matrix.png")
plt.close()

# =====================================================
# MODEL COMPARISON
# =====================================================

print("\n===================================")
print(" MODEL COMPARISON ")
print("===================================\n")

print(f"Logistic Regression Accuracy : {lr_accuracy*100:.2f}%")
print(f"Random Forest Accuracy       : {rf_accuracy*100:.2f}%")

# Select Best Model
if rf_accuracy > lr_accuracy:
    best_model = rf_model
    best_name = "Random Forest"
    best_prediction = rf_pred
else:
    best_model = lr_model
    best_name = "Logistic Regression"
    best_prediction = lr_pred

print(f"\nBEST MODEL : {best_name}")

# =====================================================
# FEATURE IMPORTANCE
# =====================================================

if best_name == "Random Forest":

    importance = pd.DataFrame({
        "Feature": X.columns,
        "Importance": rf_model.feature_importances_
    })

    importance = importance.sort_values(
        by="Importance",
        ascending=False
    )

    print("\n===================================")
    print(" FEATURE IMPORTANCE ")
    print("===================================\n")

    print(importance)

    plt.figure(figsize=(8,5))

    sns.barplot(
        x="Importance",
        y="Feature",
        data=importance
    )

    plt.title("Feature Importance")

    plt.savefig("feature_importance.png")

    plt.close()

# =====================================================
# CUSTOM PATIENT PREDICTION
# =====================================================

print("\n===================================")
print(" CUSTOM PATIENT PREDICTION ")
print("===================================\n")

sample_patient = np.array([
    [2, 120, 70, 20, 79, 25.0, 0.5, 30]
])

sample_scaled = scaler.transform(sample_patient)

prediction = best_model.predict(sample_scaled)

if prediction[0] == 1:
    print("Patient is likely DIABETIC")
else:
    print("Patient is NOT diabetic")

# =====================================================
# FINAL OUTPUT
# =====================================================

print("\n===================================")
print(" PROJECT COMPLETED SUCCESSFULLY ")
print("===================================\n")

print("Generated Files:")
print("1. heatmap.png")
print("2. outcome_count.png")
print("3. glucose_distribution.png")
print("4. bmi_distribution.png")
print("5. logistic_confusion_matrix.png")
print("6. randomforest_confusion_matrix.png")
print("7. feature_importance.png")