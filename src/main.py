import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, recall_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# ==========================
# SETUP FOLDERS
# ==========================
os.makedirs("../figures", exist_ok=True)
os.makedirs("../results", exist_ok=True)

print("Folders ready.")

# ==========================
# 1. LOAD DATA
# ==========================
print("Loading dataset...")
df = pd.read_csv("/Users/mac/Downloads/Advanced_Statistics_Assignment_2.1/data/DataCoSupplyChainDataset.csv", encoding="latin1")

# ==========================
# 2. CLEAN DATA
# ==========================
print("Cleaning dataset...")
df = df.drop_duplicates()
df = df.fillna(0)

# ==========================
# 3. CREATE TARGET VARIABLES
# ==========================
print("Creating target variables...")
df['fraud'] = np.where(df['Order Status'] == 'SUSPECTED_FRAUD', 1, 0)
df['late_delivery'] = np.where(df['Delivery Status'] == 'Late delivery', 1, 0)

# ==========================
# 4. ENCODE CATEGORICAL VARIABLES
# ==========================
print("Encoding categorical variables...")
le = LabelEncoder()
categorical_cols = df.select_dtypes(include="object").columns

for col in categorical_cols:
    df[col] = le.fit_transform(df[col].astype(str))

# ==========================
# 5. PREPARE X & y
# ==========================
X = df.drop(['fraud', 'late_delivery'], axis=1)
y_fraud = df['fraud']
y_late = df['late_delivery']

# ==========================
# 6. TRAIN-TEST SPLIT 80/20
# ==========================
print("Splitting data 80/20...")
X_train_f, X_test_f, y_train_f, y_test_f = train_test_split(X, y_fraud, test_size=0.2, random_state=42)
X_train_l, X_test_l, y_train_l, y_test_l = train_test_split(X, y_late, test_size=0.2, random_state=42)

# ==========================
# 7. MODELS
# ==========================
models = {
    "Logistic Regression": LogisticRegression(max_iter=200),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42)
}

def evaluate(model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    return accuracy_score(y_test, pred), recall_score(y_test, pred), f1_score(y_test, pred)

# ==========================
# 8. TRAIN AND SAVE RESULTS
# ==========================
fraud_rows = []
late_rows = []

print("\nTraining models...")

for name, model in models.items():
    acc, rec, f1 = evaluate(model, X_train_f, X_test_f, y_train_f, y_test_f)
    fraud_rows.append([name, acc, rec, f1])

    acc2, rec2, f12 = evaluate(model, X_train_l, X_test_l, y_train_l, y_test_l)
    late_rows.append([name, acc2, rec2, f12])

fraud_df = pd.DataFrame(fraud_rows, columns=["Model", "Accuracy", "Recall", "F1"])
late_df = pd.DataFrame(late_rows, columns=["Model", "Accuracy", "Recall", "F1"])

fraud_df.to_csv("/Users/mac/Downloads/Advanced_Statistics_Assignment_2.1/results/fraud_results.csv", index=False)
late_df.to_csv("/Users/mac/Downloads/Advanced_Statistics_Assignment_2.1/results/late_results.csv", index=False)

# ==========================
# 9. PRINT RESULTS AS TABLES
# ==========================
print("\n============== FRAUD RESULTS ==============")
print(fraud_df.to_string(index=False))

print("\n============== LATE DELIVERY RESULTS ==============")
print(late_df.to_string(index=False))

# ==========================
# 10. FEATURE IMPORTANCES
# ==========================
print("\nGenerating feature importance plots...")

# Fraud
rf_fraud = RandomForestClassifier(n_estimators=200, random_state=42)
rf_fraud.fit(X_train_f, y_train_f)

importances = rf_fraud.feature_importances_
idx = np.argsort(importances)[-5:]

plt.figure(figsize=(8,5))
plt.barh(range(5), importances[idx])
plt.yticks(range(5), X.columns[idx])
plt.title("Top 5 Features - Fraud Detection")
plt.savefig("/Users/mac/Downloads/Advanced_Statistics_Assignment_2.1/figures/fraud_features.png")
plt.close()

# Late delivery
rf_late = RandomForestClassifier(n_estimators=200, random_state=42)
rf_late.fit(X_train_l, y_train_l)

importances2 = rf_late.feature_importances_
idx2 = np.argsort(importances2)[-5:]

plt.figure(figsize=(8,5))
plt.barh(range(5), importances2[idx2])
plt.yticks(range(5), X.columns[idx2])
plt.title("Top 5 Features - Late Delivery")
plt.savefig("/Users/mac/Downloads/Advanced_Statistics_Assignment_2.1/late_features.png")
plt.close()

print("\nAll results and figures saved successfully!")
