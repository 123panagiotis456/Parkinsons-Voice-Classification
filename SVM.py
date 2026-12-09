import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_curve, auc
)

# Φόρτωση δεδομένων
df = pd.read_csv("./parkinsons.data")
df = df.drop(columns=["name"])
X = df.drop(columns=["status"])
y = df["status"]

# Διαχωρισμός και scaling (fit μόνο στο training για αποφυγή data leakage)
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_raw)
X_test  = scaler.transform(X_test_raw)

# Εκπαίδευση SVM με RBF kernel και ενεργοποιημένο probability για ROC
svm = SVC(kernel="rbf", C=1.0, gamma='scale', probability=True, random_state=42)
svm.fit(X_train, y_train)

# Προβλέψεις
y_pred = svm.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"SVM Accuracy: {accuracy*100:.2f}%")
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# ROC & AUC
y_proba = svm.predict_proba(X_test)[:, 1]
fpr, tpr, _ = roc_curve(y_test, y_proba)
roc_auc = auc(fpr, tpr)
print(f"\nROC AUC: {roc_auc:.4f}")

# Γράφημα ROC
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, linewidth=2, label=f"SVM (AUC = {roc_auc:.3f})")
plt.plot([0, 1], [0, 1], linestyle="--", linewidth=2, label="Random")
plt.title("ROC Curve - SVM (RBF Kernel)")
plt.xlabel("False Positive Rate (1 - Specificity)")
plt.ylabel("True Positive Rate (Sensitivity)")
plt.legend(loc="lower right")
plt.grid(True)
plt.tight_layout()
plt.show()
