import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

df = pd.read_csv("bank.csv", sep=";")

numeric = ["age", "balance", "campaign", "previous"]
categorical = ["job", "education", "housing", "loan"]
X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp
)

preprocessing = ColumnTransformer([
    ("numbers", StandardScaler(), numeric),
    ("categories", OneHotEncoder(handle_unknown="ignore"), categorical),
])

candidates = [
    ("KNN (n_neighbors=3)", KNeighborsClassifier(n_neighbors=3)),
    ("KNN (n_neighbors=5)", KNeighborsClassifier(n_neighbors=5)),
    ("KNN (n_neighbors=9)", KNeighborsClassifier(n_neighbors=9)),
    ("Decision Tree (max_depth=3)", DecisionTreeClassifier(max_depth=3, random_state=42)),
    ("Decision Tree (max_depth=5)", DecisionTreeClassifier(max_depth=5, random_state=42)),
    ("Decision Tree (max_depth=8)", DecisionTreeClassifier(max_depth=8, random_state=42)),
]

lines = ["Six candidate models and their validation F1-scores:"]

best_label = None
best_model = None
best_val_f1 = -1.0

for label, estimator in candidates:
    pipe = Pipeline([
        ("prepare", preprocessing),
        ("model", estimator),
    ])
    pipe.fit(X_train, y_train)
    val_pred = pipe.predict(X_val)
    val_f1 = round(f1_score(y_val, val_pred, zero_division=0), 3)

    lines.append(f"- {label}: {val_f1:.3f}")

    if val_f1 > best_val_f1:
        best_val_f1 = val_f1
        best_label = label
        best_model = pipe

test_pred = best_model.predict(X_test)
test_prob = best_model.predict_proba(X_test)[:, 1]

cm = confusion_matrix(y_test, test_pred)
precision = round(precision_score(y_test, test_pred, zero_division=0), 3)
recall = round(recall_score(y_test, test_pred, zero_division=0), 3)
f1 = round(f1_score(y_test, test_pred, zero_division=0), 3)
roc_auc = round(roc_auc_score(y_test, test_prob), 3)

lines.extend([
    "",
    f"Chosen classifier and setting: {best_label} (Validation F1-score: {best_val_f1:.3f})",
    "",
    "Final test evaluation:",
    "Confusion matrix:",
    str(cm),
    f"Precision: {precision:.3f}",
    f"Recall: {recall:.3f}",
    f"F1-score: {f1:.3f}",
    f"ROC-AUC: {roc_auc:.3f}",
    "",
    "Conclusion on false negatives and recall:",
    "Because term deposit subscribers ('yes') are a minority class in the dataset, the model produces notable false negatives and a relatively low recall score. Missing true subscribers means fewer interested clients are reached during campaigns. Adjusting the classification threshold or addressing class imbalance would help raise recall when capturing potential subscribers is important.",
])

output = "\n".join(lines)
print(output)
with open("task3_results.txt", "w", encoding="utf-8") as f:
    f.write(output + "\n")
