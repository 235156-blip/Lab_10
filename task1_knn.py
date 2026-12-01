import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

df = pd.read_csv("bank.csv", sep=";")

numeric = ["age", "balance"]
categorical = ["job", "housing"]
X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

preprocessing = ColumnTransformer([
    ("numbers", StandardScaler(), numeric),
    ("categories", OneHotEncoder(handle_unknown="ignore"), categorical),
])

knn_pipeline = Pipeline([
    ("prepare", preprocessing),
    ("model", KNeighborsClassifier(n_neighbors=3)),
])

knn_pipeline.fit(X_train, y_train)
predicted = knn_pipeline.predict(X_test)
probability = knn_pipeline.predict_proba(X_test)[:, 1]

cm = confusion_matrix(y_test, predicted)
precision = round(precision_score(y_test, predicted, zero_division=0), 3)
recall = round(recall_score(y_test, predicted, zero_division=0), 3)
f1 = round(f1_score(y_test, predicted, zero_division=0), 3)
roc_auc = round(roc_auc_score(y_test, probability), 3)

output = "\n".join([
    f"Dataset rows: {len(df)}",
    f"Train/test rows: {len(X_train)} / {len(X_test)}",
    "Confusion matrix:",
    str(cm),
    f"Precision: {precision:.3f}",
    f"Recall: {recall:.3f}",
    f"F1-score: {f1:.3f}",
    f"ROC-AUC: {roc_auc:.3f}",
    "",
    "False Positive (FP): The model predicts a customer will subscribe to a term deposit, but they actually do not (wasting outreach effort).",
    "False Negative (FN): The model predicts a customer will not subscribe, when they actually would have subscribed (missing a potential subscriber).",
])

print(output)
with open("task1_results.txt", "w", encoding="utf-8") as f:
    f.write(output + "\n")
