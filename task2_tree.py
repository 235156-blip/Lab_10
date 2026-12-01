import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

df = pd.read_csv("bank.csv", sep=";")

numeric = ["balance", "campaign"]
categorical = ["education", "marital"]
X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

preprocessing = ColumnTransformer([
    ("numbers", StandardScaler(), numeric),
    ("categories", OneHotEncoder(handle_unknown="ignore"), categorical),
])

lines = []
scores_by_depth = {}

for depth in [4, 8]:
    tree_pipeline = Pipeline([
        ("prepare", preprocessing),
        ("model", DecisionTreeClassifier(max_depth=depth, random_state=42)),
    ])

    tree_pipeline.fit(X_train, y_train)
    predicted = tree_pipeline.predict(X_test)
    probability = tree_pipeline.predict_proba(X_test)[:, 1]

    cm = confusion_matrix(y_test, predicted)
    precision = round(precision_score(y_test, predicted, zero_division=0), 3)
    recall = round(recall_score(y_test, predicted, zero_division=0), 3)
    f1 = round(f1_score(y_test, predicted, zero_division=0), 3)
    roc_auc = round(roc_auc_score(y_test, probability), 3)

    scores_by_depth[depth] = (f1, roc_auc)

    lines.extend([
        f"Depth {depth}:",
        "Confusion matrix:",
        str(cm),
        f"Precision: {precision:.3f}",
        f"Recall: {recall:.3f}",
        f"F1-score: {f1:.3f}",
        f"ROC-AUC: {roc_auc:.3f}",
        "",
    ])

f1_4, auc_4 = scores_by_depth[4]
f1_8, auc_8 = scores_by_depth[8]

lines.extend([
    "Comparison:",
    "depth | F1-score | ROC-AUC",
    "------+----------+--------",
    f"4     | {f1_4:<8.3f} | {auc_4:.3f}",
    f"8     | {f1_8:<8.3f} | {auc_8:.3f}",
    "",
])

if f1_8 > f1_4:
    summary_sentence = "Depth 8 has the better test F1-score than Depth 4."
elif f1_4 > f1_8:
    summary_sentence = "Depth 4 has the better test F1-score than Depth 8."
else:
    summary_sentence = "Both Depth 4 and Depth 8 have the same test F1-score."

lines.append(summary_sentence)

output = "\n".join(lines)
print(output)
with open("task2_results.txt", "w", encoding="utf-8") as f:
    f.write(output + "\n")
