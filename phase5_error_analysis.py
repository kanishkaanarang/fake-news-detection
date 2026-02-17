import pandas as pd
import joblib
import numpy as np

from sklearn.model_selection import train_test_split

# -----------------------------
# 1. Load data and model
# -----------------------------
df = pd.read_csv("data/processed/news_labeled.csv")

vectorizer = joblib.load("data/processed/tfidf_vectorizer.pkl")
model = joblib.load("data/processed/logistic_regression.pkl")

# -----------------------------
# 2. Recreate features
# -----------------------------
X = vectorizer.transform(df["text"])
y = df["label"]

X_train, X_test, y_train, y_test, df_train, df_test = train_test_split(
    X, y, df,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -----------------------------
# 3. Predictions
# -----------------------------
y_pred = model.predict(X_test)

df_test = df_test.copy()
df_test["predicted_label"] = y_pred

# -----------------------------
# 4. Identify errors
# -----------------------------
false_negatives = df_test[
    (df_test["label"] == 0) & (df_test["predicted_label"] == 1)
]

false_positives = df_test[
    (df_test["label"] == 1) & (df_test["predicted_label"] == 0)
]

print("False Negatives (Fake → Real):", len(false_negatives))
print("False Positives (Real → Fake):", len(false_positives))

# -----------------------------
# 5. Save error samples
# -----------------------------
false_negatives.head(10).to_csv(
    "data/processed/false_negatives.csv", index=False
)

false_positives.head(10).to_csv(
    "data/processed/false_positives.csv", index=False
)

print("✅ Error samples saved.")
