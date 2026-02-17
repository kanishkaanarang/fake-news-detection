import joblib
from sklearn.model_selection import train_test_split

from src.train_baseline import train_logistic_regression, train_naive_bayes
from src.evaluate import evaluate_model

# -----------------------------
# 1. Load features & labels
# -----------------------------
X = joblib.load("data/processed/X_tfidf.pkl")
y = joblib.load("data/processed/y_labels.pkl")

print("Features and labels loaded.")


# -----------------------------
# 2. Train-test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Train-test split completed.")


# -----------------------------
# 3. Train Logistic Regression
# -----------------------------
lr_model = train_logistic_regression(X_train, y_train)
evaluate_model(lr_model, X_test, y_test, "Logistic Regression")


# -----------------------------
# 4. Train Naive Bayes
# -----------------------------
nb_model = train_naive_bayes(X_train, y_train)
evaluate_model(nb_model, X_test, y_test, "Naive Bayes")


# -----------------------------
# 5. Save trained models
# -----------------------------
joblib.dump(lr_model, "data/processed/logistic_regression.pkl")
joblib.dump(nb_model, "data/processed/naive_bayes.pkl")

print("✅ Models trained and saved.")
