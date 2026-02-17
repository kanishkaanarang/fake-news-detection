import pandas as pd

from src.preprocessing import clean_text
from src.features import build_tfidf_vectorizer

# -----------------------------
# 1. Load processed data
# -----------------------------
data_path = "data/processed/news_labeled.csv"
df = pd.read_csv(data_path)

print("Dataset loaded:", df.shape)


# -----------------------------
# 2. Clean the text
# -----------------------------
df["clean_text"] = df["text"].apply(clean_text)

print("Text cleaning completed.")


# -----------------------------
# 3. Build TF-IDF features
# -----------------------------
vectorizer = build_tfidf_vectorizer()

X = vectorizer.fit_transform(df["clean_text"])
y = df["label"]

print("TF-IDF feature matrix shape:", X.shape)


# -----------------------------
# 4. Save outputs
# -----------------------------
import joblib

joblib.dump(vectorizer, "data/processed/tfidf_vectorizer.pkl")
joblib.dump(X, "data/processed/X_tfidf.pkl")
joblib.dump(y, "data/processed/y_labels.pkl")

print("✅ TF-IDF features and labels saved.")
