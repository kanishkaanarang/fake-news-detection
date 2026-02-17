import pandas as pd

# -----------------------------
# 1. Load raw data
# -----------------------------
fake_path = "data/raw/Fake.csv"
true_path = "data/raw/True.csv"

fake_df = pd.read_csv(fake_path)
true_df = pd.read_csv(true_path)

print("Fake news shape:", fake_df.shape)
print("Real news shape:", true_df.shape)


# -----------------------------
# 2. Add labels
# -----------------------------
fake_df["label"] = 0   # 0 = Fake
true_df["label"] = 1   # 1 = Real


# -----------------------------
# 3. Combine & shuffle
# -----------------------------
df = pd.concat([fake_df, true_df], axis=0)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)


# -----------------------------
# 4. Keep only needed columns
# -----------------------------
df = df[["text", "label"]]


# -----------------------------
# 5. Sanity checks
# -----------------------------
print("\nFinal dataset info:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())


# -----------------------------
# 6. Save processed data
# -----------------------------
output_path = "data/processed/news_labeled.csv"
df.to_csv(output_path, index=False)

print(f"\n✅ Processed data saved to: {output_path}")
