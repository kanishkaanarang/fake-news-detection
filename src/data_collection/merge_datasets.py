import pandas as pd

# Paths
ISOT_REAL_PATH = "data/raw/True.csv"
ISOT_FAKE_PATH = "data/raw/Fake.csv"
NEWSAPI_REAL_PATH = "data/raw/newsapi_real_news.csv"

OUTPUT_PATH = "data/processed/combined_training_data.csv"


def clean_isot(df):
    df["text"] = df["title"] + ". " + df["text"]
    df = df[["text"]]
    return df


def main():
    print("Loading ISOT datasets...")
    df_real_isot = pd.read_csv(ISOT_REAL_PATH)
    df_fake_isot = pd.read_csv(ISOT_FAKE_PATH)

    print("Loading NewsAPI dataset...")
    df_real_newsapi = pd.read_csv(NEWSAPI_REAL_PATH)

    # Clean ISOT
    df_real_isot = clean_isot(df_real_isot)
    df_fake_isot = clean_isot(df_fake_isot)

    # Label them
    df_real_isot["label"] = 1
    df_fake_isot["label"] = 0

    # NewsAPI is already labeled 1
    df_real_newsapi = df_real_newsapi[["text", "label"]]

    print("Merging real datasets...")
    df_real_combined = pd.concat(
        [df_real_isot, df_real_newsapi],
        ignore_index=True
    )

    print("Balancing dataset...")
    # Balance by sampling fake to match real count
    df_fake_balanced = df_fake_isot.sample(
        n=len(df_real_combined),
        random_state=42
    )

    df_final = pd.concat(
        [df_real_combined, df_fake_balanced],
        ignore_index=True
    )

    df_final = df_final.sample(frac=1, random_state=42).reset_index(drop=True)

    df_final.to_csv(OUTPUT_PATH, index=False)

    print("Final dataset size:", df_final.shape)
    print("Saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
