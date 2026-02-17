from sklearn.feature_extraction.text import TfidfVectorizer

def build_tfidf_vectorizer():
    """
    Create and return a TF-IDF vectorizer.
    """

    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        min_df=5,
        max_df=0.8
    )

    return vectorizer
