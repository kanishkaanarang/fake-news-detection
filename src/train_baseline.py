from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

def train_logistic_regression(X_train, y_train):
    """
    Train Logistic Regression classifier.
    """
    model = LogisticRegression(
        max_iter=1000,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model


def train_naive_bayes(X_train, y_train):
    """
    Train Multinomial Naive Bayes classifier.
    """
    model = MultinomialNB()
    model.fit(X_train, y_train)
    return model
