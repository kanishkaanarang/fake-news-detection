from src.predict_bert import FakeNewsPredictor

if __name__ == "__main__":
    predictor = FakeNewsPredictor()

    sample_text = """
    The government announced a new economic policy today aimed at reducing inflation
    and stabilizing the job market, according to official sources.
    """

    result = predictor.predict(sample_text)

    print("Prediction:", result["prediction"])
    print("Confidence:", result["confidence"])
