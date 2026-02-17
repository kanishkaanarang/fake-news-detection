from src.predict_bert import FakeNewsPredictor
from src.cross_source_verification import CrossSourceVerifier

class TrustedFakeNewsSystem:
    def __init__(self):
        self.predictor = FakeNewsPredictor()
        self.verifier = CrossSourceVerifier()

    def analyze(self, text: str) -> dict:
        """
        Run full fake news analysis with verification.
        """

        # 1. Model prediction
        model_result = self.predictor.predict(text)
        confidence = model_result["confidence"]
        prediction = model_result["prediction"]

        # 2. Cross-source verification (use short query)
        verification_result = self.verifier.verify(text[:200])

        corroborated = verification_result["corroboration"]
        trusted_sources = verification_result["trusted_source_count"]

        # 3. Decision logic
        if confidence >= 0.9 and not corroborated:
            final_status = "High Risk – Not Corroborated"
        elif confidence >= 0.9 and corroborated:
            final_status = "Conflicting Signals – Needs Review"
        elif confidence < 0.7:
            final_status = "Uncertain – Low Confidence"
        else:
            final_status = "Moderate Risk – Verify Manually"

        return {
            "model_prediction": prediction,
            "confidence": confidence,
            "cross_source_corroboration": corroborated,
            "trusted_sources_found": trusted_sources,
            "final_verdict": final_status,
            "sources_checked": verification_result["sources"]
        }
