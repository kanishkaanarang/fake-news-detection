import torch
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification


class FakeNewsPredictor:
    def __init__(self, model_path="kanishkaanarang/fake-news-bert-v2"):
        """
        Load tokenizer and model from local directory.
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = DistilBertTokenizerFast.from_pretrained(model_path)
        self.model = DistilBertForSequenceClassification.from_pretrained(model_path)

        self.model.to(self.device)
        self.model.eval()

        # Temperature for calibration (reduce overconfidence)
        self.temperature = 1.3

    def predict(self, text: str) -> dict:
        """
        Predict whether a news article is Fake or Real.
        Returns label and calibrated confidence.
        """

        inputs = self.tokenizer(
            text,
            truncation=True,
            padding=True,
            max_length=256,
            return_tensors="pt"
        )

        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)

            # Apply temperature scaling
            logits = outputs.logits / self.temperature
            probs = torch.softmax(logits, dim=1)

        predicted_class = torch.argmax(probs, dim=1).item()
        confidence = float(probs[0][predicted_class])

        label_map = {0: "Fake News", 1: "Real News"}

        return {
            "prediction": label_map[predicted_class],
            "confidence": round(confidence, 4)
        }
