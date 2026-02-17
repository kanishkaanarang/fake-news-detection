import re

def clean_text(text: str) -> str:
    """
    Clean raw news text.

    Steps:
    1. Convert to lowercase
    2. Remove URLs
    3. Remove numbers & special characters
    4. Remove extra spaces
    """

    # 1. Lowercase
    text = text.lower()

    # 2. Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # 3. Remove numbers & special characters
    text = re.sub(r"[^a-z\s]", "", text)

    # 4. Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text
