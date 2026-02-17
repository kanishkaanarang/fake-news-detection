from gnews import GNews
import re

TRUSTED_SOURCES = {
    "reuters",
    "associated press",
    "ap news",
    "bbc",
    "bbc news",
    "the guardian",
    "al jazeera"
}

class CrossSourceVerifier:
    def __init__(self, max_results=10):
        self.google_news = GNews(
            language="en",
            country="US",
            max_results=max_results
        )

    def _clean_query(self, text: str) -> str:
        """
        Clean raw text into a safe search query.
        """
        # Remove newlines and extra spaces
        text = re.sub(r"\s+", " ", text)

        # Remove non-alphanumeric characters (keep spaces)
        text = re.sub(r"[^a-zA-Z0-9 ]", "", text)

        # Keep it short (Google News works best with concise queries)
        words = text.split()[:12]

        return " ".join(words)

    def verify(self, text: str) -> dict:
        """
        Check whether a news claim appears across trusted sources.
        """

        query = self._clean_query(text)

        if not query:
            return {
                "corroboration": False,
                "trusted_source_count": 0,
                "total_sources": 0,
                "sources": []
            }

        try:
            articles = self.google_news.get_news(query)
        except Exception as e:
            return {
                "corroboration": False,
                "trusted_source_count": 0,
                "total_sources": 0,
                "sources": [],
                "error": str(e)
            }

        if not articles:
            return {
                "corroboration": False,
                "trusted_source_count": 0,
                "total_sources": 0,
                "sources": []
            }

        sources = []
        trusted_count = 0

        for article in articles:
            raw_source = article.get("publisher", "")
            source_name = str(raw_source).lower()

            sources.append(source_name)

            for trusted in TRUSTED_SOURCES:
                if trusted in source_name:
                    trusted_count += 1
                    break

        return {
            "corroboration": trusted_count >= 2,
            "trusted_source_count": trusted_count,
            "total_sources": len(set(sources)),
            "sources": list(set(sources))
        }
