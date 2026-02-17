import requests
import pandas as pd
import time

API_KEY = "b4eeb439f00d44f69d491bfcb7e070ee"

BASE_URL = "https://newsapi.org/v2/top-headlines"

def fetch_articles(query=None, page_size=100):
    params = {
        "apiKey": API_KEY,
        "language": "en",
        "pageSize": page_size,
        "page": 1
    }

    if query:
        params["q"] = query

    response = requests.get(BASE_URL, params=params)

    if response.status_code != 200:
        print("Error:", response.json())
        return []

    data = response.json()
    return data.get("articles", [])


def collect_real_news():
    all_articles = []

    categories = [
        "business",
        "technology",
        "health",
        "science",
        "general"
    ]

    for category in categories:
        print(f"Fetching category: {category}")
        url = "https://newsapi.org/v2/top-headlines"
        params = {
            "apiKey": API_KEY,
            "language": "en",
            "category": category,
            "pageSize": 100
        }

        response = requests.get(url, params=params)

        if response.status_code != 200:
            print("Error:", response.json())
            continue

        articles = response.json().get("articles", [])
        all_articles.extend(articles)

        time.sleep(1)  # avoid rate limit

    processed = []

    for article in all_articles:
        title = article.get("title", "")
        description = article.get("description", "")
        content = f"{title}. {description}"

        if len(content.strip()) > 50:
            processed.append({
                "text": content,
                "label": 1  # Real news
            })

    df = pd.DataFrame(processed)
    return df


if __name__ == "__main__":
    df_real = collect_real_news()
    df_real.to_csv("data/raw/newsapi_real_news.csv", index=False)
    print(f"Collected {len(df_real)} real articles.")
