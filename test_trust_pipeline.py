from src.trust_pipeline import TrustedFakeNewsSystem

if __name__ == "__main__":
    system = TrustedFakeNewsSystem()

    text = """
    The government announced a new economic policy today aimed at reducing inflation
    and stabilizing the job market, according to official sources.
    """

    result = system.analyze(text)

    print("\n--- Final Analysis ---")
    for k, v in result.items():
        print(f"{k}: {v}")
