"""
Download the Fake and Real News dataset from Kaggle.

Requirements:
- Kaggle account
- kaggle.json API token
"""

import os

DATA_DIR = "data/raw"

os.makedirs(DATA_DIR, exist_ok=True)

print("📥 Downloading dataset from Kaggle...")

# Kaggle dataset slug
DATASET = "clmentbisaillon/fake-and-real-news-dataset"

# Download & unzip
os.system(f"kaggle datasets download -d {DATASET} -p {DATA_DIR} --unzip")

print("✅ Dataset downloaded to data/raw/")
