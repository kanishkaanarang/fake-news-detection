# Fake News Detection using Machine Learning

A real-world NLP project that detects fake news articles using classical machine learning techniques.  
This project follows a **production-style ML pipeline**, from raw data ingestion to feature engineering and baseline model evaluation.

---

## 📌 Project Overview

Fake news poses serious risks by spreading misinformation.  
The goal of this project is to build a **binary text classification system** that predicts whether a news article is **fake or real** using Natural Language Processing (NLP).

This repository currently implements:
- Real dataset ingestion
- Data labeling and cleaning
- Text preprocessing
- TF-IDF feature engineering
- Baseline ML model training and evaluation

---

## 🧠 Machine Learning Approach

- **Problem Type:** Binary Text Classification  
- **Input:** News article text  
- **Output:**  
  - `0` → Fake News  
  - `1` → Real News  

---

## 📂 Dataset

Dataset used: **Fake and Real News Dataset (ISOT)**  
Source: Kaggle

- ~44,900 news articles
- Separate CSVs for fake and real news
- Manually labeled to create a supervised learning dataset

---

## 🛠️ Tech Stack

- Python 3
- pandas, numpy
- scikit-learn
- joblib

---

## ⚙️ Project Structure

fake-news-detection/
│
├── data/
│ ├── raw/
│ │ ├── Fake.csv
│ │ └── True.csv
│ └── processed/
│ ├── news_labeled.csv
│ ├── X_tfidf.pkl
│ ├── y_labels.pkl
│ ├── tfidf_vectorizer.pkl
│ ├── logistic_regression.pkl
│ └── naive_bayes.pkl
│
├── src/
│ ├── preprocessing.py
│ ├── features.py
│ ├── train_baseline.py
│ └── evaluate.py
│
├── phase2_load_data.py
├── phase3_prepare_features.py
├── phase4_train_models.py
│
├── requirements.txt
└── README.md

---

## 🔄 ML Pipeline Implemented So Far

### Phase 2: Data Loading & Labeling
- Loaded real-world CSV data
- Manually created labels
- Merged and shuffled data
- Saved clean processed dataset

### Phase 3: Text Preprocessing & Feature Engineering
- Cleaned raw text
- Converted text to numerical vectors using **TF-IDF**
- Generated a 5000-dimensional feature space
- Saved reusable feature artifacts

### Phase 4: Baseline Model Training
Two classical ML models were trained and evaluated:
- **Logistic Regression**
- **Naive Bayes**

#### Key Result:
Logistic Regression significantly outperformed Naive Bayes by achieving **higher recall and fewer false negatives**, making it more suitable for fake news detection.

---

## 📊 Evaluation Summary

- Logistic Regression achieved ~99% recall on fake news articles
- Naive Bayes showed higher false-negative rates
- Recall was prioritized over accuracy to minimize misinformation leakage

---

## 🚀 Upcoming Work

Planned next phases:
- Phase 5: Error Analysis & Explainability
- Phase 6: Transformer-based model (BERT)
- Phase 7: Deployment using Streamlit

---
