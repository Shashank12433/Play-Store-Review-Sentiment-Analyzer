# 📱 Google Play Store Review Sentiment Analyzer

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://play-store-review-sentiment-analyzer-lkv4scqcxoiycjpz5ssrss.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-NLP-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

An end-to-end Machine Learning and Natural Language Processing (NLP) web application that classifies Google Play Store reviews into **Positive** or **Negative** sentiment in real time. Built with **Scikit-Learn**, **NLTK**, and **Streamlit**, the app features token-level n-gram explainability, calibrated confidence bars, and batch CSV scoring.

🔗 **Live Demo:** [Launch Play Store Sentiment Analyzer](https://play-store-review-sentiment-analyzer-lkv4scqcxoiycjpz5ssrss.streamlit.app/)

---

## ✨ Key Features

- **Live Review Inspector:** Instant polarity prediction with class probability bars (`Positive` vs. `Negative`) and an adjustable **Mixed / Uncertain** confidence band.
- **N-Gram Explainability:** Highlights the exact unigrams and bigrams in any review pushing the model toward a positive or negative verdict.
- **Negation & Emoji-Aware NLP:** Accurately interprets tricky real-world reviews containing negations, contractions, and emojis (e.g., `"Not bad at all! Runs smoothly with no ads and zero crashes."` or `"😡😡😡"`).
- **Batch CSV Scorer:** Upload any Play Store review CSV file to score hundreds of reviews at once, visualize sentiment distribution, and export a downloadable CSV report.
- **Interactive Dashboard UI:** Modern dark-mode glassmorphism interface with quick test presets, smooth animations, and toggleable Web Audio click/result feedback.

---

## 🧠 How It Works

1. **Dataset & Target Setup:**
   - Trained on **200,000 Google Play Store reviews** across **20 apps** (`all_combined.csv`).
   - Removed missing entries and noisy 3-star mixed reviews, framing the task as binary classification: **Negative (`1–2★`)** vs. **Positive (`4–5★`)**.
2. **Custom Text Preprocessing:**
   - **Emoji Tokenization:** Converts sentiment emojis (`😍`, `👍`, `😡`, `👎`, `😭`) into descriptive text tokens before punctuation removal.
   - **Contraction & Phrase Normalization:** Expands negations (`don't` → `do not`, `can't` → `can not`) and normalizes phrases like `"zero crashes"` / `"without ads"` into `"no crashes"` / `"no ads"`.
   - **Clause-Aware Negation Scope (`neg_`):** Splits text at punctuation boundaries and prefixes content words following negators (`not`, `no`, `never`, `none`) with `neg_` so negated complaints (`no neg_ad`, `no neg_crash`) do not trigger negative unigram penalties.
   - **Lemmatization:** Reduces words to their dictionary root using NLTK's `WordNetLemmatizer`.
3. **Vectorization & Model Training:**
   - **Features:** Bigram `TfidfVectorizer` (`ngram_range=(1, 2)`, `max_features=30000`, `sublinear_tf=True`) fit strictly on training data to prevent data leakage.
   - **Model:** Balanced `LogisticRegression(class_weight="balanced")` to handle class imbalance and maximize complaint detection.

---

## 📊 Model Performance

| Metric | Score | Details |
| :--- | :---: | :--- |
| **Test Accuracy** | **~90.2%** | +15.1% gain over 5-class star rating baseline |
| **Negative Recall** | **~88.0%** | High detection rate on 1–2★ bug & crash reports |
| **Positive Recall** | **~91.0%** | Strong precision and recall on 4–5★ reviews |
| **Macro F1-Score** | **0.88** | Balanced performance across both classes |
| **Inference Speed** | **< 5 ms** | Lightweight sparse matrix scoring on CPU |

---

## 📂 Project Structure

```text
play-store-review-sentiment-analyzer/
├── app.py                                 # Streamlit web dashboard & inference pipeline
├── model_prod.pkl                         # Serialized TF-IDF vectorizer & Logistic Regression model
├── requirements.txt                       # Project dependencies
├── Sentimental_Analysis_Project_Final.ipynb # Model training, evaluation & artifact export notebook
└── README.md                              # Project documentation
```

---

## 🚀 Run Locally

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/Shashank12433/play-store-review-sentiment-analyzer.git](https://github.com/Shashank12433/play-store-review-sentiment-analyzer.git)
   cd play-store-review-sentiment-analyzer
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Start the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

---

## 🛠️ Tech Stack

- **Language:** Python
- **NLP & Machine Learning:** Scikit-Learn, NLTK, NumPy, Pandas, Joblib
- **Frontend & Deployment:** Streamlit, Custom CSS3, Web Audio API, Streamlit Community Cloud
