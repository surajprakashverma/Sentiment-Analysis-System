# 🎭 Sentiment Analysis System

A Flask-based Machine Learning web application that classifies movie reviews as **Positive** or **Negative**, using **TF-IDF vectorization** combined with a **Logistic Regression (cross-validated)** classifier.

Users paste or write a movie review, and the app instantly predicts its sentiment — displayed through an animated popup modal with a confidence score.

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![Flask](https://img.shields.io/badge/Flask-3.1-black.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-LogisticRegressionCV-F7931E.svg)
![NLTK](https://img.shields.io/badge/NLTK-Text%20Processing-154F3C.svg)
![Deployment](https://img.shields.io/badge/Deployment-Render-46E3B7.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

---

## 🌐 Live Demo

**🚀 Try it live:**

https://sentiment-analysis-system-hl58.onrender.com

> _Note: Render free-tier services may take a few seconds to wake up after inactivity._

---

## ✨ Features

### 🎭 Sentiment Classification

- Classifies movie reviews as Positive or Negative using `LogisticRegressionCV`.
- Text vectorized with `TfidfVectorizer` (L2-normalized, smoothed IDF).
- Full NLP preprocessing pipeline: HTML tag stripping, emoji extraction, lowercasing, Porter stemming, and English stopword removal — identical between training and inference.
- Confidence score shown alongside the predicted sentiment.
- "Fill Sample" buttons for instant positive/negative demo testing.

### 🎨 User Interface

- Vibrant purple/blue/teal glassmorphism design with animated gradient background.
- Large textarea for pasting full-length reviews, with live character count.
- Result shown in a popup modal with sentiment label, emoji, and confidence badge.

### ☁️ Deployment Ready

- Render deployment support.
- Gunicorn production server.
- NLTK stopwords pre-downloaded during the build step (not at request time), avoiding slow or failed first predictions due to runtime network fetches.
- Dataset (`Train.csv`) excluded from the deployed instance via `.gitignore`.

---

## 🛠️ Tech Stack

| Category | Technology |
|-----------|------------|
| Backend | Flask, Python |
| Machine Learning | scikit-learn (`TfidfVectorizer`, `LogisticRegressionCV`) |
| NLP | NLTK (Porter Stemmer, stopwords) |
| Frontend | HTML5, CSS3, JavaScript |
| UI Design | Glassmorphism, Animations |
| Deployment | Render |
| Version Control | Git & GitHub |

---

## 📂 Project Structure

```text
SentimentAnalysisSystem/
│
├── app.py
├── sentiment.pkl
├── tfidf.pkl
├── requirements.txt
├── render.yaml
├── README.md
├── .gitignore
│
└── templates/
    └── index.html
```

> ⚠️ `Train.csv`, the training notebook, and any `.ipynb_checkpoints` are excluded via `.gitignore` — only `sentiment.pkl`, `tfidf.pkl`, and the application code are deployed.

---

## 🚀 Installation & Setup

### 1. Clone Repository

```bash
git clone https://github.com/yourusername/sentiment-analysis-system.git
cd sentiment-analysis-system
```

### 2. Create Virtual Environment

#### Windows
```bash
python -m venv venv
venv\Scripts\activate
```

#### Linux / Mac
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Download NLTK Stopwords

```bash
python -m nltk.downloader stopwords
```

### 5. Add Trained Model & Vectorizer

Place these two files in the project root (generated from the training notebook):

```text
sentiment.pkl
tfidf.pkl
```

### 6. Run Application

```bash
python app.py
```

### 7. Open Browser

```text
http://127.0.0.1:5000
```

---

## 🧠 Model Training Summary

1. **Data** — `Train.csv`, deduplicated with `drop_duplicates()`.
2. **Preprocessing** (`preprocessing()` function):
   - Strip HTML tags: `re.sub('<[^>]*>', '', text)`
   - Extract emoticons (e.g. `:)`, `;-D`) before they're stripped by the next step
   - Lowercase and remove non-word characters, re-appending extracted emoticons
   - Porter stemming + English stopword removal (NLTK)
3. **Vectorization** — `TfidfVectorizer(strip_accents=None, lowercase=False, preprocessor=None, use_idf=True, norm='l2', smooth_idf=True)` — note `lowercase=False` since lowercasing already happens in the custom `preprocessing()` step.
4. **Split** — 50/50 train-test split, `shuffle=False`, `random_state=1`.
5. **Model** — `LogisticRegressionCV(cv=6, scoring='accuracy', max_iter=500)`.
6. **Evaluation** — `accuracy_score` on the held-out test set.

### ⚠️ Critical: preprocessing must match exactly between training and inference

`app.py` duplicates the **exact same** `preprocessing()` function (HTML stripping, emoji regex, stemming, stopword removal) used in the training notebook. If this logic ever diverges between the notebook and `app.py`, predictions will be inconsistent with what the model actually learned — always update both together if you change the preprocessing pipeline.

---

## 💡 Usage

1. Paste or type a movie review into the text box (or click a sample button).
2. Click **Analyze Sentiment**.
3. View the predicted sentiment (Positive/Negative) with confidence score in the popup.
4. Click **New Prediction** to analyze another review, or **Go Back** to dismiss.

---

## 🎯 Prediction Logic

```python
cleaned_text = preprocessing(review_text)   # same pipeline as training
vectorized = tfidf.transform([cleaned_text])
prediction = model.predict(vectorized)[0]
confidence = max(model.predict_proba(vectorized)[0]) * 100
```

---

## ☁️ Deployment on Render

### Required Files

```text
requirements.txt
render.yaml
app.py
sentiment.pkl
tfidf.pkl
templates/index.html
```

### Deployment Steps

1. Push project to GitHub (dataset/notebook excluded via `.gitignore`).
2. Log in to https://render.com
3. Click **New +** → **Web Service**.
4. Connect your GitHub repository.
5. Configure:
   - **Build Command:** `pip install -r requirements.txt && python -m nltk.downloader stopwords`
   - **Start Command:** `gunicorn --workers 1 --timeout 60 app:app`
   - **Runtime:** Python
6. Click **Create Web Service**.

### Auto-deploy

Every `git push` to `main` triggers an automatic redeploy on Render.

---

## ⚠️ Note on NLTK Stopwords Download

`app.py` checks for stopwords availability at startup and downloads them if missing (`nltk.download("stopwords")`). However, relying on this at request time can slow down or fail the first prediction on Render if the download coincides with a cold start. The `render.yaml` build step pre-downloads stopwords during deployment instead, so they're already available before the app ever serves a request.

---

## 🔮 Future Enhancements

- Support batch analysis of multiple reviews (CSV upload).
- Word-level sentiment highlighting (which words drove the prediction).
- Aspect-based sentiment (e.g. separate scores for acting, plot, visuals).
- Multi-class sentiment (very negative / negative / neutral / positive / very positive).
- REST API endpoint for external integrations.

---

## 👥 Who Is This For?

- 🎓 Students learning NLP and text classification.
- 🤖 Machine Learning Engineers.
- 🎬 Movie review platforms building moderation/analytics tools.
- 🌐 Flask Developers.

---

## ⚠️ Disclaimer

> This project is intended for educational and learning purposes only.
>
> Predictions are based on a statistical model trained on a specific dataset and may not generalize perfectly to all writing styles, sarcasm, or mixed-sentiment reviews.

---

## 👨‍💻 Author

**Suraj Prakash Verma**

- 🏢 UST Global
- 🌐 GitHub: https://github.com/surajprakashverma

---

## 📄 License

This project is licensed under the **MIT License**.

---

## 🌟 Show Your Support

If you found this project useful:

⭐ Star the repository
🍴 Fork the project
🛠️ Contribute improvements
📢 Share with fellow developers

Happy Coding! 🚀
