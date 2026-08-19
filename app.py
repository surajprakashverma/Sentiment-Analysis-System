import pickle
import re

import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

MODEL_PATH = "sentiment.pkl"
TFIDF_PATH = "tfidf.pkl"

# Ensure NLTK stopwords are available (no-op if already downloaded).
try:
    stopwords.words("english")
except LookupError:
    nltk.download("stopwords")

model = pickle.load(open(MODEL_PATH, "rb"))
tfidf = pickle.load(open(TFIDF_PATH, "rb"))

stopwords_set = set(stopwords.words("english"))
emoji_pattern = re.compile(r"(?::|;|=)(?:-)?(?:\)|\(|D|P)")
porter = PorterStemmer()


def preprocessing(text):
    """
    EXACT same preprocessing pipeline used in the training notebook.
    Must stay identical to how tfidf.pkl/sentiment.pkl were fitted,
    otherwise predictions will be inconsistent with training.
    """
    text = re.sub("<[^>]*>", "", text)
    emojis = emoji_pattern.findall(text)
    text = re.sub(r"[\W+]", " ", text.lower()) + " ".join(emojis).replace("-", "")

    tokens = [porter.stem(word) for word in text.split() if word not in stopwords_set]

    return " ".join(tokens)


# Sample reviews for the "Fill Sample" buttons on the frontend.
SAMPLE_POSITIVE = (
    "This movie was absolutely fantastic! The acting was superb, the story kept me "
    "engaged from start to finish, and the cinematography was breathtaking. "
    "I would definitely recommend this to anyone looking for a great film."
)

SAMPLE_NEGATIVE = (
    "This was one of the worst movies I have ever seen. The plot made no sense, "
    "the acting was wooden, and I nearly fell asleep halfway through. "
    "A complete waste of time and money."
)


@app.route("/", methods=["GET"])
def index():
    return render_template(
        "index.html",
        sample_positive=SAMPLE_POSITIVE,
        sample_negative=SAMPLE_NEGATIVE,
    )


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(silent=True)

        if not data or "review_text" not in data:
            return jsonify({"error": "No review text provided."}), 400

        review_text = str(data["review_text"]).strip()

        if review_text == "":
            return jsonify({"error": "Please enter a movie review to analyze."}), 400

        if len(review_text) < 10:
            return jsonify({"error": "Please enter a longer review for a more reliable prediction."}), 400

        cleaned_text = preprocessing(review_text)

        if cleaned_text.strip() == "":
            return jsonify({"error": "Could not extract meaningful text from the review. Please try different wording."}), 400

        vectorized = tfidf.transform([cleaned_text])
        prediction = int(model.predict(vectorized)[0])

        probability = None
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(vectorized)[0]
            probability = round(float(max(proba)) * 100, 1)

        if prediction == 1:
            sentiment = "Positive"
            emoji = "😊"
        else:
            sentiment = "Negative"
            emoji = "😞"

        return jsonify({
            "sentiment": sentiment,
            "emoji": emoji,
            "confidence": probability
        }), 200

    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500


@app.errorhandler(404)
def handle_404(e):
    return jsonify({"error": "Route not found."}), 404


@app.errorhandler(500)
def handle_500(e):
    return jsonify({"error": "Internal server error. Please try again."}), 500


if __name__ == "__main__":
    app.run(debug=True)
