from flask import Flask, render_template, request
import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

app = Flask(__name__)
analyzer = SentimentIntensityAnalyzer()

# Every label NOT listed in these two groups is treated as Positive
NEGATIVE = """negative anger fear sadness disgust disappointed bitter shame despair
grief loneliness jealousy resentment frustration boredom anxiety intimidation
helplessness envy regret numbness melancholy yearning fearful apprehensive
overwhelmed jealous devastated frustrated envious dismissive heartbreak betrayal
suffering emotionalstorm isolation disappointment lostlove exhaustion sorrow
darkness desperation ruins desolation loss heartache bitterness pressure
miscalculation obstacle challenge embarrassed sad hate bad""".split()

NEUTRAL = """neutral ambivalence indifference confusion nostalgia reflection
contemplation pensive bittersweet solitude sympathy""".split()


def get_label(sentiment):
    s = str(sentiment).strip().lower()
    if s in NEGATIVE:
        return "Negative"
    if s in NEUTRAL:
        return "Neutral"
    return "Positive"


def clean_text(text):
    # Words like "not" are kept because they change the meaning
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    return " ".join(text.split())


def new_model():
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    )


def predict_sentiment(text, cleaned):
    # VADER handles clear cases, the trained model handles the rest
    score = analyzer.polarity_scores(text)["compound"]
    if score >= 0.05:
        return "Positive"
    if score <= -0.05:
        return "Negative"
    return model.predict([cleaned])[0]


df = pd.read_csv("dataset.csv")
df["match_text"] = df["Text"].apply(clean_text)
df["label"] = df["Sentiment"].apply(get_label)

# Remove repeated posts so the accuracy test is fair
data = df.drop_duplicates(subset="match_text")

# Test on 20% of posts the model has not seen
X_train, X_test, y_train, y_test = train_test_split(
    data["match_text"], data["label"],
    test_size=0.2, random_state=42, stratify=data["label"])
predicted = new_model().fit(X_train, y_train).predict(X_test)
print("Posts in each class:")
print(data["label"].value_counts())
print("Test accuracy:", round(accuracy_score(y_test, predicted), 3))
print(classification_report(y_test, predicted))

# Final model uses all the posts
model = new_model().fit(data["match_text"], data["label"])


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    user_input = request.form.get('message', '').strip()
    if not user_input:
        return render_template('index.html')

    cleaned_input = clean_text(user_input)
    match = df[df["match_text"] == cleaned_input]
    if match.empty:
        match = df[df["match_text"].apply(
            lambda t: len(t) > 20 and t in cleaned_input)]

    if cleaned_input and not match.empty:
        row = match.iloc[0]
        res = {
            "source": "Database Match",
            "sentiment": str(row['Sentiment']).strip(),
            "platform": row.get('Platform', 'N/A'),
            "likes": int(row.get('Likes', 0)),
            "user": row.get('User', 'Unknown'),
            "hashtag": row.get('Hashtags', '#None')
        }
    else:
        res = {
            "source": "AI Prediction",
            "sentiment": predict_sentiment(user_input, cleaned_input),
            "platform": "Unknown",
            "likes": "N/A",
            "user": "N/A",
            "hashtag": "N/A"
        }

    return render_template('results.html', message=user_input, res=res)


if __name__ == '__main__':
    app.run(debug=True)