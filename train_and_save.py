"""Train TF-IDF + LogisticRegression on flipkart.csv and save vectorizer + model pickles."""

import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate
import joblib

# Load
CSV_PATH = r"c:\Users\test\Desktop\DSC-Project\flipkart.csv"
df = pd.read_csv(CSV_PATH)

# Basic mapping


def rating_to_sentiment(r):
    try:
        r = int(r)
    except Exception:
        return "neutral"
    if r >= 4:
        return "positive"
    elif r == 3:
        return "neutral"
    else:
        return "negative"


if "Rating" in df.columns:
    df["sentiment"] = df["Rating"].apply(rating_to_sentiment)

# Preprocessing
nltk.download("punkt", quiet=True)
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

import re


def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


import nltk


def preprocess_text(text):
    text = clean_text(text)
    tokens = nltk.word_tokenize(text)
    tokens = [t for t in tokens if t not in stop_words and len(t) > 1]
    lemmas = [lemmatizer.lemmatize(t) for t in tokens]
    return " ".join(lemmas)


# Create cleaned text
if "Review" in df.columns:
    df["review_text"] = df["Review"].fillna("")
else:
    df["review_text"] = ""

print("Preprocessing text...")
df["text_clean"] = df["review_text"].apply(preprocess_text)

X = df["text_clean"].fillna("")
y = df["sentiment"]

pipeline = Pipeline(
    [
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=20000)),
        (
            "clf",
            LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
        ),
    ]
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
print("Running cross-validation...")
scores = cross_validate(
    pipeline, X, y, cv=cv, scoring=scoring, return_estimator=True, n_jobs=1
)

for k in [
    "test_accuracy",
    "test_precision_macro",
    "test_recall_macro",
    "test_f1_macro",
]:
    vals = scores[k]
    print(f"{k}: mean={vals.mean():.4f}, std={vals.std():.4f}")

# Fit final pipeline on full data and save vectorizer + model
print("Fitting final pipeline on full data...")
pipeline.fit(X, y)
joblib.dump(
    pipeline.named_steps["tfidf"], r"c:\Users\test\Desktop\DSC-Project\vectorizer.pkl"
)
joblib.dump(pipeline.named_steps["clf"], r"c:\Users\test\Desktop\DSC-Project\model.pkl")
print("Saved vectorizer.pkl and model.pkl")

# Quick classification report on training data (warning: optimistic)
from sklearn.metrics import classification_report, confusion_matrix

y_pred = pipeline.predict(X)
print("\nClassification report (on training data):")
print(classification_report(y, y_pred))

cm = confusion_matrix(y, y_pred, labels=pipeline.classes_)
print("\nConfusion matrix labels:", pipeline.classes_)
print(cm)

print("\nDone.")
