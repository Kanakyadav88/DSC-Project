import pandas as pd
import re
from collections import Counter

CSV_PATH = r"c:\Users\test\Desktop\DSC-Project\flipkart.csv"

print("Loading", CSV_PATH)
df = pd.read_csv(CSV_PATH, encoding="utf-8", header=0)

print("\nSHAPE:", df.shape)
print("\nCOLUMNS:", df.columns.tolist())

print("\nNULL COUNTS:")
print(df.isnull().sum())

if "Rating" in df.columns:
    print("\nRATING DISTRIBUTION:")
    try:
        print(df["Rating"].value_counts().sort_index())
    except Exception as e:
        print("Could not compute rating distribution:", e)

# Create sentiment label from Rating
def map_sent(r):
    try:
        r = int(r)
    except Exception:
        return "unknown"
    if r >= 4:
        return "positive"
    if r == 3:
        return "neutral"
    return "negative"


if "Rating" in df.columns:
    df["sentiment"] = df["Rating"].apply(map_sent)
    print("\nSENTIMENT COUNTS:")
    print(df["sentiment"].value_counts())

# Ensure Review column is string
if "Review" in df.columns:
    df["Review"] = df["Review"].astype(str)
    df["char_count"] = df["Review"].str.len()
    df["word_count"] = df["Review"].str.split().str.len()

    print("\nTEXT LENGTH (chars) stats:")
    print(df["char_count"].describe())
    print("\nTEXT LENGTH (words) stats:")
    print(df["word_count"].describe())

    # Top words (simple tokenization, remove common stopwords)
    stop_words = set(
        [
            "the",
            "and",
            "is",
            "in",
            "a",
            "to",
            "it",
            "this",
            "for",
            "of",
            "i",
            "was",
            "with",
            "that",
            "we",
            "on",
            "not",
            "they",
            "as",
            "be",
            "are",
            "but",
            "my",
            "have",
            "so",
            "very",
            "you",
            "your",
            "but",
            "from",
            "or",
        ]
    )
    counter = Counter()
    for txt in df["Review"].dropna().astype(str):
        tokens = re.findall(r"\b\w+\b", txt.lower())
        counter.update([t for t in tokens if t not in stop_words and len(t) > 1])

    print("\nTOP 20 WORDS:")
    for w, c in counter.most_common(20):
        print(f"{w}: {c}")

    print("\nSAMPLES (positive -> 3, neutral -> 3, negative -> 3):")
    for s in ["positive", "neutral", "negative"]:
        print("\n---", s.upper(), "---")
        samples = df[df.get("sentiment") == s]["Review"].dropna().head(3).tolist()
        if not samples:
            print("No samples")
        for r in samples:
            print("-", r.replace("\n", " "))

print("\nDone.")
