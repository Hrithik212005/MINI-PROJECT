# retrain_pickles.py
import pickle
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn import datasets
import joblib
import os

# 1) Fit a TF-IDF vectorizer on your movie text
movies_csv = 'kannada_movies.csv'
if os.path.exists(movies_csv):
    df = pd.read_csv(movies_csv, encoding='utf-8', low_memory=False)
    text = (df.get('overview','').fillna('') + ' ' + df.get('genres','').fillna('')).astype(str).tolist()
else:
    # fallback small dummy
    text = ["good movie", "bad movie", "awesome film", "terrible film"]

vec = TfidfVectorizer(stop_words='english', max_features=20000, ngram_range=(1,2))
vec.fit(text)
joblib.dump(vec, 'vectorizer.pkl')
print("Saved vectorizer.pkl")

# 2) If you have labeled review data for sentiment, retrain classifier
#    Example: if you have `nlp_reviews.csv` with 'text' and 'label' columns
reviews_csv = 'nlp_reviews.csv'
if os.path.exists(reviews_csv):
    rdf = pd.read_csv(reviews_csv)
    X = rdf['text'].astype(str).tolist()
    y = rdf['label'].astype(int).tolist()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    clf = MultinomialNB()
    clf.fit(vec.transform(X_train), y_train)
    joblib.dump(clf, 'nlp_model.pkl')
    print("Saved nlp_model.pkl")
else:
    print("No nlp_reviews.csv found; skipped classifier retrain.")
