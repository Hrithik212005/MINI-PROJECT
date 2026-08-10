# main.py (refactored / improved)
import os
import csv
import pickle
import requests
import numpy as np
import pandas as pd
from bs4 import BeautifulSoup
from werkzeug.security import generate_password_hash, check_password_hash
from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from datetime import datetime
from sklearn.model_selection import train_test_split
import io
import base64
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import logging

# -------------------- Logging --------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# -------------------- Config / Globals --------------------
APP_DIR = os.path.dirname(os.path.abspath(__file__))
MOVIES_CSV = os.path.join(APP_DIR, 'kannada_movies.csv')
RATINGS_CSV = os.path.join(APP_DIR, 'kannada_ratings.csv')
USERS_FILE = os.path.join(APP_DIR, 'users.csv')
NLP_MODEL_FILE = os.path.join(APP_DIR, 'nlp_model.pkl')
CSV_FILE = os.path.join(APP_DIR, 'ratings.csv')  # your user-submitted ratings
STATIC_DIR = os.path.join(APP_DIR, 'static')
os.makedirs(STATIC_DIR, exist_ok=True)

# Recommendation caches (populated at startup or on-demand)
MOVIES_DF = None           # pandas DataFrame of movies
TFIDF_VECTOR = None       # sklearn TfidfVectorizer
SIMILARITY_MATRIX = None  # numpy array of cosine similarities
SUGGESTIONS_CACHE = None
RATINGS_CACHE = None
RATINGS_MTIME = None

# Sentiment/classifier artifacts (optional)
clf = None
vectorizer = None

# Secret (do not hardcode in production)
SECRET_KEY = os.environ.get('FLASK_SECRET', 'replace_this_in_prod')

app = Flask(__name__)
app.secret_key = SECRET_KEY

# -------------------- Utility file loaders --------------------
def safe_read_csv(path, **kwargs):
    if not os.path.exists(path):
        logger.warning("CSV not found: %s", path)
        return pd.DataFrame()
    try:
        return pd.read_csv(path, **kwargs)
    except Exception as e:
        logger.exception("Failed to read CSV %s: %s", path, e)
        return pd.DataFrame()

# Attempt to load classifier/vectorizer (optional)
try:
    if os.path.exists(NLP_MODEL_FILE):
        clf = pickle.load(open(NLP_MODEL_FILE, 'rb'))
except Exception as e:
    logger.warning("Couldn't load NLP_MODEL_FILE: %s", e)

for vf in (os.path.join(APP_DIR, 'transform.pkl'),
           os.path.join(APP_DIR, 'tranform.pkl'),
           os.path.join(APP_DIR, 'vectorizer.pkl')):
    try:
        if os.path.exists(vf):
            vectorizer = pickle.load(open(vf, 'rb'))
            logger.info("Loaded vectorizer from %s", vf)
            break
    except Exception as e:
        logger.warning("Couldn't load vectorizer %s: %s", vf, e)

from imdb import IMDb
import time

def fetch_kannada_movies_online(max_movies=100):
    """Fetch Kannada movies from IMDb and return as DataFrame."""
    ia = IMDb()
    movies_list = ia.get_keyword('kannada-film')
    data = []
    count = 0

    for m in movies_list:
        if count >= max_movies:
            break
        try:
            movie = ia.get_movie(m.movieID)
            title = movie.get("title")
            year = movie.get("year")
            genres = ", ".join(movie.get("genres", []))
            directors = ", ".join([d['name'] for d in movie.get("director", [])]) if movie.get("director") else ""
            cast = ", ".join([c['name'] for c in movie.get("cast", [])[:3]]) if movie.get("cast") else ""

            data.append({
                "movie_title": title,
                "year": year,
                "genres": genres,
                "director": directors,
                "cast": cast
            })
            count += 1
            time.sleep(0.5)  # polite to IMDb server
        except Exception as e:
            logger.warning("Failed to fetch movie: %s", e)
            continue

    df = pd.DataFrame(data)
    logger.info("Fetched %d Kannada movies from IMDb online.", len(df))
    return df


# -------------------- DATA PREP & SIMILARITY --------------------
def prepare_movies_df(fetch_online=False):
    """Load movies CSV or fetch online if fetch_online=True."""
    global MOVIES_DF

    if fetch_online:
        logger.info("Fetching movies data from IMDb...")
        try:
            # Example: fetch top Kannada movies (replace with your IMDb scraping code)
            url = "https://www.imdb.com/search/title/?languages=kn&sort=moviemeter,asc"
            response = requests.get(url, timeout=10)
            if response.status_code == 200:
                logger.info("IMDb page fetched successfully")
                # Parse titles, years, ratings, etc.
                soup = BeautifulSoup(response.text, 'lxml')
                movies = []
                for div in soup.find_all("div", class_="lister-item-content"):
                    title = div.h3.a.get_text(strip=True)
                    year = div.h3.find("span", class_="lister-item-year").get_text(strip=True)
                    rating_tag = div.find("div", class_="inline-block ratings-imdb-rating")
                    rating = float(rating_tag['data-value']) if rating_tag else None
                    movies.append({
                        "movie_title": title,
                        "year": year,
                        "vote_average": rating
                    })
                MOVIES_DF = pd.DataFrame(movies)
                logger.info("Fetched %d movies from IMDb", len(MOVIES_DF))
            else:
                logger.warning("IMDb page fetch failed with status %s", response.status_code)
        except Exception as e:
            logger.exception("Failed to fetch from IMDb: %s", e)
    else:
        # fallback: load local CSV
        MOVIES_DF = safe_read_csv(MOVIES_CSV)
        logger.info("Loaded %d movies from local CSV", len(MOVIES_DF))

def create_similarity_if_needed():
    """Compute TF-IDF + cosine similarity once and cache it."""
    global TFIDF_VECTOR, SIMILARITY_MATRIX, MOVIES_DF

    if MOVIES_DF is None or MOVIES_DF.empty:
        prepare_movies_df()
    if MOVIES_DF is None or MOVIES_DF.empty:
        return

    if SIMILARITY_MATRIX is not None and TFIDF_VECTOR is not None:
        return

    # Build combined text (full_comb)
    def make_comb(row):
        parts = [
            str(row.get("movie_title", "")),
            str(row.get("genres", "")),
            str(row.get("overview", "")),
            str(row.get("production_companies", "")),
            str(row.get("year", "")),
            str(row.get("director", "")),
            str(row.get("comb", "")),
            str(row.get("vote_average", "")),
            str(row.get("vote_count", ""))
        ]
        return " ".join([p for p in parts if p and str(p).strip() != ""])

    MOVIES_DF['full_comb'] = MOVIES_DF.apply(make_comb, axis=1).astype(str)

    # --- TF-IDF Vectorizer (correct indentation!) ---
    TFIDF_VECTOR = TfidfVectorizer(
        stop_words="english",
        max_features=20000,
        ngram_range=(1, 2)
    )

    try:
        tfidf_matrix = TFIDF_VECTOR.fit_transform(MOVIES_DF['full_comb'].fillna(''))
        SIMILARITY_MATRIX = cosine_similarity(tfidf_matrix)
        logger.info("TF-IDF and similarity matrix computed (shape=%s)", SIMILARITY_MATRIX.shape)

    except Exception as e:
        logger.exception("Failed to compute TF-IDF/similarity: %s", e)
        TFIDF_VECTOR = None
        SIMILARITY_MATRIX = None

# ------------------ Initialization (Flask 3.x safe) ------------------
# Remove use of @app.before_first_request (not available in Flask 3.x).
# Instead call init_caches() once at module import time (or before app.run())
# and guard with a boolean so before_request doesn't re-run it.

_init_done = False

def init_caches(fetch_online=False):
    """Prepare dataframes / TF-IDF / similarity matrix. Safe to call multiple times."""
    global _init_done
    if _init_done:
        return
    logger.info("Initializing caches: loading movies & building similarity (this runs once)...")
    try:
        prepare_movies_df(fetch_online=fetch_online)  # pass parameter here
        create_similarity_if_needed()
        # cache suggestions list for faster lookups
        global SUGGESTIONS_CACHE
        SUGGESTIONS_CACHE = MOVIES_DF['movie_title'].astype(str).tolist() if MOVIES_DF is not None and not MOVIES_DF.empty else []
    except Exception:
        logger.exception("init_caches failed")
    _init_done = True


# Call it now (so TF-IDF/similarity is built once at startup, avoiding Flask lifecycle hooks)
init_caches(fetch_online=True) 
import re

def clean_title(title):
    if not isinstance(title, str):
        return ""
    title = title.lower().strip()
    title = re.sub(r'[^a-z0-9 ]+', '', title)
    return title

MOVIES_DF['clean_title'] = MOVIES_DF['movie_title'].apply(clean_title)


# -------------------- Helper functions --------------------
def normalize_title(title):
    if not title:
        return ""
    t = str(title).lower().strip()
    import re
    t = re.sub(r'[^a-z0-9 ]+', '', t)
    # unify KGF variations
    t = t.replace("kgf chapter one", "kgf chapter 1")
    t = t.replace("kgf chapter two", "kgf chapter 2")
    t = t.replace("kgf chapter i", "kgf chapter 1")
    t = t.replace("kgf chapter ii", "kgf chapter 2")
    t = t.replace("kgf 1", "kgf chapter 1")
    t = t.replace("kgf 2", "kgf chapter 2")
    t = " ".join(t.split())
    return t

def safe_get_row_by_title(title):
    """Return movie row (Series) or None. Uses clean_title."""
    if MOVIES_DF is None or MOVIES_DF.empty:
        prepare_movies_df()
    if MOVIES_DF is None or MOVIES_DF.empty:
        return None
    ct = str(title).strip().lower()
    row = MOVIES_DF[MOVIES_DF['clean_title'] == ct]
    if row.empty:
        # fallback to contains
        row = MOVIES_DF[MOVIES_DF['clean_title'].str.contains(ct, regex=False, na=False)]
        if row.empty:
            return None
    return row.iloc[0]

def convert_to_list(my_list):
    """Safer conversion of '["a","b"]' or comma-separated lists to Python list."""
    if my_list is None:
        return []
    if isinstance(my_list, (list, tuple, pd.Series)):
        return list(my_list)
    s = str(my_list).strip()
    if s == '':
        return []
    # JSON-like
    if s.startswith('[') and s.endswith(']'):
        try:
            # use pandas read_json for safety / speed
            parsed = pd.read_json(io.StringIO(s), typ='series', convert_dates=False)
            if isinstance(parsed, pd.Series):
                # return as list of values if it's a one-dim series
                return parsed.tolist()
        except Exception:
            # fallback simple parsing
            s2 = s.strip('[]').strip()
            if s2 == '':
                return []
            parts = [p.strip().strip('"').strip("'") for p in s2.split(',')]
            return [p for p in parts if p != '']
    # comma separated
    if ',' in s:
        parts = [p.strip() for p in s.split(',') if p.strip()]
        return parts
    # single item
    return [s]

def get_suggestions():
    global SUGGESTIONS_CACHE
    if SUGGESTIONS_CACHE is not None:
        return SUGGESTIONS_CACHE
    if MOVIES_DF is None or MOVIES_DF.empty:
        prepare_movies_df()
    try:
        SUGGESTIONS_CACHE = MOVIES_DF['movie_title'].astype(str).tolist() if MOVIES_DF is not None else []
        return SUGGESTIONS_CACHE
    except Exception as e:
        logger.exception("get_suggestions error: %s", e)
        return []


def get_new_releases(limit=10):
    if MOVIES_DF is None or MOVIES_DF.empty:
        prepare_movies_df()
    results = []
    if MOVIES_DF is None or MOVIES_DF.empty:
        return results

    def parse_date(date_str):
        if not isinstance(date_str, str):
            return None
        for fmt in ("%m/%d/%Y", "%m/%d/%y", "%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y"):
            try:
                return datetime.strptime(date_str.strip(), fmt)
            except Exception:
                pass
        return None

    df = MOVIES_DF.copy()
    df['status_clean'] = df['status'].astype(str).str.lower().fillna('')
    df['release_date_dt'] = df['release_date'].apply(parse_date)
    # consider rows where status contains 'release' or release_date present
    mask = df['status_clean'].str.contains('release', na=False) | df['release_date_dt'].notna()
    candidates = df[mask].copy()
    candidates = candidates.sort_values('release_date_dt', ascending=False, na_position='last')
    out = candidates.head(limit).to_dict('records')
    return out

def get_movie_metadata(title):
    fallback = {
        "movie_title": title,
        "poster": "/static/default.jpg",
        "overview": "Overview not available.",
        "vote_average": ""
    }
    row = safe_get_row_by_title(title)
    if row is None:
        return fallback
    meta = fallback.copy()
    meta['movie_title'] = row.get('movie_title', meta['movie_title'])
    # poster variants
    for c in ['poster', 'poster_path', 'image', 'image_url', 'poster_url']:
        if c in row.index and pd.notna(row[c]) and str(row[c]).strip():
            meta['poster'] = str(row[c])
            break
    for c in ['overview', 'description', 'plot', 'synopsis']:
        if c in row.index and pd.notna(row[c]) and str(row[c]).strip():
            meta['overview'] = str(row[c])
            break
    for c in ['vote_average', 'rating', 'avg_rating']:
        if c in row.index and pd.notna(row[c]):
            meta['vote_average'] = row[c]
            break
    return meta

# -------------------- CONTENT-BASED --------------------
from difflib import get_close_matches

def content_based_recommendations(movie, topk=10):
    """Return list of recommended movie titles (strings) based on content.
       Uses cached SIMILARITY_MATRIX and MOVIES_DF whenever possible."""
    if MOVIES_DF is None or MOVIES_DF.empty:
        prepare_movies_df()
    create_similarity_if_needed()
    if SIMILARITY_MATRIX is None:
        logger.warning("Similarity matrix is not available.")
        return []

    movie_clean = str(movie).strip().lower()
    # manual map for some non-latin titles (keep your original map)
    manual_map = {
        "ಸಪ್ತ ಸಾಗರದಾಚೆ ಎಲ್ಲೊ - ಸೈಡ್ ಎ": "Sapta Sagaradaache Ello - Side A",
        "ಸಪ್ತ ಸಾಗರದಾಚೆ ಎಲ್ಲೊ - ಸೈಡ್ ಬಿ": "Sapta Sagaradaache Ello - Side B",
        "ಪೈಲ್ವಾನ್": "Pailwaan",
        "ಗರುಡ ಗಮನ ವೃಷಭ ವಾಹನ": "Garuda Gamana Vrishabha Vahana",
        "ಕಾಂತಾರ": "Kantara",
    }
    if movie in manual_map:
        movie = manual_map[movie]
        movie_clean = movie.strip().lower()

    # Try exact clean_title match first
    matches = MOVIES_DF[MOVIES_DF['clean_title'] == movie_clean]
    if matches.empty:
        # try contains
        matches = MOVIES_DF[MOVIES_DF['clean_title'].str.contains(movie_clean, regex=False, na=False)]
    if matches.empty:
        possible = get_close_matches(movie, MOVIES_DF['movie_title'].tolist(), n=1, cutoff=0.5)
        if possible:
            matched = possible[0]
            idx = MOVIES_DF[MOVIES_DF['movie_title'] == matched].index[0]
        else:
            logger.info("content_based: '%s' not found in dataset titles.", movie)
            return []
    else:
        idx = matches.index[0]

    # similarity vector for idx
    sim_row = SIMILARITY_MATRIX[idx]
    # enumerate and sort
    lst = list(enumerate(sim_row))
    lst = sorted(lst, key=lambda x: x[1], reverse=True)
    # skip itself
    lst = [x for x in lst if x[0] != idx][:topk]
    recs = [MOVIES_DF.iloc[a[0]]['movie_title'] for a in lst]
    return recs

# -------------------- COLLABORATIVE --------------------
def collaborative_recommendations(user_id=1, ratings_df=None, min_sim_threshold=0.1, topk=10):
    if ratings_df is None:
        if os.path.exists(RATINGS_CSV):
            ratings_df = safe_read_csv(RATINGS_CSV)
        else:
            logger.info("No ratings dataset available for collaborative filtering.")
            return []

    if ratings_df.empty:
        return []

    required = {'userId', 'movie_title', 'rating'}
    if not required.issubset(set(ratings_df.columns)):
        logger.warning("Ratings file missing required columns.")
        return []

    ratings_df['movie_title'] = ratings_df['movie_title'].astype(str).str.strip()
    pivot_table = ratings_df.pivot_table(index='userId', columns='movie_title', values='rating').fillna(0)

    if user_id not in pivot_table.index:
        logger.info("User %s not present in ratings pivot.", user_id)
        return []

    user_similarity = cosine_similarity(pivot_table.values)
    user_sim_df = pd.DataFrame(user_similarity, index=pivot_table.index, columns=pivot_table.index)

    similar_users = user_sim_df[user_id].sort_values(ascending=False)
    similar_users = similar_users[similar_users.index != user_id]
    similar_users = similar_users[similar_users >= min_sim_threshold]
    top_similar = similar_users.index.tolist()[:5]

    user_movies = set(ratings_df[ratings_df['userId'] == user_id]['movie_title'])

    recommended = []
    for u in top_similar:
        movies = ratings_df[(ratings_df['userId'] == u) & (ratings_df['rating'] >= 4)]['movie_title'].tolist()
        for m in movies:
            if m not in user_movies:
                recommended.append(m)

    if not recommended:
        return []

    recs = list(pd.Series(recommended).value_counts().index[:topk])
    return recs

# -------------------- HYBRID --------------------
def hybrid_titles(movie, user_id=1):
    content = []
    try:
        content = content_based_recommendations(movie) or []
    except Exception:
        logger.exception("content_based_recommendations failed")

    collab = []
    try:
        collab = collaborative_recommendations(user_id=user_id) or []
    except Exception:
        logger.exception("collaborative_recommendations failed")

    combined = content + collab
    seen = set()
    final = []
    for t in combined:
        nt = normalize_title(t)
        if nt and nt not in seen:
            seen.add(nt)
            final.append(t)
    return final[:10]

def hybrid_objects(movie, user_id=1):
    titles = hybrid_titles(movie, user_id=user_id)
    return [get_movie_metadata(t) for t in titles]

# -------------------- EVALUATION --------------------
def is_relevant(rating, threshold=4):
    return rating >= threshold

def evaluate_content_based(test_df):
    """Uses content_based_recommendations (which relies on cached similarity)."""
    precisions, recalls = [], []
    if test_df.empty:
        return 0.0, 0.0
    users = test_df['userId'].unique()
    for user in users:
        user_movies = test_df[test_df['userId'] == user]['movie_title'].tolist()
        for movie in user_movies:
            recommended = content_based_recommendations(movie)[:10]
            if not recommended:
                continue
            hits = sum([1 for m in recommended if m in user_movies])
            precisions.append(hits / len(recommended))
            recalls.append(hits / len(user_movies) if len(user_movies) else 0)
    precision = float(np.mean(precisions)) if precisions else 0.0
    recall = float(np.mean(recalls)) if recalls else 0.0
    return precision, recall

def evaluate_collaborative(test_df, train_df):
    precisions, recalls = [], []
    if test_df.empty or train_df.empty:
        return 0.0, 0.0
    common_users = set(test_df['userId']).intersection(train_df['userId'])
    for user in common_users:
        recommended = collaborative_recommendations(user_id=user, ratings_df=train_df)[:10]
        user_movies = test_df[test_df['userId'] == user]['movie_title'].tolist()
        if not recommended:
            continue
        hits = sum([1 for m in recommended if m in user_movies])
        precisions.append(hits / len(recommended))
        recalls.append(hits / len(user_movies) if len(user_movies) else 0)
    precision = float(np.mean(precisions)) if precisions else 0.0
    recall = float(np.mean(recalls)) if recalls else 0.0
    return precision, recall

def f1_score(precision, recall):
    if precision + recall == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)

def get_recommendation_accuracies():
    if not os.path.exists(RATINGS_CSV):
        return None
    ratings = safe_read_csv(RATINGS_CSV)
    if ratings.empty or not {'userId','movie_title','rating'}.issubset(ratings.columns):
        return None
    train_df, test_df = train_test_split(ratings, test_size=0.2, random_state=42)
    cb_prec, cb_rec = evaluate_content_based(test_df)
    collab_prec, collab_rec = evaluate_collaborative(test_df, train_df)
    hybrid_precision = (cb_prec + collab_prec) / 2
    hybrid_recall = (cb_rec + collab_rec) / 2
    return {
        "content": {"precision": cb_prec, "recall": cb_rec, "f1": f1_score(cb_prec, cb_rec)},
        "collaborative": {"precision": collab_prec, "recall": collab_rec, "f1": f1_score(collab_prec, collab_rec)},
        "hybrid": {"precision": hybrid_precision, "recall": hybrid_recall, "f1": f1_score(hybrid_precision, hybrid_recall)}
    }

# Plotting function (saves to static)
def plot_accuracies(accuracies):
    models = ['content', 'collaborative', 'hybrid']

    # Extract values
    precision = [accuracies.get(m, {}).get('precision', 0) for m in models]
    recall    = [accuracies.get(m, {}).get('recall', 0) for m in models]
    f1        = [accuracies.get(m, {}).get('f1', 0) for m in models]   

    # Convert all to %
    precision = [p * 100 for p in precision]
    recall    = [r * 100 for r in recall]
    f1        = [f * 100 for f in f1]

    fig, ax = plt.subplots(figsize=(10,6))
    x = np.arange(len(models))
    ax.bar(x - 0.2, precision, width=0.2, label='Precision')
    ax.bar(x, recall, width=0.2, label='Recall')
    ax.bar(x + 0.2, f1, width=0.2, label='F1-Score')

    ax.set_xticks(x)
    ax.set_xticklabels([m.capitalize() for m in models])
    ax.set_ylabel("Score (%)")
    ax.set_title("Recommendation Accuracy Metrics")
    ax.legend()

    plot_file = os.path.join(STATIC_DIR, "accuracy_plot.png")
    plt.tight_layout()
    plt.savefig(plot_file)
    plt.close()
    return plot_file


# -------------------- FLASK ROUTES --------------------
@app.before_request
def require_login():
    allowed_routes = ['login', 'signup', 'static', 'recommend_page', 'get_suggestions_api']
    if request.endpoint not in allowed_routes and 'user' not in session:
        return redirect(url_for('login'))

@app.route('/')
def index():
    if 'user' in session:
        return redirect(url_for('home'))
    return redirect(url_for('login'))

@app.route('/home')
def home():
    if 'user' not in session:
        return redirect(url_for('login'))

    # Top movies (from ratings file if available)
    top_movies = []
    ratings = get_cached_ratings()
    if not ratings.empty:
        uid = session.get('user_id', int(ratings['userId'].iat[0]) if not ratings.empty else 1)
        user_r = ratings[ratings['userId'] == uid]
        if not user_r.empty:
            top_movies = list(user_r.sort_values('rating', ascending=False)['movie_title'].astype(str).head(10))

    if not top_movies:
        top_movies = ["Stand by Me (1986)", "Secrets & Lies (1996)", "Laura (1944)",
                      "Lone Star (1996)", "Fargo (1996)", "Bonnie and Clyde (1967)", "Sunset Blvd. (1950)"]

    recommended_titles = hybrid_titles("KGF Chapter 1", user_id=1) if 'user' in session else []
    recommended = recommended_titles if recommended_titles else ["No recommendations yet. Try searching a movie."]

    new_releases_data = get_new_releases()
    new_releases = [movie['movie_title'] for movie in new_releases_data]

    accuracies = get_recommendation_accuracies()
    logger.info("DEBUG: Accuracies: %s", accuracies)
    if accuracies:
        accuracy_plot = plot_accuracies(accuracies)
    else:
        accuracy_plot = None

    return render_template(
        'home.html',
        top_movies=top_movies,
        recommended=recommended,
        new_releases=new_releases,
        suggestions=get_suggestions(),
        accuracies=accuracies
    )
def get_cached_ratings():
    """Return cached ratings DataFrame; reload only if file mtime changed."""
    global RATINGS_CACHE, RATINGS_MTIME
    if not os.path.exists(RATINGS_CSV):
        RATINGS_CACHE = pd.DataFrame()
        RATINGS_MTIME = None
        return RATINGS_CACHE
    mtime = os.path.getmtime(RATINGS_CSV)
    if RATINGS_CACHE is None or RATINGS_MTIME != mtime:
        RATINGS_CACHE = safe_read_csv(RATINGS_CSV)
        RATINGS_MTIME = mtime
    return RATINGS_CACHE

@app.route('/rate_page', methods=['GET', 'POST'])
def rate_new_movie():
    if request.method == 'POST':
        movie_name = request.form.get('movie_name', '').strip()
        rating = request.form.get('rating', '').strip()
        # Append rating safely
        with open(CSV_FILE, 'a', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            writer.writerow([movie_name, rating])
        flash(f'Rating for "{movie_name}" submitted successfully!')
        return redirect(url_for('home'))
    return render_template('rate_new_movie.html')

@app.route("/similarity", methods=["POST"])
def similarity():
    movie = request.form.get('name', '').strip()
    translations = {
        "ಕೆಜಿಎಫ್ ಅಧ್ಯಾಯ ೧": "KGF Chapter 1",
        "ಕೆಜಿಎಫ್ ಅಧ್ಯಾಯ ೨": "KGF Chapter 2",
        "ಕಾಂತಾರ": "Kantara",
        "ವಿಕ್ರಾಂತ್ ರೋಣ": "Vikrant Rona",
        "೭೭೭ ಚಾರ್ಲಿ": "777 Charlie",
        "ಗರುಡ ಗಮನಾ ವೃಷಭ ವಾಹನ": "Garuda Gamana Vrishabha Vahana",
        "ಲೂಸಿಯಾ": "Lucia",
        "ಉಗ್ರಮ್": "Ugramm",
        "ಕಿರಿಕ್ ಪಾರ್ಟಿ": "Kirik Party",
        "ರಿಚರ್ಡ್ ಆಂಥನಿ": "Richard Anthony"
    }
    for k, v in translations.items():
        if k in movie:
            movie = v
            break
    titles = hybrid_titles(movie)
    if not titles:
        return "Sorry! The movie you requested is not in our database. Please check the spelling or try with some other movies"
    return "---".join(titles)

@app.route('/test_accuracy')
def test_accuracy():
    if not os.path.exists(RATINGS_CSV):
        return "⚠️ Ratings file not found."
    ratings = safe_read_csv(RATINGS_CSV)
    if ratings.empty or not {'userId','movie_title','rating'}.issubset(ratings.columns):
        return "⚠️ Ratings file is invalid or missing columns."
    train_df, test_df = train_test_split(ratings, test_size=0.2, random_state=42)
    cb_prec, cb_rec = evaluate_content_based(test_df)
    collab_prec, collab_rec = evaluate_collaborative(test_df, train_df)
    hybrid_precision = (cb_prec + collab_prec)/2
    hybrid_recall = (cb_rec + collab_rec)/2

    logger.info("=== Recommendation System Accuracy ===")
    logger.info("Content-Based: Precision@10=%.3f, Recall@10=%.3f, F1=%.3f", cb_prec, cb_rec, f1_score(cb_prec, cb_rec))
    logger.info("Collaborative: Precision@10=%.3f, Recall@10=%.3f, F1=%.3f", collab_prec, collab_rec, f1_score(collab_prec, collab_rec))
    logger.info("Hybrid: Precision@10=%.3f, Recall@10=%.3f, F1=%.3f", hybrid_precision, hybrid_recall, f1_score(hybrid_precision, hybrid_recall))
    return "✅ Accuracy calculated! Check your server logs/terminal for details."

@app.route('/test_recommendations')
def test_recommendations():
    movie_name = "KGF Chapter 1"
    user_id = 1
    logger.info("=== Testing Recommendation System ===")
    content_recs = content_based_recommendations(movie_name)
    logger.info("Content-Based Recommendations: %s", content_recs)
    collab_recs = collaborative_recommendations(user_id)
    logger.info("Collaborative Recommendations: %s", collab_recs)
    hybrid_recs = hybrid_titles(movie_name, user_id)
    logger.info("Hybrid Recommendations: %s", hybrid_recs)
    return "Check your server logs/terminal for printed recommendation results!"

@app.route("/recommend", methods=["POST"])
def recommend():
    title = request.form.get('title', '')
    imdb_id = request.form.get('imdb_id', '')
    poster = request.form.get('poster', '')
    genres = request.form.get('genres', '')
    overview = request.form.get('overview', '')
    director_name=request.form.get('director_name', '')
    actor_name=request.form.get('actor_name', '')
    vote_average = request.form.get('rating', '')
    vote_count = request.form.get('vote_count', '')
    release_date = request.form.get('release_date', '')
    runtime = request.form.get('runtime', '')
    status = request.form.get('status', '')
    rec_movies = request.form.get('rec_movies', '[]')
    rec_posters = request.form.get('rec_posters', '[]')

    rec_movies_list = convert_to_list(rec_movies)
    rec_posters_list = convert_to_list(rec_posters)

    # remove duplicates preserving order
    final_titles = []
    final_posters = []
    seen = set()
    for t, p in zip(rec_movies_list, rec_posters_list):
        nt = normalize_title(t)
        if nt not in seen:
            seen.add(nt)
            final_titles.append(t)
            final_posters.append(p)

    movie_cards = { final_posters[i]: final_titles[i] for i in range(min(len(final_titles), len(final_posters))) }

    recommendations = []
    for i, (t, p) in enumerate(zip(final_titles, final_posters), start=1):
        meta = get_movie_metadata(t)
        recommendations.append({
            "rank": i,
            "title": meta.get('movie_title', t),
            "poster": p or meta.get('poster', '/static/default.jpg'),
            "overview": meta.get('overview', ''),
            "rating": meta.get('vote_average', vote_average)
        })

    # Sentiment analysis (optional — only if classifier and vectorizer available)
    reviews_list, reviews_status = [], []
    try:
        if imdb_id and vectorizer is not None and clf is not None:
            url = f"https://www.imdb.com/title/{imdb_id}/reviews?ref_=tt_ql_3"
            response = requests.get(url, timeout=10)
            soup = BeautifulSoup(response.text, 'lxml')
            soup_result = soup.find_all("div", {"class": "text show-more__control"})
            for review in soup_result:
                text = review.get_text(strip=True)
                if text:
                    reviews_list.append(text)
                    movie_vector = vectorizer.transform([text])
                    pred = clf.predict(movie_vector)
                    reviews_status.append('Good' if pred else 'Bad')
    except Exception:
        logger.exception("Sentiment scraping/prediction failed.")

    movie_reviews = { reviews_list[i]: reviews_status[i] for i in range(len(reviews_list)) }

    return render_template(
        'recommend.html',
        title=title,
        poster=poster,
        overview=overview,
        vote_average=vote_average,
        vote_count=vote_count,
        release_date=release_date,
        runtime=runtime,
        director_name=director_name,
        actor_name=actor_name,
        status=status,
        genres=genres,
        movie_cards=movie_cards,
        reviews=movie_reviews,
        casts={},
        cast_details={},
        recommendations=recommendations,
        suggestions=get_suggestions()
    )

@app.route('/signup', methods=['GET','POST'])
def signup():
    if request.method == 'POST':
        username = request.form.get('username','').strip()
        password = request.form.get('password','').strip()
        if not os.path.exists(USERS_FILE):
            with open(USERS_FILE, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(['username','password'])
        # check exists
        with open(USERS_FILE, newline='', encoding='utf-8') as f:
            reader = csv.reader(f)
            next(reader, None)
            for row in reader:
                if row and row[0] == username:
                    flash('Username already exists.', 'warning')
                    return render_template('signup.html')
        hashed_password = generate_password_hash(password)
        with open(USERS_FILE, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([username, hashed_password])
        flash('Account created successfully!', 'success')
        return redirect(url_for('login'))
    return render_template('signup.html')

@app.route('/login', methods=['GET','POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username','')
        password = request.form.get('password','')
        if username == 'admin' and password == 'admin123':
            session['user'] = username
            session['user_id'] = 1
            flash('Admin login successful!', 'success')
            return redirect(url_for('home'))
        if os.path.exists(USERS_FILE):
            with open(USERS_FILE, newline='', encoding='utf-8') as f:
                reader = csv.reader(f)
                next(reader, None)
                for row in reader:
                    if row and row[0] == username and check_password_hash(row[1], password):
                        session['user'] = username
                        session['user_id'] = 1
                        flash('Login successful!', 'success')
                        return redirect(url_for('home'))
        flash('Invalid username or password', 'danger')
        return render_template('login.html')
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.pop('user', None)
    session.pop('user_id', None)
    flash('You have been logged out.', 'info')
    return redirect(url_for('login'))

@app.route("/recommend_page", methods=["GET"])
def recommend_page():
    return render_template("recommend_page.html")

@app.route('/get_suggestions')
def get_suggestions_api():
    return jsonify(get_suggestions())

# -------------------- Run Server --------------------
if __name__ == '__main__':
    # development convenience - do not use debug=True in production
    app.run(debug=True, host='0.0.0.0', port=int(os.environ.get('PORT', 5000)))
if __name__ == '__main__':
    init_caches(fetch_online=True)
    print(MOVIES_DF.head())  # quick check
    app.run(debug=True)
