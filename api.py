from fastapi import FastAPI
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

# Load data
df = pd.read_csv("data/final_movies.csv")

# Vectorize content
tfidf = TfidfVectorizer(stop_words="english")
content_matrix = tfidf.fit_transform(df["content"])

# Similarity matrix
similarity = cosine_similarity(content_matrix)

# Normalize popularity & ratings
scaler = MinMaxScaler()
df[["vote_norm", "popularity_norm"]] = scaler.fit_transform(
    df[["vote_average", "popularity"]]
)

app = FastAPI(title="Movie Recommendation API")

@app.get("/")
def home():
    return {"status": "API is running"}

@app.get("/recommend/{title}")
def recommend(title: str, top_n: int = 5):

    if title not in df["title"].values:
        return {"error": "Movie not found"}

    idx = df[df["title"] == title].index[0]

    # Similarity scores
    sim_scores = list(enumerate(similarity[idx]))

    # Build ranking list
    ranked = []
    for i, sim in sim_scores:
        if i == idx:
            continue

        score = (
            0.6 * sim +
            0.3 * df.loc[i, "vote_norm"] +
            0.1 * df.loc[i, "popularity_norm"]
        )

        ranked.append((i, score))

    ranked = sorted(ranked, key=lambda x: x[1], reverse=True)[:top_n]

    results = df.iloc[[i[0] for i in ranked]][["title", "vote_average", "popularity"]]
    return results.to_dict(orient="records")
