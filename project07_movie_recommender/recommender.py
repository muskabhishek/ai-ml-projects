"""
Project 7: Content-based Movie Recommender (MovieLens small: 9,700 movies, 100k ratings).

Idea: describe each movie by its genres + user tags, turn the text into TF-IDF vectors,
      and recommend movies whose vectors are closest (cosine similarity).
      Results are re-ranked with a weighted rating so popular, well-rated films come first.
Run:  python recommender.py "Toy Story"
"""

import io
import re
import sys
import zipfile
from pathlib import Path

import pandas as pd
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

DATA_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
DATA_DIR = Path(__file__).parent / "data"


def download_data() -> None:
    if (DATA_DIR / "movies.csv").exists():
        return
    print("Downloading MovieLens dataset...")
    r = requests.get(DATA_URL, timeout=60)
    r.raise_for_status()
    DATA_DIR.mkdir(exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        for name in ["movies.csv", "ratings.csv", "tags.csv"]:
            (DATA_DIR / name).write_bytes(z.read(f"ml-latest-small/{name}"))


class MovieRecommender:
    def __init__(self, min_votes: int = 10):
        download_data()
        movies = pd.read_csv(DATA_DIR / "movies.csv")
        ratings = pd.read_csv(DATA_DIR / "ratings.csv")
        tags = pd.read_csv(DATA_DIR / "tags.csv")

        # Year from the title using regex: "Toy Story (1995)" -> 1995
        movies["year"] = movies["title"].str.extract(r"\((\d{4})\)\s*$").astype(float)

        stats = ratings.groupby("movieId")["rating"].agg(avg_rating="mean", votes="count")
        movies = movies.merge(stats, on="movieId", how="left").fillna({"avg_rating": 0, "votes": 0})

        # IMDB-style weighted rating: trusts averages only when there are enough votes
        C, m = movies["avg_rating"].mean(), min_votes
        v, R = movies["votes"], movies["avg_rating"]
        movies["score"] = (v / (v + m)) * R + (m / (v + m)) * C

        tag_text = (
            tags.assign(tag=tags["tag"].astype(str).str.lower())
            .groupby("movieId")["tag"].apply(lambda t: " ".join(t))
        )
        movies = movies.merge(tag_text, on="movieId", how="left").fillna({"tag": ""})
        # Genres are repeated so they weigh more than free-text tags
        genres = movies["genres"].str.replace("|", " ", regex=False).str.replace("-", "", regex=False)
        movies["profile"] = (genres + " ") * 3 + movies["tag"]

        self.movies = movies.reset_index(drop=True)
        self.tfidf = TfidfVectorizer(stop_words="english").fit_transform(self.movies["profile"])

    def search(self, query: str, limit: int = 10) -> pd.DataFrame:
        """Find movies whose title contains the query (case-insensitive)."""
        mask = self.movies["title"].str.contains(re.escape(query), case=False, na=False)
        return self.movies[mask].sort_values("votes", ascending=False).head(limit)

    def recommend(self, title: str, n: int = 10, min_votes: int = 20) -> pd.DataFrame:
        matches = self.search(title, limit=1)
        if matches.empty:
            raise ValueError(f"No movie found matching '{title}'")
        idx = matches.index[0]

        sims = linear_kernel(self.tfidf[idx], self.tfidf).ravel()
        cand = self.movies.assign(similarity=sims).drop(index=idx)
        cand = cand[cand["votes"] >= min_votes]
        # Shortlist by content similarity, then re-rank mixing similarity and quality
        cand = cand.nlargest(50, "similarity")
        cand["final"] = 0.7 * cand["similarity"] + 0.3 * (cand["score"] / 5)
        cols = ["title", "genres", "avg_rating", "votes", "similarity"]
        return cand.nlargest(n, "final")[cols].round(2).reset_index(drop=True)

    def top_in_genre(self, genre: str, n: int = 10) -> pd.DataFrame:
        g = self.movies[self.movies["genres"].str.contains(genre, case=False)]
        return g.nlargest(n, "score")[["title", "avg_rating", "votes"]].round(2).reset_index(drop=True)


if __name__ == "__main__":
    query = sys.argv[1] if len(sys.argv) > 1 else "Toy Story"
    rec = MovieRecommender()
    picked = rec.search(query, 1)["title"].iloc[0]
    print(f"Because you liked: {picked}\n")
    print(rec.recommend(query).to_string())
