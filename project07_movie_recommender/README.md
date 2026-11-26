# Project 7: Movie Recommender

A content-based recommender built on the **MovieLens** dataset (9,700 movies, 100k ratings, user tags).

## How it works
1. Each movie gets a "profile" made from its genres (weighted ×3) plus user tags.
2. **TF-IDF** turns profiles into vectors, and **cosine similarity** finds the closest movies.
3. Candidates are re-ranked with an **IMDB-style weighted rating**, so obscure films with 2 votes don't dominate.
4. Regex pulls the release year out of titles, e.g. `Toy Story (1995)`.

## Run
```bash
python recommender.py "Toy Story"
streamlit run app.py
```
