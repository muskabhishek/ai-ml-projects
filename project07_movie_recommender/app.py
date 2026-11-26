"""
Streamlit UI for the movie recommender.
Run:  streamlit run app.py
"""

import streamlit as st

from recommender import MovieRecommender

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")
st.title("🎬 Movie Recommender")


@st.cache_resource(show_spinner="Loading movies...")
def load():
    return MovieRecommender()


rec = load()
tab1, tab2 = st.tabs(["Similar movies", "Top by genre"])

with tab1:
    query = st.text_input("Type a movie you like", "Inception")
    options = rec.search(query, limit=15)["title"].tolist() if query else []
    if options:
        movie = st.selectbox("Pick the exact movie", options)
        n = st.slider("How many recommendations?", 5, 20, 10)
        st.dataframe(rec.recommend(movie, n=n), use_container_width=True)
    elif query:
        st.warning("No movie found. Try another title.")

with tab2:
    genres = sorted({g for gs in rec.movies["genres"] for g in gs.split("|")} - {"(no genres listed)"})
    genre = st.selectbox("Genre", genres, index=genres.index("Comedy"))
    st.dataframe(rec.top_in_genre(genre, 15), use_container_width=True)
