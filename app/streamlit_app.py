from pathlib import Path
import sys

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = BASE_DIR / "src"
DATA_DIR = BASE_DIR / "data"

sys.path.insert(0, str(SRC_DIR))

from recommend import recommend, user_movie_matrix

st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="centered"
)

st.title("🎬 Movie Recommendation System")

st.write(
    "A collaborative filtering app that recommends similar movies using MovieLens user rating patterns."
)

movies = pd.read_csv(
    DATA_DIR / "u.item",
    sep="|",
    encoding="latin-1",
    header=None,
    usecols=[0, 1],
    names=["movie_id", "title"]
)

ratings = pd.read_csv(
    DATA_DIR / "u.data",
    sep="\t",
    header=None,
    names=["user_id", "movie_id", "rating", "timestamp"]
)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Users", ratings["user_id"].nunique())

with col2:
    st.metric("Movies", movies["movie_id"].nunique())

with col3:
    st.metric("Ratings", f"{len(ratings):,}")

st.divider()

# =========================
# Recommendations first
# =========================

st.header("🎯 Get Recommendations")

available_movies = movies[
    movies["movie_id"].isin(user_movie_matrix.index)
].copy()

movie_list = available_movies["title"].sort_values().tolist()

default_movie = "Toy Story (1995)"
default_index = movie_list.index(default_movie) if default_movie in movie_list else 0

movie_title = st.selectbox(
    "Search for a movie",
    movie_list,
    index=default_index
)

n_recommendations = st.slider(
    "Number of recommendations",
    min_value=1,
    max_value=10,
    value=5
)

if st.button("Recommend"):
    recommendations = recommend(
        movie_title,
        n_recommendations=n_recommendations
    )

    st.subheader(f"Movies similar to {movie_title}")

    if not recommendations:
        st.warning("No recommendations found.")
    else:
        recommendation_df = pd.DataFrame(recommendations)

        recommendation_df["Rank"] = range(1, len(recommendation_df) + 1)

        recommendation_df["Similarity (%)"] = (
            recommendation_df["similarity"] * 100
        ).round(1)

        chart_df = recommendation_df.sort_values(
            by="similarity",
            ascending=True
        )

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.barh(chart_df["title"], chart_df["Similarity (%)"])
        ax.set_xlabel("Similarity (%)")
        ax.set_ylabel("Recommended Movie")
        ax.set_title("Recommendation Similarity Scores")

        st.pyplot(fig)

        st.caption(
            "Recommendations are generated using item-based collaborative filtering "
            "with K-Nearest Neighbors and cosine similarity."
        )

        display_df = recommendation_df[
            ["Rank", "title", "Similarity (%)"]
        ].rename(
            columns={
                "title": "Movie"
            }
        )

        st.dataframe(
            display_df,
            hide_index=True,
            use_container_width=True
        )

st.info(
    """
    **Model:** Item-based collaborative filtering  
    **Algorithm:** K-Nearest Neighbors  
    **Similarity metric:** Cosine similarity  
    **Dataset:** MovieLens 100K
    """
)

st.divider()

# =========================
# Analytics second
# =========================

movie_stats = (
    ratings.groupby("movie_id")
    .agg(
        rating_count=("rating", "count"),
        average_rating=("rating", "mean")
    )
    .reset_index()
    .merge(movies, on="movie_id")
)

top_movies = (
    movie_stats
    .sort_values(by="rating_count", ascending=False)
    .head(10)
)

highest_rated = (
    movie_stats[movie_stats["rating_count"] >= 100]
    .sort_values(by="average_rating", ascending=False)
    .head(10)
)

st.header("📊 Movie Analytics")

st.subheader("Most Rated Movies")

st.dataframe(
    top_movies[["title", "rating_count", "average_rating"]],
    hide_index=True,
    use_container_width=True
)

fig, ax = plt.subplots(figsize=(8, 4))
ax.barh(top_movies["title"], top_movies["rating_count"])
ax.set_xlabel("Number of Ratings")
ax.set_ylabel("Movie")
ax.set_title("Top 10 Most Rated Movies")
ax.invert_yaxis()

st.pyplot(fig)

st.subheader("Highest Rated Movies")

st.caption(
    "Only movies with at least 100 ratings are included to avoid obscure movies with very few reviews."
)

st.dataframe(
    highest_rated[["title", "rating_count", "average_rating"]],
    hide_index=True,
    use_container_width=True
)