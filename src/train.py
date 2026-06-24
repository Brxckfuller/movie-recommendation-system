from pathlib import Path

import joblib
import pandas as pd
from sklearn.neighbors import NearestNeighbors

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

ratings = pd.read_csv(
    DATA_DIR / "u.data",
    sep="\t",
    header=None,
    names=["user_id", "movie_id", "rating", "timestamp"]
)

rating_counts = (
    ratings.groupby("movie_id")
    .size()
    .reset_index(name="rating_count")
)

popular_movie_ids = rating_counts[
    rating_counts["rating_count"] >= 50
]["movie_id"]

filtered_ratings = ratings[
    ratings["movie_id"].isin(popular_movie_ids)
]

user_movie_matrix = filtered_ratings.pivot_table(
    index="movie_id",
    columns="user_id",
    values="rating"
).fillna(0)

knn_model = NearestNeighbors(
    metric="cosine",
    algorithm="brute",
    n_neighbors=21
)

knn_model.fit(user_movie_matrix)

joblib.dump(knn_model, MODEL_DIR / "knn_recommender.joblib")
joblib.dump(user_movie_matrix, MODEL_DIR / "user_movie_matrix.joblib")

print("KNN recommendation model trained successfully.")
print(f"Training matrix shape: {user_movie_matrix.shape}")
print(f"Movies kept after filtering: {len(user_movie_matrix)}")
print(f"Model saved to: {MODEL_DIR / 'knn_recommender.joblib'}")