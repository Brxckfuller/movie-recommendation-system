from pathlib import Path

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

knn_model = joblib.load(MODEL_DIR / "knn_recommender.joblib")
user_movie_matrix = joblib.load(MODEL_DIR / "user_movie_matrix.joblib")

movies = pd.read_csv(
    DATA_DIR / "u.item",
    sep="|",
    encoding="latin-1",
    header=None,
    usecols=[0, 1],
    names=["movie_id", "title"]
)


def recommend(movie_title, n_recommendations=5):
    matches = movies[
        movies["title"].str.lower() == movie_title.lower()
    ]

    if matches.empty:
        return []

    movie_id = matches.iloc[0]["movie_id"]

    if movie_id not in user_movie_matrix.index:
        return []

    movie_vector = user_movie_matrix.loc[movie_id].values.reshape(1, -1)

    distances, indices = knn_model.kneighbors(
        movie_vector,
        n_neighbors=n_recommendations + 1
    )

    recommendations = []

    for distance, idx in zip(
        distances.flatten()[1:],
        indices.flatten()[1:]
    ):
        similar_movie_id = user_movie_matrix.index[idx]

        title = movies.loc[
            movies["movie_id"] == similar_movie_id,
            "title"
        ].values[0]

        similarity = 1 - distance

        recommendations.append(
            {
                "title": title,
                "similarity": round(similarity, 3)
            }
        )

    return recommendations


if __name__ == "__main__":
    movie = "Toy Story (1995)"

    print(f"\nRecommendations similar to {movie}:\n")

    recommendations = recommend(movie)

    for rec in recommendations:
        print(f"{rec['title']} — similarity: {rec['similarity']}") 