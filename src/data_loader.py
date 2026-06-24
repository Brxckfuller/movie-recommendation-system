from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"


def load_ratings():
    ratings = pd.read_csv(
        DATA_DIR / "u.data",
        sep="\t",
        names=["user_id", "movie_id", "rating", "timestamp"]
    )

    return ratings


def load_movies():
    movies = pd.read_csv(
        DATA_DIR / "u.item",
        sep="|",
        encoding="latin-1",
        header=None,
        usecols=[0, 1],
        names=["movie_id", "title"]
    )

    return movies


if __name__ == "__main__":
    ratings = load_ratings()
    movies = load_movies()

    print("\nRatings:")
    print(ratings.head())

    print("\nMovies:")
    print(movies.head())