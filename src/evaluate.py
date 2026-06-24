from pathlib import Path
from math import sqrt

import pandas as pd
from sklearn.metrics import mean_squared_error

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(exist_ok=True)

ratings = pd.read_csv(
    DATA_DIR / "u.data",
    sep="\t",
    header=None,
    names=["user_id", "movie_id", "rating", "timestamp"]
)

global_average = ratings["rating"].mean()
predictions = [global_average] * len(ratings)

rmse = sqrt(
    mean_squared_error(
        ratings["rating"],
        predictions
    )
)

summary = f"""
MovieLens 100K Dataset Summary
--------------------------------
Users: {ratings["user_id"].nunique()}
Movies: {ratings["movie_id"].nunique()}
Ratings: {len(ratings)}
Average rating: {global_average:.2f}

Baseline Evaluation
--------------------------------
Global Average RMSE: {rmse:.4f}

Model Used in App
--------------------------------
Item-based collaborative filtering
K-Nearest Neighbors
Cosine similarity
"""

print(summary)

with open(REPORT_DIR / "evaluation.txt", "w") as file:
    file.write(summary)