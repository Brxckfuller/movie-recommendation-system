# Movie Recommendation System

An end-to-end movie recommendation system built with Python, scikit-learn and Streamlit.

The app uses item-based collaborative filtering to recommend movies that have similar user rating patterns in the MovieLens 100K dataset.

## Features

- K-Nearest Neighbors recommendation model
- Cosine similarity between movie rating vectors
- Interactive Streamlit app
- Movie analytics dashboard
- Most-rated and highest-rated movie summaries
- Recommendation similarity chart
- Automated tests with PyTest
- Reproducible project structure

## Dataset

This project uses the MovieLens 100K dataset.

The dataset contains:

- 943 users
- 1,682 movies
- 100,000 ratings

## How It Works

The model builds a movie-user rating matrix where:

- each row represents a movie
- each column represents a user
- each value represents that user's rating for the movie

A K-Nearest Neighbors model is then trained using cosine similarity. When a movie is selected, the system finds movies with the most similar rating patterns.

## Tech Stack

- Python
- Pandas
- scikit-learn
- Streamlit
- Matplotlib
- Joblib
- PyTest
- GitHub Actions

## Project Structure

```text
movie-recommendation-system/
├── app/
│   └── streamlit_app.py
├── data/
│   ├── u.data
│   └── u.item
├── models/
│   ├── knn_recommender.joblib
│   └── user_movie_matrix.joblib
├── reports/
│   └── evaluation.txt
├── src/
│   ├── data_loader.py
│   ├── evaluate.py
│   ├── recommend.py
│   └── train.py
├── tests/
│   └── test_recommend.py
├── requirements.txt
├── Makefile
└── README.md
## Running the Project

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the KNN Model

```bash
python src/train.py
```

Expected output:

```text
KNN recommendation model trained successfully.
Training matrix shape: (1682, 943)
Model saved to: models/knn_recommender.joblib
```

### 3. Generate Recommendations

```bash
python src/recommend.py
```

Example output:

```text
Recommendations similar to Toy Story (1995):

1. Star Wars (1977) - Similarity: 73.5%
2. Return of the Jedi (1983) - Similarity: 70.0%
3. Independence Day (ID4) (1996) - Similarity: 69.0%
4. Rock, The (1996) - Similarity: 66.5%
5. Mission: Impossible (1996) - Similarity: 64.1%
```

### 4. Run Evaluation

```bash
python src/evaluate.py
```

Expected output:

```text
MovieLens 100K Dataset Summary

Users: 943
Movies: 1682
Ratings: 100000
Average Rating: 3.53

Baseline Evaluation

Global Average RMSE: 1.1257

Model Used in App

Item-based Collaborative Filtering
K-Nearest Neighbors
Cosine Similarity
```

### 5. Run Tests

```bash
make test
```

Expected output:

```text
1 passed
```

### 6. Launch the Streamlit Application

```bash
streamlit run app/streamlit_app.py
```

The application will be available at:

```text
http://localhost:8501
```

## Evaluation

The project was evaluated using a simple baseline predictor that always predicts the global average movie rating.

### Baseline Results

| Metric | Value |
|----------|----------|
| RMSE | 1.1257 |

### Recommendation Model

The deployed recommendation engine uses:

- Item-based Collaborative Filtering
- K-Nearest Neighbors (KNN)
- Cosine Similarity
- MovieLens 100K Dataset

### Example Recommendation

Input movie:

```text
Toy Story (1995)
```

Top recommendations returned by the model:

| Rank | Movie | Similarity |
|------|--------|------------|
| 1 | Star Wars (1977) | 73.5% |
| 2 | Return of the Jedi (1983) | 70.0% |
| 3 | Independence Day (ID4) (1996) | 69.0% |
| 4 | Rock, The (1996) | 66.5% |
| 5 | Mission: Impossible (1996) | 64.1% |

These recommendations are generated from user rating behaviour rather than movie genres or descriptions.

## Author

Brock Fuller

Master of Artificial Intelligence – RMIT University
