# Movie Recommendation Engine

A movie recommendation engine built with Python, scikit-learn and Streamlit.

The application recommends similar movies using item-based collaborative filtering on the MovieLens 100K dataset. Rather than relying on genres or plot descriptions, recommendations are generated from patterns in user ratings.

This project was built to explore one of the classic approaches to recommender systems while practising machine learning, data processing and interactive application development.

---

## Features

- Item-based collaborative filtering
- Cosine similarity between movie rating vectors
- K-Nearest Neighbours (KNN) recommendation model
- Interactive Streamlit interface
- Modular Python project structure
- Unit tests using PyTest
- GitHub Actions workflow

---

## Dataset

This project uses the MovieLens 100K dataset.

Dataset summary:

- 943 users
- 1,682 movies
- 100,000 ratings

---

## How it works

The recommendation pipeline follows these steps:

```text
MovieLens Dataset
        │
        ▼
Data Loading
        │
        ▼
Movie–User Rating Matrix
        │
        ▼
Cosine Similarity
        │
        ▼
K-Nearest Neighbours Search
        │
        ▼
Recommended Movies
        │
        ▼
Streamlit Interface
```

Movie ratings are converted into a sparse movie-user matrix where each row represents a movie and each column represents a user.

Cosine similarity measures how similar two movies are based on their rating patterns. A K-Nearest Neighbours model is then used to retrieve the most similar movies for a selected title.

---

## Why collaborative filtering?

Collaborative filtering recommends movies based on user behaviour rather than movie content.

If two movies receive similar ratings from similar users, they are treated as similar—even if they belong to completely different genres.

This makes collaborative filtering a simple but effective recommendation technique and provides a good introduction to recommender systems.

---

## Project Structure

```text
movie-recommendation-system/

├── app/
│   └── streamlit_app.py
│
├── data/
│   ├── u.data
│   └── u.item
│
├── models/
│   ├── knn_recommender.joblib
│   └── user_movie_matrix.joblib
│
├── reports/
│   └── evaluation.txt
│
├── src/
│   ├── data_loader.py
│   ├── train.py
│   ├── recommend.py
│   └── evaluate.py
│
├── tests/
│   └── test_recommend.py
│
├── requirements.txt
└── README.md
```

---

## Running the project

These commands should be run from the project root folder.

### 1. Clone the repository

```bash
git clone https://github.com/Brxckfuller/movie-recommendation-system.git
cd movie-recommendation-system
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Confirm the dataset is included

The MovieLens 100K files should already be included here:

```text
data/u.data
data/u.item
```

### 4. Train the recommendation model

```bash
python src/train.py
```

This creates the saved recommendation files inside:

```text
models/
```

### 5. Run the Streamlit app

```bash
streamlit run app/streamlit_app.py
```

The app will open in your browser. Select a movie title and the system will return similar movies using item-based collaborative filtering.

### 6. Optional: run tests

```bash
pytest
```

---

## Evaluation

As a simple benchmark, a baseline predictor that always returns the global average movie rating was implemented.

| Metric | Value |
|--------:|------:|
| RMSE | 1.1257 |

The focus of this project is recommendation retrieval rather than rating prediction, so the quality of recommendations is demonstrated through nearest-neighbour search.

---

## Example Recommendation

Input movie:

> Toy Story (1995)

Recommendations returned:

| Rank | Movie | Similarity |
|----:|-------------------------|----------:|
| 1 | Star Wars (1977) | 73.5% |
| 2 | Return of the Jedi (1983) | 70.0% |
| 3 | Independence Day (1996) | 69.0% |
| 4 | The Rock (1996) | 66.5% |
| 5 | Mission: Impossible (1996) | 64.1% |

Recommendations are generated from user rating behaviour rather than movie metadata.

---

## Limitations

Current limitations include:

- Recommendations rely only on explicit user ratings.
- The system does not address the cold-start problem for new users or movies.
- No content-based features (genres, actors or plot summaries) are used.
- The model was developed using the MovieLens 100K dataset.

---

## Author

**Brock Fuller**

Master of Artificial Intelligence  
RMIT University
