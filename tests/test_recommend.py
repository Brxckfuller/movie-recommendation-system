from src.recommend import recommend


def test_recommend():
    recommendations = recommend("Toy Story (1995)")

    assert len(recommendations) > 0
    assert isinstance(recommendations, list)
    assert "title" in recommendations[0]
    assert "similarity" in recommendations[0]