import os
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# PROJECT PATHS

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "raw"

# LOAD DATASETS
 
movies = pd.read_csv(DATA_PATH / "movies.csv")
ratings = pd.read_csv(DATA_PATH / "ratings.csv")
tags = pd.read_csv(DATA_PATH / "tags.csv")
links = pd.read_csv(DATA_PATH / "links.csv")

# Add TMDB IDs to movie records
movies = movies.merge(
    links[["movieId", "tmdbId"]],
    on="movieId",
    how="left"
)
# FEATURE ENGINEERING
movie_tags = tags.groupby("movieId")["tag"].apply(
    lambda x: " ".join(x.astype(str))
).reset_index()

movies = movies.merge(movie_tags, on="movieId", how="left")

movies["tag"] = movies["tag"].fillna("")

movies["genres"] = movies["genres"].fillna("").str.replace(
    "|", " ", regex=False
)

movies["content"] = movies["genres"] + " " +movies["tag"]

# CONTENT-BASED MODEL
tfidf = TfidfVectorizer(stop_words="english")

tfidf_matrix = tfidf.fit_transform(movies["content"])

# COLLABORATIVE MODEL

user_movie_matrix = ratings.pivot_table(
    index="userId",
    columns="movieId",
    values="rating"
)

user_similarity = cosine_similarity(
    user_movie_matrix.fillna(0)
)

user_similarity_df = pd.DataFrame(
    user_similarity,
    index=user_movie_matrix.index,
    columns=user_movie_matrix.index

)

# CHECK MODEL SETUP

print("Movies loaded:", movies.shape)
print("Ratings loaded:", tfidf_matrix.shape)
print("User Similarity Matrix:", user_similarity_df.index)

# print("\nDATASET VERIFICATION")

# print("Movies:", movies.shape)
# print("Ratings:", ratings.shape)
# print("Ratings columns:", ratings.columns.tolist())

print("\nMODEL VERIFICATION")

print("TF-IDF Matrix:", tfidf_matrix.shape)
print("User Movie Matrix:", user_movie_matrix.shape)
print("User Similarity Matrix:", user_similarity_df.shape)

def recommend_content(movie_title, n=10):

    movie_title = movie_title.strip().lower()

    movie_index = movies[
        movies["title"].str.strip().str.lower() == movie_title
    ].index

    if len(movie_index) == 0:
        return pd.DataFrame()

    movie_index = movie_index[0]

    similarity_scores = cosine_similarity(
        tfidf_matrix[movie_index],
        tfidf_matrix
    ).flatten()

    similar_indices = similarity_scores.argsort()[::-1]

    similar_indices = similar_indices[
        similar_indices != movie_index
    ]

    recommendations = movies.iloc[similar_indices[:n]][
        ["movieId", "title", "genres"]
    ].copy()

    return recommendations.reset_index(drop=True)
#print(recommend_content("Toy Story (1995)", 10))


def recommend_collaborative(user_id, n=10):

    if user_id not in user_movie_matrix.index:
        return pd.DataFrame()

    # Find users similar to the selected user
    similar_users = user_similarity_df[user_id].sort_values(
        ascending=False
    )

    # Remove the selected user
    similar_users = similar_users.drop(user_id)

    # Select top 10 similar users
    top_users = similar_users.head(10)

    # Get ratings given by similar users
    similar_user_ratings = user_movie_matrix.loc[top_users.index]

    # Calculate weighted ratings
    weighted_ratings = similar_user_ratings.fillna(0).T.dot(top_users)

    # Calculate similarity contribution
    similarity_sum = similar_user_ratings.notna().T.dot(
        top_users.abs()
    )

    # Avoid division by zero
    similarity_sum = similarity_sum.replace(0, np.nan)

    predicted_ratings = weighted_ratings / similarity_sum

    # Remove movies already rated by the selected user
    already_rated = user_movie_matrix.loc[user_id].dropna().index

    predicted_ratings = predicted_ratings.drop(
        already_rated, errors="ignore"
    )

    predicted_ratings = predicted_ratings.dropna()

    # Select top recommended movies
    top_movies = predicted_ratings.sort_values(
        ascending=False
    ).head(n)

    # Get movie details
    recommendations = movies[
        movies["movieId"].isin(top_movies.index)
    ][["movieId", "title", "genres"]].copy()

    recommendations["predicted_rating"] = (
        recommendations["movieId"].map(top_movies)
    )

    return recommendations.sort_values(
        by="predicted_rating",
        ascending=False
    ).reset_index(drop=True)
#print(recommend_collaborative(user_id=1, n=10))

def recommend_hybrid(user_id, n=10):

    # Get collaborative recommendations
    collab_recommendations = recommend_collaborative(user_id, 50)

    if collab_recommendations.empty:
        return pd.DataFrame()

    # Get movies liked by this user
    liked_movies = ratings[
        (ratings["userId"] == user_id) &
        (ratings["rating"] >= 4.0)
    ]["movieId"].tolist()

    # Collect content-based recommendations
    content_ids = []

    for movie_id in liked_movies[:5]:

        movie_title = movies.loc[
            movies["movieId"] == movie_id, "title"
        ]

        if not movie_title.empty:
            recommendations = recommend_content(
                movie_title.iloc[0], 10
            )

            content_ids.extend(
                recommendations["movieId"].tolist()
            )

    # Remove movies already rated by the user
    already_rated = set(
        ratings[ratings["userId"] == user_id]["movieId"]
    )

    # Reciprocal Rank Fusion
    scores = {}

    for rank, movie_id in enumerate(
        collab_recommendations["movieId"], start=1
    ):
        scores[movie_id] = scores.get(movie_id, 0) + 1 / (60 + rank)

    for rank, movie_id in enumerate(content_ids, start=1):
        if movie_id not in already_rated:
            scores[movie_id] = scores.get(movie_id, 0) + 1 / (60 + rank)

    # Sort movies by combined score
    ranked_movies = sorted(
        scores,
        key=scores.get,
        reverse=True
    )

    ranked_movies = [
        movie_id for movie_id in ranked_movies
        if movie_id not in already_rated
    ][:n]

    # Get movie details
    recommendations = movies[
        movies["movieId"].isin(ranked_movies)
    ][["movieId", "title", "genres"]].copy()

    recommendations["hybrid_score"] = (
        recommendations["movieId"].map(scores)
    )

    return recommendations.sort_values(
        "hybrid_score",
        ascending=False
    ).reset_index(drop=True)
#print(recommend_hybrid(user_id=1, n=10))
