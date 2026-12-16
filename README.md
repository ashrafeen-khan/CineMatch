# 🎬 CineMatch – Hybrid Movie Recommendation System

CineMatch is a movie recommendation system that combines **Content-Based Filtering** and **Collaborative Filtering** to help users discover movies based on movie similarities and user preferences.

The project uses Python and machine learning techniques to generate personalized movie recommendations through an interactive Streamlit application.

## 🚀 Live Demo

[Launch CineMatch] (https://cinematchrecommendationsystem.streamlit.app/)
## 📸 Application Screenshots

### Home Page
![CineMatch Home Page](screenshots/homepage.png)

### Movie Recommendations
![CineMatch Recommendations](screenshots/recommendations.png)

## ✨ Features

- **Content-Based Filtering:** Recommends movies based on genres and user-generated tags using TF-IDF and cosine similarity.
- **Collaborative Filtering:** Uses user rating patterns and user-user similarity to discover movies.
- **Hybrid Recommendation:** Combines both recommendation approaches using Reciprocal Rank Fusion (RRF).
- **Movie Discovery Interface:** Interactive Streamlit application with movie posters.
- **TMDB Integration:** Fetches movie poster images using The Movie Database (TMDB) API.
- **Recommendation Controls:** Users can select a user ID and choose how many recommendations to receive.

## 🧠 Recommendation Architecture

CineMatch uses three recommendation approaches:

### 1. Content-Based Filtering

- Combines movie genres and tags into a content feature.
- Converts text into numerical vectors using TF-IDF.
- Uses cosine similarity to identify movies with similar content.

### 2. Collaborative Filtering

- Creates a user-movie rating matrix.
- Calculates user similarity using cosine similarity.
- Recommends movies based on similar users' rating patterns.

### 3. Hybrid Recommendation

- Combines content-based and collaborative recommendation rankings.
- Uses Reciprocal Rank Fusion (RRF) to merge ranked results.
- Filters out movies already rated by the selected user.

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Visualization | Matplotlib, Seaborn |
| Web Application | Streamlit |
| API Integration | TMDB API |
| Development | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |

## 📈 Model Evaluation

The recommendation approaches are evaluated using **Precision@10** and **Recall@10**.

- **Precision@10:** Measures how many of the top 10 recommended movies are relevant to the user.
- **Recall@10:** Measures how many of the user's relevant movies are successfully included in the top 10 recommendations.

These metrics help compare the performance of Content-Based Filtering, Collaborative Filtering, and the Hybrid Recommendation approach.


## 📊 Dataset

This project uses the **MovieLens Latest Small Dataset**.

It contains movie information, user ratings, tags, and links to external movie databases.

Dataset source: [MovieLens](https://grouplens.org/datasets/movielens/latest/)

## 📁 Project Structure

```text
CineMatch/
│
├── data/
│   └── raw/
│       ├── movies.csv
│       ├── ratings.csv
│       ├── tags.csv
│       └── links.csv
│
├── notebooks/
│   └── CineMatch.ipynb
│
├── app.py
├── recommender.py
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/ashrafeen-khan/CineMatch.git
cd CineMatch
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure TMDB API

Create a TMDB account and obtain an API key from [TMDB](https://www.themoviedb.org/).

Create a folder named `.streamlit` in the project root and add a file named `secrets.toml`:

```toml
TMDB_API_KEY = "your_tmdb_api_key"
```

Keep this file private. Never upload your API key to GitHub.

### 5. Run the application

```bash
python -m streamlit