
import requests
import pandas as pd
import streamlit as st

from recommender import recommend_hybrid


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="CineMatch | Movie Discovery",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. LOAD TMDB MAPPING
# ==========================================

@st.cache_data
def load_movie_tmdb_map():
    links = pd.read_csv("data/raw/links.csv")
    return links.set_index("movieId")["tmdbId"].to_dict()


movie_tmdb_map = load_movie_tmdb_map()


# ==========================================
# 3. FETCH MOVIE POSTERS
# ==========================================

@st.cache_data(ttl=86400, show_spinner=False)
def fetch_poster(tmdb_id, api_key):

    if pd.isna(tmdb_id):
        return None

    try:
        url = f"https://api.themoviedb.org/3/movie/{int(tmdb_id)}"

        response = requests.get(
            url,
            params={"api_key": api_key},
            timeout=10
        )

        response.raise_for_status()

        poster_path = response.json().get("poster_path")

        if poster_path:
            return f"https://image.tmdb.org/t/p/w500{poster_path}"

    except (requests.RequestException, ValueError):
        return None

    return None


# ==========================================
# 4. CUSTOM THEME
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #0B1020;
    color: #F1F5F9;
}

header[data-testid="stHeader"] {
    background-color: #0B1020;
}

[data-testid="stSidebar"] {
    background-color: #121A2D;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #FFFFFF !important;
}

p, label, span {
    color: #CBD5E1;
}

.hero-box {
    background: linear-gradient(120deg, #172554, #312E81, #581C87);
    padding: 35px;
    border-radius: 18px;
    margin-bottom: 25px;
}

.stButton > button {
    background: linear-gradient(90deg, #7C3AED, #4F46E5);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    min-height: 45px;
}

.stButton > button:hover {
    border: 1px solid #A78BFA;
    color: white;
}

[data-testid="stMetric"] {
    background: #151F33;
    border: 1px solid #293957;
    padding: 18px;
    border-radius: 12px;
}

hr {
    border-color: #293957;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 5. HERO SECTION
# ==========================================

st.markdown("""
<div class="hero-box">
    <h1>🎬 CineMatch</h1>
    <p>
        Discover your next favourite movie.
        Personalized recommendations powered by Machine Learning.
    </p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# 6. SIDEBAR
# ==========================================

st.sidebar.title("🎯 Your Preferences")

st.sidebar.caption("Customize your recommendations")

user_id = st.sidebar.number_input(
    "Enter User ID",
    min_value=1,
    max_value=610,
    value=1,
    step=1
)

number_of_movies = st.sidebar.slider(
    "Number of recommendations",
    min_value=5,
    max_value=20,
    value=10
)

st.sidebar.divider()

st.sidebar.subheader("🧠 Recommendation Engine")

st.sidebar.write("✓ Content-Based Filtering")
st.sidebar.write("✓ Collaborative Filtering")
st.sidebar.write("✓ Hybrid Recommendation")

st.sidebar.divider()

st.sidebar.caption("CineMatch | AI/ML Project")


# ==========================================
# 7. GENERATE RECOMMENDATIONS
# ==========================================

if st.button("✨ Discover My Movies", use_container_width=True):

    with st.spinner("Finding movies you'll love..."):

        recommendations = recommend_hybrid(
            int(user_id),
            number_of_movies
        )

    if recommendations.empty:

        st.session_state.pop("recommendations", None)
        st.warning("No recommendations found. Try another User ID.")

    else:

        st.session_state["recommendations"] = recommendations
        st.session_state["selected_user"] = int(user_id)


# ==========================================
# 8. DISPLAY RECOMMENDATIONS
# ==========================================

if "recommendations" in st.session_state:

    recommendations = st.session_state["recommendations"]
    selected_user = st.session_state["selected_user"]

    st.subheader("✨ Your Recommended Movies")

    # Statistics

    col1, col2, col3 = st.columns(3)

    col1.metric("Movies Found", len(recommendations))
    col2.metric("Selected User", selected_user)
    col3.metric("Recommendation Type", "Hybrid")

    st.divider()

    # Load TMDB API key securely

    try:
        tmdb_api_key = st.secrets["TMDB_API_KEY"]

    except (KeyError, FileNotFoundError):
        tmdb_api_key = None

    if not tmdb_api_key:
        st.warning(
            "TMDB API key not found. Check your "
            ".streamlit/secrets.toml file."
        )

    # ======================================
    # MOVIE CARDS
    # ======================================

    for start in range(0, len(recommendations), 2):

        columns = st.columns(2)

        for column, index in zip(
            columns,
            range(start, min(start + 2, len(recommendations)))
        ):

            movie = recommendations.iloc[index]

            title = str(movie["title"])
            genres = str(movie["genres"])
            score = float(movie["hybrid_score"])

            with column:

                with st.container(border=True):

                    st.caption(f"RECOMMENDATION #{index + 1}")

                    # Find TMDB ID using MovieLens ID

                    tmdb_id = movie_tmdb_map.get(
                        int(movie["movieId"])
                    )

                    # Fetch poster

                    poster_url = None

                    if tmdb_api_key and pd.notna(tmdb_id):

                        poster_url = fetch_poster(
                            tmdb_id,
                            tmdb_api_key
                        )

                    # Display poster

                    if poster_url:

                        st.image(
                            poster_url,
                            use_container_width=True
                        )

                    else:

                        st.markdown(
                            "<div style='background:#151F33;"
                            "height:220px;border-radius:10px;"
                            "display:flex;align-items:center;"
                            "justify-content:center;font-size:55px;'>"
                            "🎬</div>",
                            unsafe_allow_html=True
                        )

                        st.caption("Poster unavailable")

                    st.subheader(title)

                    genre_list = genres.split()

                    st.markdown("**Genres**")
                    st.write(" · ".join(genre_list))

                    st.divider()

                    st.caption(
                        f"Hybrid relevance score: {score:.5f}"
                    )

    st.caption(
        "Recommendations generated using Content-Based "
        "and Collaborative Filtering with Reciprocal Rank Fusion."
    )


# ==========================================
# 9. EMPTY STATE
# ==========================================

else:

    st.divider()

    st.subheader("🍿 Ready to discover something new?")

    st.write(
        "Select your User ID from the sidebar and click "
        "'Discover My Movies' to explore personalized movie picks."
    )


# ==========================================
# 10. FOOTER
# ==========================================

st.divider()

st.caption(
    "CineMatch | Built with Python, Pandas, "
    "Scikit-learn and Streamlit"
)

st.caption(
    "Movie poster images and movie metadata provided by "
    "TMDB. This product uses the TMDB API but is not endorsed "
    "or certified by TMDB."
)
