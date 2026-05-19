import streamlit as st
import pickle
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="centered")

@st.cache_resource
def load_data():
    movies = pickle.load(open('movies.pkl', 'rb'))
    cv = CountVectorizer(max_features=5000, stop_words='english')
    vectors = cv.fit_transform(movies['tags']).toarray()
    similarity = cosine_similarity(vectors)
    return movies, similarity

movies, similarity = load_data()

st.title("🎬 Movie Recommendation System")
st.markdown("Select a movie and get 5 similar recommendations instantly.")
st.divider()

selected_movie = st.selectbox("Select a movie", movies['title'].values)

if st.button("Get Recommendations", use_container_width=True):
    idx = movies[movies['title'] == selected_movie].index[0]
    distances = sorted(
        list(enumerate(similarity[idx])),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]
    
    st.divider()
    st.subheader("Recommended Movies:")
    for i, score in distances:
        col1, col2 = st.columns([3, 1])
        col1.write(movies.iloc[i]['title'])
        col2.write(str(round(score * 100, 1)) + "% match")

st.divider()
st.caption("Content-based filtering | TMDB 5000 Dataset | CountVectorizer + Cosine Similarity")