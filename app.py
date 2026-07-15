import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="📚 Course Recommendation System",
    page_icon="📖",
    layout="wide"
)

# Load data and create similarity matrix
@st.cache_resource
def load_data():
    df = pd.read_csv("cleaned_data.csv")

    tfidf = TfidfVectorizer(
        max_features=10000,
        stop_words="english"
    )

    vectors = tfidf.fit_transform(df["tags"]).toarray()

    similarity = cosine_similarity(vectors)

    return df, similarity

df, similarity = load_data()

# Recommendation function
def recommend(course):
    course_index = df[df["course_title"] == course].index[0]

    distances = similarity[course_index]

    courses_list = sorted(
        list(enumerate(distances)),
        key=lambda x: x[1],
        reverse=True
    )[1:6]

    recommended_courses = []

    for i in courses_list:
        recommended_courses.append(df.iloc[i[0]]["course_title"])

    return recommended_courses


# -------------------- UI --------------------

st.title("📚 Course Recommendation System")

st.markdown("""
### Discover courses you'll love

Select a course and get 5 similar course recommendations instantly.
""")

course = st.selectbox(
    "Choose a Course",
    sorted(df["course_title"].unique())
)

if st.button("📖 Recommend Courses", use_container_width=True):

    recommendations = recommend(course)

    st.success(f"Because you selected **{course}**")

    for i, name in enumerate(recommendations, 1):
        st.info(f"📚 {i}. {name}")