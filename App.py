"""
Streamlit UI for the AI Travel Recommendation App.
Run with: streamlit run app.py
"""

import streamlit as st
from sentence_transformers import SentenceTransformer
from recommend import load_all_destinations, get_recommendations


@st.cache_resource
def load_model():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


@st.cache_data
def load_data():
    return load_all_destinations()


st.set_page_config(page_title="AI Travel Recommender", page_icon="🌍")
st.title("🌍 AI Travel Recommendation App")
st.write("Describe the kind of trip you're looking for, and get smart, meaning-based recommendations.")

model = load_model()
rows = load_data()

user_input = st.text_input("What kind of trip are you looking for?", placeholder="e.g. romantic city with art")
num_results = st.slider("Number of suggestions", min_value=3, max_value=10, value=5)

if st.button("Find Destinations") or user_input:
    if user_input:
        results, used_fallback = get_recommendations(user_input, rows, model, top_n=num_results)

        if used_fallback:
            st.info("We couldn't find a strong match for that — here are some suggestions instead:")
        else:
            st.success("Here are your top matches:")

        for row, score in results:
            score_str = f"{score:.2f}" if score is not None else "N/A"
            with st.container():
                st.subheader(f"{row['name']}, {row['country']}")
                st.write(row["description"])
                st.caption(f"Category: {row['category']}  |  Match score: {score_str}")
                st.divider()