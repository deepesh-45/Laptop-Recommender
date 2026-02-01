import streamlit as st
import pickle
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# load saved files
tfidf = pickle.load(open("tfidf.pkl", "rb"))
vectors = pickle.load(open("vectors.pkl", "rb"))
laptop = pickle.load(open("laptop.pkl", "rb"))

# Recommender
def recommend(query):
    query=query.lower()
    query_vec=tfidf.transform([query])
    similarity=cosine_similarity(query_vec,vectors).flatten()
    top_idx=np.argsort(similarity)[::-1][1:6]
    return top_idx

# ---------------- UI ---------------- #
st.set_page_config(page_title="Laptop Recommender", layout="centered")



st.title("💻 Laptop Recommendation System")
st.write("Find laptops similar to your needs using AI 🤖")

query = st.text_input(
    "Enter laptop details (brand / specs)",
    placeholder="e.g. macbook i5 retina 8gb ssd"
)

if st.button("Recommend"):
    if query.strip() == "":
        st.warning("Please enter something!")
    else:
        results = recommend(query)

        st.subheader("🔍 Recommended Laptops")
        for i in results:
            st.write((laptop['Company'][i]))
            st.write((laptop['Product'][i]))
            st.write((laptop['Cpu'][i]))
            st.write((f'{laptop['Ram'][i]} and {laptop['Memory'][i]}'))
            st.write(("----------------------------------------"))


# ---------------- Sticky Footer ---------------- #
footer = """
<style>
/* Sticky footer */
.footer {
    position: fixed;
    left: 0;
    bottom: 0;
    width: 100%;
    background-color: #f1f1f1;
    color: #555;
    text-align: center;
    padding: 10px 0;
    font-size: 14px;
    box-shadow: 0 -1px 5px rgba(0,0,0,0.1);
    z-index: 100;
}
a {
    color: #FF4B4B;
    text-decoration: none;
    font-weight: bold;
}
a:hover {
    text-decoration: underline;
}
</style>

<div class="footer">
    Developed by <a href="https://github.com/deepesh-45" target="_blank">Deepesh Patel</a> | 
    Dataset from <a href="https://www.kaggle.com/" target="_blank">Kaggle</a> | 
    Made with ❤️ using Streamlit
</div>
"""

st.markdown(footer, unsafe_allow_html=True)