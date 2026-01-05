import streamlit as st
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Sentence Similarity App", layout="wide")

st.title("Sentence Similarity Application")
st.write("This application allows you to find similar sentences and evaluate model performance using pre-trained sentence embeddings.")
@st.cache_data
def load_data():
    df = pd.read_csv(r"C:\Users\Rao\OneDrive\Desktop\EMBEDDINGS\sentences.csv")
    return df

df=load_data()
sentences = df["sentence"].tolist()
labels = df["label"].tolist()
@st.cache_resource
def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')
    

model=load_model()

sentence_embeddings = model.encode(sentences)

st.subheader("Find Similar Sentences")
user_query = st.text_input("Enter your query sentence:")

if user_query:
    query_embedding = model.encode([user_query])
    similarities = cosine_similarity(query_embedding, sentence_embeddings)[0]

    best_index = np.argmax(similarities)
    st.subheader("Results")

    st.write("**Query:**", user_query)
    st.write("**Most similar sentence:**", sentences[best_index])
    st.write("**Predicted label:**", labels[best_index])
    st.write("**Similarity score:**", similarities[best_index])

    st.markdown("---")
    st.subheader("Evaluate Model Performance")
    st.write("Calculating Top-K Accuracy...")
    correct_top3 = 0

    top_k = 3
    for i in range(len(sentences)): 
        query_embedding = model.encode([sentences[i]])
        similarities = cosine_similarity(query_embedding, sentence_embeddings)[0]

        # Remove self-match
        similarities[i] = -1

        # Get top K indices
        top_k_indices = np.argsort(similarities)[-top_k:]

        # Check if correct label exists in top K
        top_k_labels = [labels[idx] for idx in top_k_indices]

        if labels[i] in top_k_labels:
            correct_top3 += 1
    top_k_accuracy = correct_top3 / len(sentences)
    st.write(f"**Top-{top_k} Accuracy:** {top_k_accuracy *  100:.2f}%")
   
  