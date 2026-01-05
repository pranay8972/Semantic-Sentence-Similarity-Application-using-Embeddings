import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

df=pd.read_csv(r"C:\Users\Rao\OneDrive\Desktop\EMBEDDINGS\sentences.csv")
sentences= df["sentence"].tolist()
labels=df['label'].tolist()

model=SentenceTransformer('all-MiniLM-L6-v2')
sentence_embeddings=model.encode(sentences)
top_k = 3
correct=0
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
        correct += 1

top_k_accuracy = correct / len(sentences)
print(f"Top-{top_k} Accuracy: {top_k_accuracy * 100:.2f}%")
    