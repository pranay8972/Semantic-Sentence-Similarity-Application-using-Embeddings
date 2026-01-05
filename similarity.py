import pandas as pd 
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

df=pd.read_csv(r"C:\Users\Rao\OneDrive\Desktop\EMBEDDINGS\sentences.csv")
sentences= df["sentence"].tolist()
labels=df['label'].tolist()

model=SentenceTransformer('all-MiniLM-L6-v2')
sentence_embeddings=model.encode(sentences)

query= "How can I start learning machine learning?"

query_embedding=model.encode([query])
similarities=cosine_similarity(query_embedding, sentence_embeddings)[0]

best_index = np.argmax(similarities)

print("Query:", query)
print("Most similar sentence:", sentences[best_index])
print("predicted label:", labels[best_index])
print("Similarity score:", similarities[best_index])