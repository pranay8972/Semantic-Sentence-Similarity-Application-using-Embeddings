import pandas as pd
from sentence_transformers import SentenceTransformer


df=pd.read_csv(r"C:\Users\Rao\OneDrive\Desktop\EMBEDDINGS\sentences.csv")
sentences=df["sentence"].tolist()

model=SentenceTransformer('all-MiniLM-L6-v2')

embeddings=model.encode(sentences)

print("Number of sentences:", len(sentences))
print("Embeddings shape:", embeddings.shape)

