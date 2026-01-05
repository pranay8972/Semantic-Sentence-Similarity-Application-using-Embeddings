import pandas as pd

df=pd.read_csv(r"C:\Users\Rao\OneDrive\Desktop\EMBEDDINGS\sentences.csv")

print(df)

sentences=df["sentence"].tolist()
labels=df["label"].tolist()

print("sentences:", sentences)
print("labels:", labels)