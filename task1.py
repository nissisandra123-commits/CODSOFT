import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv(
    r"C:\Users\DELL\OneDrive\Desktop\codsoft\Genre Classification Dataset\train_data.txt",
    sep=" ::: ",
    engine="python",
    names=["ID", "Title", "Genre", "Description"]
)

df["Description"] = df["Description"].fillna("")
df["Genre"] = df["Genre"].fillna("Unknown")

X = df["Description"]
y = df["Genre"]

label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
tfidf = TfidfVectorizer(stop_words="english", max_features=10000, ngram_range=(1,2))

X_train = tfidf.fit_transform(X_train)
X_test = tfidf.transform(X_test)
from sklearn.linear_model import LogisticRegression
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, zero_division=0))

sample = ["A young hero fights villains and saves the world"]
sample_vec = tfidf.transform(sample)
pred = model.predict(sample_vec)

print("\nPredicted Genre:", label_encoder.inverse_transform(pred)[0])