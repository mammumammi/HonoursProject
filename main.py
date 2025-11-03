import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import MultinomialNB

df = pd.read_csv("clean_jobs.csv")

X_text = df["Key Skills"]
Y_text = df["Job Title"]

vectorizer = CountVectorizer()

X =vectorizer.fit_transform(X_text)

label_encoder = LabelEncoder()
y = label_encoder.fit_transform(Y_text)

model = MultinomialNB()
model.fit(X,y)

user_input = ['Solidity']
X_test = vectorizer.transform(user_input)
probabilities = model.predict_proba(X_test)[0]
top3_indices = np.argsort(probabilities)[-3:][::-1]

top3_jobs = label_encoder.inverse_transform(top3_indices)

print("Top 3 predicted Job Roles:")
for i,job in enumerate(top3_jobs,1):
    print(f"{i}.{job}")