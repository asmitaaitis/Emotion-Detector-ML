# Emotion Detection using Real Dataset (Train File)

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load dataset (train file)
data = pd.read_csv("train.txt", sep=';', names=['text', 'emotion'])

# Features and labels
X = data['text']
y = data['emotion']

# Split (we'll ignore val/test for simplicity)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# TF-IDF vectorization
vectorizer = TfidfVectorizer()
X_train_transformed = vectorizer.fit_transform(X_train)
X_test_transformed = vectorizer.transform(X_test)

# Model
model = LogisticRegression(max_iter=200)
model.fit(X_train_transformed, y_train)

# Accuracy
y_pred = model.predict(X_test_transformed)
print("\nModel Accuracy:", accuracy_score(y_test, y_pred))

# ----------- User Input -----------

print("\nEnter text to detect emotion (type 'exit' to stop):")

while True:
    user_input = input("\nText: ")

    if user_input.lower() == 'exit':
        print("Exiting...")
        break

    user_transformed = vectorizer.transform([user_input])
    prediction = model.predict(user_transformed)

    print(f"🎭 Detected Emotion: {prediction[0]}")