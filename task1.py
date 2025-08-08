# Fake News Detection in Python using Logistic Regression

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Step 1: Load the dataset
# Ensure your CSV file has two columns: 'text' and 'label' (with values FAKE or REAL)
# Sample: data.csv
# | text                                      | label |
# |-------------------------------------------|-------|
# | "The sky is blue and beautiful today."    | REAL  |
# | "Aliens have landed in Paris!"            | FAKE  |

df = pd.read_csv("data.csv")

# Step 2: Preprocess the data
df = df.dropna()
df['label'] = df['label'].map({'FAKE': 0, 'REAL': 1})  # Convert labels to 0/1

# Step 3: Split the data
X = df['text']
y = df['label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 4: Convert text to TF-IDF vectors
vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Step 5: Train a Logistic Regression model
model = LogisticRegression()
model.fit(X_train_vec, y_train)

# Step 6: Predict and evaluate
y_pred = model.predict(X_test_vec)

# Accuracy and Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Step 7: Test with custom input
def predict_news(news_text):
    news_vec = vectorizer.transform([news_text])
    prediction = model.predict(news_vec)[0]
    return "REAL" if prediction == 1 else "FAKE"

# Example usage
sample = "Government launches new policy to improve education."
print("\nSample Prediction:", predict_news(sample))
