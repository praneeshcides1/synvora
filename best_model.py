import pandas as pd
import joblib

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression


# Load dataset
data = pd.read_csv("data/incidents.csv")

X = data["description"]
y = data["severity"]


# Define candidate models
models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000)
}


# Configure cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


results = {}

print("SYNVORA AUTOMATIC MODEL SELECTION")
print("----------------------------------")


# Compare candidate models
for name, classifier in models.items():

    pipeline = Pipeline([
        ("vectorizer", TfidfVectorizer(stop_words="english")),
        ("classifier", classifier)
    ])

    scores = cross_val_score(
        pipeline,
        X,
        y,
        cv=cv,
        scoring="accuracy"
    )

    average = scores.mean()

    results[name] = average

    print("\nModel:", name)
    print("Average Accuracy:", round(average * 100, 2), "%")


# Select the candidate with the highest average score
best_name = max(results, key=results.get)

print("\nSelected Model:", best_name)


# Train the selected model on the complete dataset
best_model = Pipeline([
    ("vectorizer", TfidfVectorizer(stop_words="english")),
    ("classifier", models[best_name])
])

best_model.fit(X, y)


# Save the selected model
joblib.dump(best_model, "data/synvora_model.pkl")

print("\nSelected model trained successfully!")
print("Model saved to data/synvora_model.pkl")