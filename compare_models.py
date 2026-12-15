
import pandas as pd

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression

# Load incident dataset
data = pd.read_csv("data/incidents.csv")

X = data["description"]
y = data["severity"]

# Define cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Define machine-learning algorithms
models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000)
}

print("SYNVORA MODEL COMPARISON")
print("------------------------")

# Train and evaluate each model
for name, classifier in models.items():

    model = Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("classifier", classifier)
    ])

    scores = cross_val_score(
        model,
        X,
        y,
        cv=cv,
        scoring="accuracy"
    )

    print("\nModel:", name)
    print("Fold Accuracies:", scores)
    print("Average Accuracy:", round(scores.mean() * 100, 2), "%")
    print("Standard Deviation:", round(scores.std() * 100, 2), "%")

print("\nModel comparison completed!")
