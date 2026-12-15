
import pandas as pd

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

# Load incident dataset
data = pd.read_csv("data/incidents.csv")

X = data["description"]
y = data["severity"]

# Create the machine-learning pipeline
model = Pipeline([
    ("vectorizer", TfidfVectorizer()),
    ("classifier", MultinomialNB())
])

# Create 5-fold stratified cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Evaluate the model
scores = cross_val_score(
    model,
    X,
    y,
    cv=cv,
    scoring="accuracy"
)

# Display results
print("SYNVORA CROSS-VALIDATION RESULTS")
print("--------------------------------")

for i, score in enumerate(scores, start=1):
    print(f"Fold {i} Accuracy: {score * 100:.2f}%")

print("--------------------------------")
print("Average Accuracy:", round(scores.mean() * 100, 2), "%")
print("Standard Deviation:", round(scores.std() * 100, 2), "%")
