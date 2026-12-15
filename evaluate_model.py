
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

# Load incident dataset
data = pd.read_csv("data/incidents.csv")

# Separate descriptions and severity labels
X = data["description"]
y = data["severity"]

# Split data into training and testing portions
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create machine-learning pipeline
model = Pipeline([
    ("vectorizer", TfidfVectorizer()),
    ("classifier", MultinomialNB())
])

# Train the model
model.fit(X_train, y_train)

# Predict test incidents
predictions = model.predict(X_test)

# Predict test incidents
predictions = model.predict(X_test)

print("\nActual vs Predicted Results:")

for actual, predicted in zip(y_test, predictions):
    print("Actual:", actual, "| Predicted:", predicted)

# Calculate accuracy
accuracy = accuracy_score(y_test, predictions)

# Calculate accuracy
accuracy = accuracy_score(y_test, predictions)

print("SYNVORA MODEL EVALUATION")
print("------------------------")
print("Training examples:", len(X_train))
print("Testing examples:", len(X_test))
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))
