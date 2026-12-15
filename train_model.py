
import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

# STEP 1: Load our incident dataset
data = pd.read_csv("data/incidents.csv")

# STEP 2: Separate incident descriptions and severity
X = data["description"]
y = data["severity"]

# STEP 3: Create the machine-learning pipeline
model = Pipeline([
    ("vectorizer", TfidfVectorizer()),
    ("classifier", MultinomialNB())
])

# STEP 4: Train the model
model.fit(X, y)

# STEP 5: Test the model with a new incident
test_incident = [
    "CPU usage is extremely high"
]

prediction = model.predict(test_incident)

print("SYNVORA Machine Learning Model")
print("Predicted Risk Level:", prediction[0])

# STEP 6: Save the trained model
joblib.dump(model, "data/synvora_model.pkl")

print("Model trained and saved successfully!")
