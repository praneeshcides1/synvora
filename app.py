
from flask import Flask, render_template, jsonify, request
import psutil
import sqlite3
import joblib
import os
from dotenv import load_dotenv
load_dotenv(os.path.join(os.getcwd(), ".env"), override=True)

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SYNVORA_SECRET_KEY")
if not app.config["SECRET_KEY"]:
    raise RuntimeError("SYNVORA_SECRET_KEY is required")
model_path = os.path.join("data", "synvora_model.pkl")

ml_model = joblib.load(model_path)
def detect_incident_category(description):

    text = description.lower()

    if any(word in text for word in ["cpu", "memory", "performance", "slow"]):
        return "Performance"

    elif any(word in text for word in ["database", "sql", "query"]):
        return "Database"

    elif any(word in text for word in ["network", "latency", "connection"]):
        return "Network"

    elif any(word in text for word in ["login", "authentication", "password"]):
        return "Authentication"

    else:
        return "General"

def analyze_incident(description):
    # Predict the incident risk
    risk_level = ml_model.predict([description])[0]

    # Access the trained model components
    vectorizer = ml_model.named_steps["vectorizer"]
    classifier = ml_model.named_steps["classifier"]

    # Convert the incident description into numerical features
    incident_vector = vectorizer.transform([description])

    # Find the predicted class
    class_index = list(classifier.classes_).index(risk_level)

    # Calculate each word's contribution to the prediction
    contributions = incident_vector.toarray()[0] * classifier.feature_log_prob_[class_index]
    

    # Get the most influential positive features
    feature_names = vectorizer.get_feature_names_out()

    important_indices = contributions.argsort()[::-1]

    key_factors = [
        feature_names[i]
        for i in important_indices
        if contributions[i] != 0
    ][:5]

  
      # Generate explanation and recommendation
    if risk_level == "High":
        reason = (
            "The incident was classified as High Risk because the model "
            "identified several important indicators in the description: "
            + ", ".join(key_factors[:3])
            + ". These indicators are associated with high-risk incidents "
            "in the training data."
        )

        recommendation = (
            "Investigate system resource usage, review application logs, "
            "and check affected services."
        )

    elif risk_level == "Medium":
        reason = "The model identified text features associated with medium-risk incidents."
        recommendation = "Review application logs and investigate the reported issue."

    else:
        reason = "The model identified text features associated with low-risk incidents."
        recommendation = "Continue routine system monitoring."

    category = detect_incident_category(description)

    return {
        "risk_level": risk_level,
        "reason": reason,
        "recommendation": recommendation,
        "key_factors": key_factors,
        "category": category
    }
def init_db():
    connection = sqlite3.connect("data/synvora.db")

    connection.execute("""
        CREATE TABLE IF NOT EXISTS incidents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            incident_type TEXT NOT NULL,
            severity TEXT NOT NULL,
            description TEXT NOT NULL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            status TEXT DEFAULT 'Open'
        )
    """)

    connection.commit()
    connection.close()

def save_incident(incident_type, severity, description):
    connection = sqlite3.connect("data/synvora.db")

    try:
        existing_incident = connection.execute(
            """
            SELECT id FROM incidents
            WHERE incident_type = ? AND status = 'Open'
            """,
            (incident_type,)
        ).fetchone()

        if existing_incident:
            return False

        connection.execute(
            """
            INSERT INTO incidents (incident_type, severity, description)
            VALUES (?, ?, ?)
            """,
            (incident_type, severity, description)
        )

        connection.commit()
        return True

    finally:
        connection.close()
@app.route("/")
def home():
    return render_template("index.html")
@app.route("/api/system-stats")
def system_stats():
    cpu = psutil.cpu_percent(interval=1)
    memory = psutil.virtual_memory()

    return jsonify({
        "cpu": cpu,
        "memory": memory.percent,
        "status": "Healthy",
        "services_monitored": 2
    })

@app.route("/api/save-incident", methods=["POST"])
def save_incident_api():
    data = request.get_json(silent=True) or {}

    incident_type = data.get("incident_type", "").strip()
    severity = data.get("severity", "").strip()
    description = data.get("description", "").strip()

    if not incident_type or not severity or not description:
        return jsonify({
            "error": "All incident fields are required"
        }), 400

    if severity not in ["High", "Medium", "Low"]:
        return jsonify({
            "error": "Invalid severity level"
        }), 400

    incident_created = save_incident(
        incident_type,
        severity,
        description
    )

    if incident_created:
        return jsonify({
            "message": "Incident saved successfully",
            "created": True
        })

    return jsonify({
        "message": "An open incident of this type already exists",
        "created": False
    })
@app.route("/api/analyze-incident", methods=["POST"])
def analyze_incident_api():
    data = request.get_json()

    description = data.get("description", "")

    if not description.strip():
        return jsonify({"error": "Description is required"}), 400

    result = analyze_incident(description)
    save_incident(
    result["category"],
    result["risk_level"],
    description
)

    return jsonify(result)
@app.route("/api/incidents")
def get_incidents():
    connection = sqlite3.connect("data/synvora.db")
    connection.row_factory = sqlite3.Row

    incidents = connection.execute(
        "SELECT * FROM incidents ORDER BY id DESC"
    ).fetchall()

    connection.close()

    return jsonify([dict(incident) for incident in incidents])
@app.route("/api/resolve-incident/<int:incident_id>", methods=["POST"])
def resolve_incident(incident_id):
    connection = sqlite3.connect("data/synvora.db")

    cursor = connection.execute(
        """
        UPDATE incidents
        SET status = 'Resolved'
        WHERE id = ? AND status = 'Open'
        """,
        (incident_id,)
    )

    connection.commit()

    if cursor.rowcount == 0:
        connection.close()
        return jsonify({
            "message": "Incident is already resolved or does not exist",
            "success": False
        }), 400

    connection.close()

    return jsonify({
        "message": "Incident resolved successfully",
        "success": True
    })

if __name__ == "__main__":
    init_db()
    app.run(debug=False)