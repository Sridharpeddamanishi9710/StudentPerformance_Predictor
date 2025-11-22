from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# Load model & scaler
model = pickle.load(open("model/student_model.pkl", "rb"))
scaler = pickle.load(open("model/scaler.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    # Extract and convert features from form (ensure correct order!)
    features = [float(x) for x in request.form.values()]
    features = np.array(features).reshape(1, -1)
    features = scaler.transform(features)

    pred = int(model.predict(features)[0])  # Ensure int for comparison

    # Display friendly label
    result_label = "Pass 🎉" if pred == 1 else "Fail ❌"
    return render_template(
        "index.html",
        prediction_text=f"Predicted Performance: {result_label}"
    )

if __name__ == "__main__":
    app.run(debug=True)
