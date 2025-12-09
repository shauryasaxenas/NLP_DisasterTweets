from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load model + TF-IDF vectorizer
vectorizer = joblib.load("tfidf_vectorizer.pkl")
model = joblib.load("logreg_model.pkl")

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None

    if request.method == "POST":
        tweet = request.form["tweet"]

        # Transform using TF-IDF
        X = vectorizer.transform([tweet])

        # Predict
        pred = model.predict(X)[0]
        prediction = "Disaster" if pred == 1 else "Not Disaster"

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
