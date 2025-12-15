from flask import Flask, request, jsonify, render_template
from xgboost import XGBClassifier
import pickle

app = Flask(__name__)

# Load model and files
model = XGBClassifier()
model.load_model("model_xgb.json")

with open("countvectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        text = request.json["text"]

        # Vectorize -> Dense -> Scale
        vect_text = vectorizer.transform([text]).toarray()
        scaled_text = scaler.transform(vect_text)

        pred = model.predict(scaled_text)[0]

        if pred == 1:
            prediction = "Your mood is good 🙂"
        else:
            prediction = "Your mood is bad 😞"

        return jsonify({"prediction": prediction})

    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)
