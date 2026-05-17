from flask import Flask, render_template, request, jsonify
import pickle

app = Flask(__name__)

model = pickle.load(open("model/spam_model.pkl", "rb"))
vectorizer = pickle.load(open("model/vectorizer.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    message = request.form["message"]

    spam_keywords = [
        "free", "win", "winner", "cash", "prize",
        "click", "offer", "urgent", "lottery",
        "reward", "iphone", "money", "link"
    ]

    lower_msg = message.lower()

    # RULE-BASED CHECK
    if any(word in lower_msg for word in spam_keywords):
        result = "🚨 Spam Message"

    else:
        data = vectorizer.transform([message])
        prediction = model.predict(data)[0]

        result = "🚨 Spam Message" if prediction == 1 else "✅ Not Spam"

    return jsonify({"result": result})

import os

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)