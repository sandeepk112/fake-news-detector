import pandas as pd
import re
from flask import Flask, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Load data
data = pd.read_csv("fake.csv")
data.columns = data.columns.str.strip()

# Convert label
data["label"] = data["label"].map({"fake": 0, "real": 1})

# Clean text
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\W', ' ', text)
    return text

data["text"] = data["text"].apply(clean_text)

x = data["text"]
y = data["label"]

# Vectorize
vectorizer = TfidfVectorizer()
xv = vectorizer.fit_transform(x)

# Train model
model = LogisticRegression(class_weight='balanced')
model.fit(xv, y)

# Flask app
app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        news = request.form["news"]
        news = clean_text(news)
        vector = vectorizer.transform([news])
        result = model.predict(vector)

        if result[0] == 0:
            output = "Fake News ❌"
        else:
            output = "Real News ✅"

        return render_template("index.html", result=output)

    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)