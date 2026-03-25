from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:
        tenure = float(request.form["tenure"])
        monthly = float(request.form["monthly"])
        total = float(request.form["total"])

        data = np.array([[tenure, monthly, total]])

        data = scaler.transform(data)

        pred = model.predict(data)[0]

        if pred == 1:
            result = "Customer will Churn"
        else:
            result = "Customer will Stay"

    except:
        result = "Error in input"

    return render_template("index.html", prediction=result)


if __name__ == "__main__":
    app.run(debug=True)