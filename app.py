from flask import Flask, request, jsonify
import pickle

app = Flask(__name__)

model = pickle.load(open("model.pkl","rb"))

@app.route("/predict", methods=["POST"])
def predict():
    area = request.json["area"]
    prediction = model.predict([[area]])
    return jsonify({"predicted_price": float(prediction[0])})

app.run(host="0.0.0.0", port=5000)