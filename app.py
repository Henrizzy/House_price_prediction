from flask import Flask, render_template, redirect, request, jsonify
import joblib
import numpy as np
app = Flask(__name__)
model = joblib.load("house_price_model.pkl")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=['POST', 'GET'])
def predictPrice():  
    if request.method == 'POST':
        area_sqft = float(request.form.get('area'))
        num_bedrooms = float(request.form.get('bedrooms'))
        num_bathrooms = float(request.form.get('bathrooms'))
        age = float(request.form.get('age'))

        test_data = np.array([area_sqft, num_bedrooms, num_bathrooms, age]).reshape(-1, 4)
        prediction = model.predict(test_data)
        return jsonify({"prediction": round(float(prediction[0]), 2)})
    
    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=True)