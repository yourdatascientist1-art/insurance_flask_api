from flask import Flask, request, jsonify
import joblib
import numpy as np

# Create a Flask app
app = Flask(__name__)

# Load the pre-trained ML model
model = joblib.load('insurance_joblib')
poly_obj = joblib.load("poly_obj")

@app.route('/', methods=['POST'])
def predict():
    if request.method == 'POST':
        # Get form data
        data = request.get_json()
        age = int(data['age'])
        bmi = float(data['bmi'])
        num_children = int(data['num_children'])
        smoking = int(data['smoking'])  # Assuming smoking is 0 (No) or 1 (Yes)

        # Prepare the data for the model (ensure it matches model's expected input)
        input_data = [[age, bmi, num_children, smoking]]
        poly_data = poly_obj.transform(input_data)

        # Make prediction
        prediction = np.exp(model.predict(poly_data))[0]

        return jsonify(prediction)

if __name__ == '__main__':
    app.run(debug=True)
