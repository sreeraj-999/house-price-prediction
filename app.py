
from flask import Flask, render_template, request
import pandas as pd
import joblib
import os

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "best_model.pkl"
)

model = joblib.load(MODEL_PATH)


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():

    try:

        house_data = {

            'area': float(request.form['area']),

            'bedrooms': int(request.form['bedrooms']),

            'bathrooms': int(request.form['bathrooms']),

            'stories': int(request.form['stories']),

            'mainroad': request.form['mainroad'],

            'guestroom': request.form['guestroom'],

            'basement': request.form['basement'],

            'hotwaterheating': request.form['hotwaterheating'],

            'airconditioning': request.form['airconditioning'],

            'parking': int(request.form['parking']),

            'prefarea': request.form['prefarea'],

            'furnishingstatus': request.form['furnishingstatus']

        }

        # Validate positive numerical values
        for feature in [
            'area', 'bedrooms', 'bathrooms',
            'stories', 'parking'
        ]:

            if house_data[feature] < 0:
                raise ValueError("Values cannot be negative")

        if house_data['area'] <= 0:
            raise ValueError("Area must be greater than zero")

        # Convert input into DataFrame
        input_data = pd.DataFrame([house_data])

        # Predict price
        prediction = model.predict(input_data)[0]

        return render_template(
            'result.html',
            prediction=f"{prediction:,.2f}"
        )

    except (ValueError, KeyError):
        return "Invalid input. Please check the entered values.", 400


if __name__ == '__main__':
    app.run(debug=True)
