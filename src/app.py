from flask import Flask, request, jsonify
from flask_cors import CORS
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import load_model
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Set Matplotlib to use the Agg backend
import matplotlib.pyplot as plt
import io
import base64
import joblib

app = Flask(__name__)
# CORS(app)  # Enable CORS for all routes
CORS(app, supports_credentials=True, origins=["http://localhost:3000"])


# Load the trained model
model1 = load_model('../data/neuralNetwork_model.h5')
model2 = joblib.load('../data/linear_regression_model.pkl')
model3 = joblib.load('../data/randomForest_regression_model.pkl')
model4 = joblib.load('../data/svr_model.pkl')
model5 = joblib.load('../data/gradientBoosting_regression_model.pkl')

# Define MinMaxScaler with the range used during training
scaler = MinMaxScaler(feature_range=(0, 1))
dummy_data = np.array([[0] * 20, [1] * 20])
scaler.fit(dummy_data)

@app.route('/submit', methods=['POST'])
def submit():
    if request.method == 'OPTIONS':
        # Handle CORS preflight request
        response = jsonify({'status': 'OK (preflight)'})
        response.headers.add("Access-Control-Allow-Origin", "http://localhost:3000")
        response.headers.add("Access-Control-Allow-Headers", "Content-Type")
        response.headers.add("Access-Control-Allow-Methods", "POST, OPTIONS")
        return response
    try:
        data = request.json
        print("📥 Received data:", data)

        values_array = list(data.values())
        features = [float(i) for i in values_array]

        input_array = np.array(features).reshape(1, -1)
        scaled_input = scaler.transform(input_array)

        prediction1 = model1.predict(scaled_input).flatten()[0]
        prediction2 = model2.predict(input_array).flatten()[0].clip(0,1)
        prediction3 = model3.predict(input_array).flatten()[0].clip(0,1)
        prediction4 = model4.predict(input_array).flatten()[0].clip(0,1)
        prediction5 = model5.predict(input_array).flatten()[0].clip(0,1)

        labels = ['NN', 'LR', 'RFR', 'SVR', 'GBR']
        values = [prediction1, prediction2, prediction3, prediction4, prediction5]
        colors = ['gold', 'lightcoral', 'gold', 'lightcoral', 'gold']

        plt.figure(figsize=(6, 6))
        plt.bar(labels, values, color=colors)
        plt.ylabel('Probability')
        plt.title('Flood Probability Prediction')
        plt.ylim(0, 1)

        img = io.BytesIO()
        plt.savefig(img, format='png')
        img.seek(0)
        plt.close()

        bar_base64 = base64.b64encode(img.getvalue()).decode('utf8')

        response = jsonify({
            "message": "Data received successfully",
            "data": data,
            "flood_probability": float(prediction1) * 100,
            "bar_graph": bar_base64
        })
        
        return response

    except Exception as e:
        print("❌ ERROR in /submit:", str(e))
        return jsonify({"error": str(e)}), 500

@app.after_request
def apply_cors_headers(response):
    response.headers.add("Access-Control-Allow-Origin", "http://localhost:3000")
    response.headers.add("Access-Control-Allow-Headers", "Content-Type")
    response.headers.add("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
    return response

if __name__ == '__main__':
    app.run(debug=True)
