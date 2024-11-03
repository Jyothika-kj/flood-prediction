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
CORS(app)  # Enable CORS for all routes

# Load the trained model
model1 = load_model('./data/neuralNetwork_model.h5')
model2 = joblib.load('./data/linear_regression_model.pkl')
model3 = joblib.load('./data/randomForest_regression_model.pkl')
model4 = joblib.load('./data/svr_model.pkl')
model5 = joblib.load('./data/gradientBoosting_regression_model.pkl')

# Define MinMaxScaler with the range used during training
scaler = MinMaxScaler(feature_range=(0, 1))
dummy_data = np.array([[0] * 20, [1] * 20])
scaler.fit(dummy_data)

@app.route('/submit', methods=['POST'])
def submit():
    data = request.json
    values_array = list(data.values())  # Store the values of data in an array
    features = []
    for i in values_array:
        features.append(float(i))
    

    # Scale input data
    input_array = np.array(features).reshape(1, -1)
    scaled_input = scaler.transform(input_array)
    
    # Make a prediction
    prediction1 = model1.predict(scaled_input).flatten()[0]
    prediction2 = model2.predict(input_array).flatten()[0].clip(0,1)
    prediction3 = model3.predict(input_array).flatten()[0].clip(0,1)
    prediction4 = model4.predict(input_array).flatten()[0].clip(0,1)
    prediction5 = model5.predict(input_array).flatten()[0].clip(0,1)
    print("Flood probability =", (prediction1 * 100))
    
    # Generate bar chart
    labels = ['NN', 'LR','RFR','SVR','GBR']
    values = [prediction1 , prediction2 , prediction3 , prediction4 , prediction5]
    colors = ['gold', 'lightcoral','gold' , 'lightcoral','gold']
    explode = (0.1, 0)  # explode the 1st slice

    plt.figure(figsize=(6, 6))
    plt.bar(labels, values, color=colors)
    plt.ylabel('Probability')
    plt.title('Flood Probability Prediction')
    plt.ylim(0, 1)  # Set y-axis range from 0 to 1
    

    # Save it to a BytesIO object
    img = io.BytesIO()
    plt.savefig(img, format='png')
    img.seek(0)
    plt.close()

    # Encode to base64
    bar_base64 = base64.b64encode(img.getvalue()).decode('utf8')
    
    return jsonify({"message": "Data received successfully", "data": data, "flood_probability": prediction1 * 100, "bar_graph": bar_base64})

if __name__ == '__main__':
    app.run(debug=True)
