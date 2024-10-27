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

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Load the trained model
model = load_model('./data/trained_model.h5')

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
    print(features)  # Log or process the values array as needed

    # Scale input data
    input_array = np.array(features).reshape(1, -1)
    scaled_input = scaler.transform(input_array)
    
    # Make a prediction
    prediction = model.predict(scaled_input).flatten()[0]
    print("Flood probability =", (prediction * 100))
    
    # Generate pie chart
    labels = ['Flood Probability', 'Not Flood Probability']
    sizes = [prediction * 100, 100 - (prediction * 100)]
    colors = ['gold', 'lightcoral']
    explode = (0.1, 0)  # explode the 1st slice

    plt.figure(figsize=(6, 6))
    plt.pie(sizes, explode=explode, labels=labels, colors=colors,
            autopct='%1.1f%%', shadow=True, startangle=140)
    plt.axis('equal')  # Equal aspect ratio ensures that pie chart is circular.

    # Save it to a BytesIO object
    img = io.BytesIO()
    plt.savefig(img, format='png')
    img.seek(0)
    plt.close()

    # Encode to base64
    pie_chart_base64 = base64.b64encode(img.getvalue()).decode('utf8')
    
    return jsonify({"message": "Data received successfully", "data": data, "flood_probability": prediction * 100, "pie_chart": pie_chart_base64})

if __name__ == '__main__':
    app.run(debug=True)
