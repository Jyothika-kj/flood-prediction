import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from sklearn.preprocessing import MinMaxScaler

# Load the dataset
data = pd.read_csv('data/data1.csv')  # Adjust the path if needed

data.drop_duplicates(inplace=True)
#print(f"number of rows after removing duplicates: {data.shape[0]}")
# Assuming 'id' is the column name for the unique identifier and 'flood_probability' is the target
features = data.drop(['id', 'FloodProbability'], axis=1)
target = data['FloodProbability']
#print(features.columns.tolist())
# Scale features in the range 0 to 1
scaler = MinMaxScaler(feature_range=(0,1))
scaled_features = scaler.fit_transform(features)
features_scaled = pd.DataFrame(scaled_features, columns=features.columns)
features_scaled.to_csv('data/data2.csv', index=False)
target = target.clip(0, 1)

# Split the data into training, validation, and test sets
X_train, X_temp, y_train, y_temp = train_test_split(features_scaled, target, train_size=0.7, random_state=42)
X_test, X_val, y_test, y_val = train_test_split(X_temp, y_temp, train_size=0.5, random_state=42)

# Define the neural network model
model = Sequential()
model.add(Dense(64, input_dim=X_train.shape[1], activation='relu'))  # Hidden layer 1
model.add(Dense(32, activation='relu'))  # Hidden layer 2
model.add(Dense(1, activation='sigmoid'))  # Output layer

# Compile the model
model.compile(optimizer='adam', loss='mean_squared_error', metrics=['mae'])

# Train the model
history = model.fit(X_train, y_train, epochs=100, batch_size=32, validation_data=(X_val, y_val), verbose=1)

# Save the model
model.save('data/trained_model.h5')
