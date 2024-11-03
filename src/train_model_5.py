import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import entropy
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# Load the dataset
data = pd.read_csv('data/data1.csv')  

data.drop_duplicates(inplace=True)
features = data.drop(['id', 'FloodProbability'], axis=1)
target = data['FloodProbability']

# Scale features in the range 0 to 1
scaler = MinMaxScaler(feature_range=(0,1))
scaled_features = scaler.fit_transform(features)
features_scaled = pd.DataFrame(scaled_features, columns=features.columns)
target = target.clip(0, 1)

# Split the data into training, validation, and test sets
X_train, X_temp, y_train, y_temp = train_test_split(features_scaled, target, train_size=0.7, random_state=42)
X_test, X_val, y_test, y_val = train_test_split(X_temp, y_temp, train_size=0.5, random_state=42)

#define model gradientBoosting
model = GradientBoostingRegressor()
model.fit(X_train, y_train)


# Save the model
joblib.dump(model, 'data/gradientBoosting_regression_model.pkl')






