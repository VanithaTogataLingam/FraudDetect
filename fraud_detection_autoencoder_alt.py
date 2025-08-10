
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sb

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import classification_report, confusion_matrix
from pyod.models.auto_encoder import AutoEncoder

#Loading the credit card transactions dataset
data = pd.read_csv("D:\downloads\creditcard.csv")

#Separating features and target label
features = data.drop(columns=["Class"])
labels = data["Class"]

#Using RobustScaler to normalize data (less sensitive to outliers)
scaler = RobustScaler()
scaled_features = scaler.fit_transform(features)

#Splitting the dataset into training and testing sets (70% train, 30% test)
X_train, X_test, y_train, y_test = train_test_split(
    scaled_features, labels, test_size=0.3, random_state=101, stratify=labels
)

#Initializing the AutoEncoder with default settings
model = AutoEncoder()
model.fit(X_train)

#Predicting anomalies on the test set
anomaly_scores = model.decision_function(X_test)  # reconstruction errors
predictions = model.predict(X_test)  # 1 = fraud, 0 = normal

#Printing performance metrics
print("Confusion Matrix")
print(confusion_matrix(y_test, predictions))
print("\nClassification Report")
print(classification_report(y_test, predictions))

# Visualizig the anomaly scores
sb.set(style="whitegrid")
sb.histplot(anomaly_scores, bins=60, kde=True, color='blue')
plt.title("Distribution of Reconstruction Errors")
plt.xlabel("Error Score")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()
