import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# Load dataset
df = pd.read_csv("dataset/breast_cancer.csv")

# Separate features and target
X = df.drop("diagnosis", axis=1)
y = df["diagnosis"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Scale features
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

# Train Logistic Regression
model = LogisticRegression(max_iter=1000)

model.fit(X_train_scaled, y_train)

# Save model and scaler
joblib.dump(model, "model/breast_cancer_model.pkl")

joblib.dump(scaler, "model/scaler.pkl")

# Save feature names
joblib.dump(list(X.columns), "model/features.pkl")

print("Model saved successfully!")
print("Scaler saved successfully!")
print("Feature names saved successfully!")
