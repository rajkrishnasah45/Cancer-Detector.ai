import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Step 1: Load dataset
df = pd.read_csv("dataset/breast_cancer.csv")

# Step 2: Separate features and target
X = df.drop("diagnosis", axis=1)
y = df["diagnosis"]

# Step 3: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Step 4: Feature scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Step 5: Display results
print("Preprocessing completed successfully!")

print("\nTraining samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

print("\nTraining features:", X_train.shape[1])
print("Testing features:", X_test.shape[1])

print("\nTraining labels:", y_train.shape)
print("Testing labels:", y_test.shape)

print("\nAll data is ready for model training!")
