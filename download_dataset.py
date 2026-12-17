from sklearn.datasets import load_breast_cancer
import pandas as pd

# Load breast cancer dataset
data = load_breast_cancer()

# Convert dataset into DataFrame
df = pd.DataFrame(data.data, columns=data.feature_names)

# Add diagnosis column
df["diagnosis"] = data.target

# Save dataset
df.to_csv("dataset/breast_cancer.csv", index=False)

print("Dataset downloaded successfully!")
print(df.head())

print("\nDataset shape:", df.shape)