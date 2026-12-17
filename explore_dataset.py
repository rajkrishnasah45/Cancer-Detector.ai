import pandas as pd

# Load dataset
df = pd.read_csv("dataset/breast_cancer.csv")

# Display dataset information
print("\n===== DATASET INFORMATION =====")
print(df.info())

# Check missing values
print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

# Check diagnosis distribution
print("\n===== DIAGNOSIS DISTRIBUTION =====")
print(df["diagnosis"].value_counts())

# Statistical information
print("\n===== STATISTICAL SUMMARY =====")
print(df.describe())

# Check duplicate records
print("\n===== DUPLICATE RECORDS =====")
print(df.duplicated().sum())