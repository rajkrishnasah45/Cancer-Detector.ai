import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# STEP 1: Load dataset
df = pd.read_csv("dataset/breast_cancer.csv")

# STEP 2: Separate features and target
X = df.drop("diagnosis", axis=1)
y = df["diagnosis"]

# STEP 3: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# STEP 4: Scale features
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# STEP 5: Initialize models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),
    "SVM": SVC(probability=True, random_state=42)
}

# STEP 6: Train and evaluate models
for name, model in models.items():

    print("\n================================")
    print("MODEL:", name)
    print("================================")

    # Train
    model.fit(X_train, y_train)

    # Predict
    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 0]

    # Evaluate
    accuracy = accuracy_score(y_test, predictions)

    auc = roc_auc_score(
        (y_test == 0).astype(int),
        probabilities
    )

    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Malignant-class ROC-AUC:", round(auc, 4))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        target_names=["Malignant", "Benign"],
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))
