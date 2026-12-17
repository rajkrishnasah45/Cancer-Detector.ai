# 🎗️ BreastCare AI
### Machine Learning Research & Classification Platform

BreastCare AI is an educational Machine Learning project that demonstrates how classification algorithms can analyze numerical patterns in breast cancer diagnostic datasets.

The project combines Python, Scikit-learn and Streamlit to create an interactive research dashboard for dataset exploration, model evaluation and experimental classification.

> **Disclaimer:** This project is an educational prototype, not a clinically validated medical system. It must not be used for diagnosis, screening or treatment decisions.

## 🚀 Features

- Interactive Streamlit dashboard.
- Dataset exploration and visualization.
- Data preprocessing and feature scaling.
- Three Machine Learning algorithms.
- Model comparison and evaluation.
- Confusion matrix visualization.
- Stratified 5-fold cross-validation.
- ROC curve comparison.
- Interactive sample classification.
- Downloadable evaluation reports.

## 🧠 Machine Learning Algorithms

1. Logistic Regression
2. Random Forest Classifier
3. Support Vector Machine (SVM)

## 📊 Dataset

**Wisconsin Breast Cancer Diagnostic Dataset**

| Property | Value |
|---|---:|
| Total samples | 569 |
| Input features | 30 |
| Total columns | 31 |
| Benign samples | 357 |
| Malignant samples | 212 |

The dataset contains numerical features derived from diagnostic measurements.

It does not contain mammography images.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Dataset manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning |
| Matplotlib | Data visualization |
| Streamlit | Interactive web application |
| Joblib | Saving and loading trained models |

## 📁 Project Structure

```text
breast-cancer-app/
│
├── dataset/
│   └── breast_cancer.csv
│
├── model/
│   ├── breast_cancer_model.pkl
│   ├── scaler.pkl
│   └── features.pkl
│
├── app.py
├── download_dataset.py
├── explore_dataset.py
├── preprocess.py
├── train.py
├── save_model.py
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Open the project folder

```bash
cd breast-cancer-app
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Generate the dataset

```bash
python download_dataset.py
```

### 7. Train and save the model

```bash
python train.py
python save_model.py
```

### 8. Launch the application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## 🔬 Model Evaluation

The project evaluates its algorithms using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix
- Stratified 5-Fold Cross-Validation

The initial Logistic Regression experiment achieved 98.25% accuracy on a single 80/20 train-test split.

This is an experimental result, not a measure of clinical accuracy or real-world diagnostic performance.

## 🔄 Project Workflow

1. Dataset loading.
2. Dataset exploration.
3. Data preprocessing.
4. Training and testing.
5. Model comparison.
6. Model evaluation.
7. Model serialization.
8. Streamlit dashboard development.

## ⚠️ Limitations

- The project uses a relatively small educational dataset.
- It uses numerical diagnostic features rather than medical images.
- The models have not undergone independent clinical validation.
- Cross-validation results do not establish clinical safety.
- Predictions are experimental and must not guide healthcare decisions.

## 🔮 Future Improvements

- More comprehensive model validation.
- Explainable AI using SHAP.
- Improved interactive visualizations.
- Model monitoring and experiment tracking.
- Additional research datasets.
- Improved accessibility and dashboard design.

## 👨‍💻 Project Purpose

This project was developed as a learning experience in Python programming, Machine Learning, data science and interactive application development.

**BreastCare AI – Exploring Machine Learning in Medical Research.**