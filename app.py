import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    classification_report
)

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="BreastCare AI",
    page_icon="🎗️",
    layout="wide"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #101827;
    color: white;
}

h1, h2, h3 {
    color: #F8FAFC;
}

[data-testid="stMetric"] {
    background-color: #1E293B;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #334155;
}

[data-testid="stSidebar"] {
    background-color: #172235;
}

.stAlert {
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD DATA AND MODEL
# ==========================================

@st.cache_resource
def load_model():
    model = joblib.load("model/breast_cancer_model.pkl")
    scaler = joblib.load("model/scaler.pkl")
    features = joblib.load("model/features.pkl")
    return model, scaler, features


@st.cache_data
def load_dataset():
    return pd.read_csv("dataset/breast_cancer.csv")


model, scaler, features = load_model()
df = load_dataset()


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🎗️ BreastCare AI")

st.sidebar.caption("ML Research & Classification Platform")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        
    "Dashboard",
    "Dataset Explorer",
    "Model Performance",
    "ML Experiment",
    "Advanced Evaluation",
    "About Project"

    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Educational ML project only. "
    "Not intended for medical diagnosis."
)


# ==========================================
# DASHBOARD
# ==========================================

if page == "Dashboard":

    st.title("🎗️ BreastCare AI")

    st.subheader("Machine Learning Research Dashboard")

    st.write(
        "Explore breast cancer diagnostic research data "
        "and understand how Machine Learning models "
        "classify numerical patterns."
    )

    st.warning(
        "This is an educational demonstration, not a "
        "clinically validated medical diagnostic system."
    )

    st.divider()

    # Dataset metrics

    total_samples = len(df)
    total_features = len(features)

    malignant_count = (df["diagnosis"] == 0).sum()
    benign_count = (df["diagnosis"] == 1).sum()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Samples", total_samples)
    col2.metric("Input Features", total_features)
    col3.metric("Malignant Records", malignant_count)
    col4.metric("Benign Records", benign_count)

    st.divider()

    st.subheader("Dataset Distribution")

    distribution = pd.DataFrame({
        "Diagnosis": ["Malignant", "Benign"],
        "Samples": [malignant_count, benign_count]
    })

    st.bar_chart(
        distribution.set_index("Diagnosis")
    )

    st.caption(
        "Counts represent the labels in the educational dataset, "
        "not population-level cancer statistics."
    )


# ==========================================
# DATASET EXPLORER
# ==========================================

elif page == "Dataset Explorer":

    st.title("📊 Dataset Explorer")

    st.write(
        "Explore the Wisconsin Breast Cancer Diagnostic Dataset."
    )

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(20),
        use_container_width=True
    )

    st.divider()

    st.subheader("Dataset Information")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Rows", df.shape[0])

    with col2:
        st.metric("Columns", df.shape[1])

    st.subheader("Diagnosis Distribution")

    distribution = df["diagnosis"].map({
        0: "Malignant",
        1: "Benign"
    }).value_counts()

    st.bar_chart(distribution)

    st.divider()

    st.subheader("Explore Feature Distribution")

    selected_feature = st.selectbox(
        "Choose a feature",
        features
    )

    st.write("Selected Feature:", selected_feature)

    st.line_chart(
        df[selected_feature].reset_index(drop=True)
    )

    st.subheader("Statistical Summary")

    st.dataframe(
        df.describe(),
        use_container_width=True
    )


# ==========================================
# MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.title("🤖 Model Performance")

    st.write(
        "Comparison of three Machine Learning algorithms "
        "evaluated using the same train-test split."
    )

    # Results from the earlier train.py execution

    results = pd.DataFrame({
        "Model": [
            "Logistic Regression",
            "Random Forest",
            "SVM"
        ],
        "Accuracy (%)": [
            98.25,
            95.61,
            98.25
        ],
        "ROC-AUC": [
            0.9954,
            0.9939,
            0.9950
        ]
    })

    st.subheader("Model Comparison")

    st.dataframe(
        results,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Accuracy Comparison")

    st.bar_chart(
        results.set_index("Model")[["Accuracy (%)"]]
    )

    st.subheader("ROC-AUC Comparison")

    st.bar_chart(
        results.set_index("Model")[["ROC-AUC"]]
    )

    st.divider()

    st.subheader("Confusion Matrices")

    matrices = {
        "Logistic Regression": [[41, 1], [1, 71]],
        "Random Forest": [[39, 3], [2, 70]],
        "SVM": [[41, 1], [1, 71]]
    }

    selected_model = st.selectbox(
        "Select a model",
        list(matrices.keys())
    )

    matrix = pd.DataFrame(
        matrices[selected_model],
        index=["Actual Malignant", "Actual Benign"],
        columns=["Predicted Malignant", "Predicted Benign"]
    )

    st.dataframe(
        matrix,
        use_container_width=True
    )

    st.caption(
        "These are results from one test split, not "
        "evidence of clinical performance."
    )

    st.info(
        "A confusion matrix compares actual dataset labels "
        "with model predictions. It helps identify correct "
        "and incorrect classifications."
    )

# ==========================================
# ML EXPERIMENT
# ==========================================

elif page == "ML Experiment":

    st.title("🧪 Interactive ML Experiment")

    st.write(
        "Explore how the trained Logistic Regression "
        "model processes a sample from the educational dataset."
    )

    st.warning(
        "This experiment is for learning purposes only. "
        "It does not provide a medical diagnosis."
    )

    st.divider()

    # Select a sample from the dataset

    sample_number = st.slider(
        "Select dataset sample number",
        min_value=1,
        max_value=len(df),
        value=1
    )

    # Get selected sample

    sample = df.iloc[[sample_number - 1]]

    # Separate features

    sample_features = sample[features]

    # Scale the sample

    scaled_sample = scaler.transform(sample_features)

    # Predict using saved model

    prediction = model.predict(scaled_sample)[0]

    probabilities = model.predict_proba(scaled_sample)[0]

    # Display sample information

    st.subheader("Selected Sample")

    st.write("Sample Number:", sample_number)

    st.dataframe(
        sample_features,
        use_container_width=True
    )

    st.divider()

    # Display model output

    st.subheader("Experimental Model Output")

    col1, col2 = st.columns(2)

    with col1:

        if prediction == 0:

            st.error("Model Classification: Malignant")

        else:

            st.success("Model Classification: Benign")

    with col2:

        st.metric(
            "Model Output Class",
            int(prediction)
        )

    st.subheader("Model Probability Scores")

    probability_data = pd.DataFrame({
        "Class": ["Malignant", "Benign"],
        "Probability (%)": probabilities * 100
    })

    st.bar_chart(
        probability_data.set_index("Class")
    )

    st.caption(
        "These probability scores are outputs from an "
        "educational model. They are not clinical risk "
        "estimates or reliable medical probabilities."
    )

    # Compare with actual dataset label

    actual_label = int(sample["diagnosis"].iloc[0])

    st.divider()

    st.subheader("Dataset Label Comparison")

    if prediction == actual_label:

        st.success(
            "The model output matches this sample's dataset label."
        )

    else:

        st.warning(
            "The model output differs from this sample's dataset label."
        )

    st.write(
        "Actual dataset label:",
        "Malignant (0)" if actual_label == 0 else "Benign (1)"
    )

# ==========================================
# ADVANCED MODEL EVALUATION
# ==========================================

elif page == "Advanced Evaluation":

    st.title("📈 Advanced Model Evaluation")

    st.write(
        "Evaluate machine learning algorithms using "
        "Stratified 5-Fold Cross-Validation."
    )

    st.warning(
        "These are educational dataset evaluation results, "
        "not evidence of clinical performance."
    )

    st.divider()

    # Separate features and target

    X = df[features]
    y = df["diagnosis"]

    # Define models using pipelines

    models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000)
        ),

        "Random Forest": make_pipeline(
            StandardScaler(),
            RandomForestClassifier(
                n_estimators=100,
                random_state=42
            )
        ),

        "SVM": make_pipeline(
            StandardScaler(),
            SVC(
                probability=True,
                random_state=42
            )
        )
    }

    # Five-fold stratified cross-validation

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    st.subheader("Cross-Validation Configuration")

    col1, col2 = st.columns(2)

    col1.metric("Number of Folds", "5")
    col2.metric("Total Samples", len(df))

    st.info(
        "Each model is evaluated using five different "
        "train-validation splits. Scaling is performed "
        "inside each fold to prevent preprocessing leakage."
    )

    # Store results

    evaluation_results = []
    roc_data = {}

    with st.spinner("Evaluating models..."):

        for name, model in models.items():

            # Generate out-of-fold predictions

            predictions = cross_val_predict(
                model,
                X,
                y,
                cv=cv,
                method="predict"
            )

            # Generate out-of-fold probabilities

            probabilities = cross_val_predict(
                model,
                X,
                y,
                cv=cv,
                method="predict_proba"
            )[:, 0]

            # Metrics for malignant class (label 0)

            accuracy = accuracy_score(y, predictions)

            precision = precision_score(
                y,
                predictions,
                pos_label=0
            )

            recall = recall_score(
                y,
                predictions,
                pos_label=0
            )

            f1 = f1_score(
                y,
                predictions,
                pos_label=0
            )

            auc = roc_auc_score(
                (y == 0).astype(int),
                probabilities
            )

            evaluation_results.append({
                "Model": name,
                "Accuracy": accuracy,
                "Precision": precision,
                "Recall": recall,
                "F1 Score": f1,
                "ROC-AUC": auc
            })

            # ROC curve data

            actual_malignant = (y == 0).astype(int)

            fpr, tpr, thresholds = roc_curve(
                actual_malignant,
                probabilities
            )

            roc_data[name] = (fpr, tpr, auc)

    # Results table

    results_df = pd.DataFrame(evaluation_results)

    st.success("Cross-validation completed!")

    st.subheader("Evaluation Metrics")

    st.dataframe(
        results_df.style.format({
            "Accuracy": "{:.4f}",
            "Precision": "{:.4f}",
            "Recall": "{:.4f}",
            "F1 Score": "{:.4f}",
            "ROC-AUC": "{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    # ==========================================
    # ROC CURVE
    # ==========================================

    st.caption(
        "Precision, recall and F1-score treat malignant "
        "samples (label 0) as the positive class."
    )

    st.divider()

    st.subheader("ROC Curve Comparison")

    fig, ax = plt.subplots(figsize=(9, 5))

    for name, (fpr, tpr, auc) in roc_data.items():

        ax.plot(
            fpr,
            tpr,
            label=f"{name} (AUC = {auc:.3f})"
        )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve - 5 Fold Cross Validation")
    ax.legend()
    ax.grid(True)

    st.pyplot(fig)
    plt.close(fig)

    # ==========================================
    # UNDERSTANDING THE METRICS
    # ==========================================

    st.divider()

    st.subheader("Understanding the Metrics")

    st.markdown("""
    - **Accuracy:** Overall proportion of correct predictions.
    - **Precision:** Of samples classified as malignant,
      how many were actually malignant?
    - **Recall:** Of actual malignant samples,
      how many did the model identify?
    - **F1-score:** Balance between precision and recall.
    - **ROC-AUC:** Measures the model's ability to distinguish
      between the two classes.
    """)

    st.error(
        "Even strong cross-validation results do not establish "
        "clinical safety or real-world diagnostic accuracy. "
        "Independent external validation would be necessary."
    )

    # ==========================================
    # DOWNLOAD EVALUATION REPORTS
    # ==========================================

    st.divider()

    st.subheader("📥 Download Evaluation Reports")

    col1, col2 = st.columns(2)

    csv_report = results_df.to_csv(index=False)

    with col1:
        st.download_button(
            label="Download CSV Report",
            data=csv_report,
            file_name="breastcare_model_evaluation.csv",
            mime="text/csv",
            use_container_width=True
        )

    text_report = """
    BREASTCARE AI
    MODEL EVALUATION REPORT

    Evaluation Method:
    Stratified 5-Fold Cross-Validation

    Dataset:
    Wisconsin Breast Cancer Diagnostic Dataset

    Number of Samples: 569
    Number of Features: 30

    MODEL EVALUATION RESULTS
    """

    for _, row in results_df.iterrows():

        text_report += f"""

    Model: {row['Model']}
    Accuracy: {row['Accuracy']:.4f}
    Precision: {row['Precision']:.4f}
    Recall: {row['Recall']:.4f}
    F1 Score: {row['F1 Score']:.4f}
    ROC-AUC: {row['ROC-AUC']:.4f}

    """

    text_report += """

    IMPORTANT DISCLAIMER:

    This report contains experimental machine learning
    results from an educational dataset.

    It is not clinically validated and must not be used
    for medical diagnosis or treatment decisions.
    """

    with col2:
        st.download_button(
            label="Download Text Report",
            data=text_report,
            file_name="breastcare_evaluation_report.txt",
            mime="text/plain",
            use_container_width=True
        )


# ==========================================
# ABOUT PROJECT
# ==========================================

elif page == "About Project":

    st.title("ℹ️ About BreastCare AI")

    st.write("""
    BreastCare AI is an educational Machine Learning project
    that demonstrates how classification algorithms can
    analyze numerical patterns in a breast cancer dataset.

    ### Dataset

    Wisconsin Breast Cancer Diagnostic Dataset.

    ### Technologies Used

    - Python
    - Pandas
    - Scikit-learn
    - Streamlit
    - Joblib
    - Matplotlib

    ### Machine Learning Algorithms

    - Logistic Regression
    - Random Forest
    - Support Vector Machine (SVM)

    ### Project Workflow

    1. Dataset collection
    2. Data exploration
    3. Data preprocessing
    4. Model training
    5. Model evaluation
    6. Model saving
    7. Dashboard development

    ### Important Limitations

    This project is an educational prototype.

    It has not been clinically validated and must not
    be used to diagnose, screen, or make treatment
    decisions about any person.

    The dataset contains numerical diagnostic features,
    not mammography images.
    """)

    st.success(
        "Built as a Machine Learning and data science "
        "learning project."
    )