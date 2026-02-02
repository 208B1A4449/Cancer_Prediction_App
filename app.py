import streamlit as st
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
import joblib

# Load trained models
models = {
    'Decision Tree': 'DT_cancer.pkl',
    'Logistic Regression': 'LR_cancer.pkl',
    'SVC': 'SVC_cancer.pkl',
    'KNeighborsClassifier': 'KN_cancer.pkl',
    'XGBClassifier': 'XGB_cancer.pkl',
    'RandomForestClassifier': 'RFC_cancer.pkl'
}

# Define columns
numeric = ['Age', 'Tumor_Size']
nominal = ['Gender', 'Family_History', 'Smoking_History']
ordinal = ['Tumor_Grade', 'Symptoms_Severity', 'Alcohol_Consumption', 'Exercise_Frequency']

# Preprocessing pipelines
numeric_preprocess = Pipeline([
    ("Mean Imputation", SimpleImputer(strategy='mean')),
    ("Scaling", StandardScaler())
])

ordinal_preprocess = Pipeline([
    ("Mode Imputation", SimpleImputer(strategy='most_frequent')),
    ("Encoding", OrdinalEncoder())
])

nominal_preprocess = Pipeline([
    ("Mode Imputation", SimpleImputer(strategy='most_frequent')),
    ("Encoding", OneHotEncoder())
])

preprocessor = ColumnTransformer([
    ('Numerical transformation', numeric_preprocess, numeric),
    ('Ordinal transformation', ordinal_preprocess, ordinal),
    ('Nominal transformation', nominal_preprocess, nominal)
])

# Streamlit app
def main():
    st.title('🎗️ Cancer Prediction App')
    st.markdown("## 🏥 Predict the likelihood of cancer based on patient information")
    st.sidebar.title("⚙️ Model Selection")
    model_choice = st.sidebar.selectbox('Choose a model:', list(models.keys()))

    # Collect user input
    Age = st.number_input('Age', min_value=1, max_value=120, value=30)
    Tumor_Size = st.number_input('Tumor Size', min_value=0.0, max_value=10.0, value=5.0)
    Gender = st.selectbox('Gender', ['Male', 'Female'])
    Family_History = st.selectbox('Family History of Cancer', ['Yes', 'No'])
    Smoking_History = st.selectbox('Smoking History', ['Former Smoker', 'Non-Smoker', 'Current Smoker'])
    Tumor_Grade = st.selectbox('Tumor Grade', ['Low', 'Medium', 'High'])
    Symptoms_Severity = st.selectbox('Symptoms Severity', ['Mild', 'Moderate', 'Severe'])
    Alcohol_Consumption = st.selectbox('Alcohol Consumption', ['Low', 'Moderate', 'High'])
    Exercise_Frequency = st.selectbox('Exercise Frequency', ['Never', 'Rarely', 'Occasionally', 'Regularly'])
    
    # Create input dataframe
    input_data = pd.DataFrame([[Age, Gender, Tumor_Size, Tumor_Grade, Symptoms_Severity, Family_History, Smoking_History, Alcohol_Consumption, Exercise_Frequency]],
                              columns=['Age', 'Gender', 'Tumor_Size', 'Tumor_Grade', 'Symptoms_Severity', 'Family_History', 'Smoking_History', 'Alcohol_Consumption', 'Exercise_Frequency'])
    
    if st.button('🔍 Predict'):
        try:
            # Load the selected model
            pipeline = joblib.load(models[model_choice])

            # Predict
            prediction = pipeline.predict(input_data)

            result = '🛑 Cancer Detected' if prediction[0] == 1 else '✅ No Cancer Detected'
            st.success(f'The predicted class is: {result}')
        except Exception as e:
            st.error(f'Error: {e}')

if __name__ == '__main__':
    main()
