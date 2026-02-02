# 🎗️ Cancer Prediction Web App

A machine learning–powered web application built using **Streamlit** to predict the likelihood of cancer based on patient demographic, clinical, and lifestyle data.

---

## 🚀 Features

- Interactive web interface using Streamlit
- Supports multiple ML models:
  - Decision Tree
  - Logistic Regression
  - Support Vector Classifier (SVC)
  - K-Nearest Neighbors
  - Random Forest
  - XGBoost
- Automated data preprocessing with pipelines
- Real-time predictions
- Clean and user-friendly UI

---

## 🧠 Machine Learning Pipeline

The project uses **Scikit-learn Pipelines and ColumnTransformers** to ensure consistent preprocessing and prediction.

### 🔹 Data Preprocessing
- **Numerical Features**
  - Mean imputation
  - Standard scaling
- **Ordinal Features**
  - Mode imputation
  - Ordinal encoding
- **Nominal Features**
  - Mode imputation
  - One-hot encoding

All preprocessing steps are combined with the trained model into a single pipeline and saved using `joblib`.

---

## 📊 Input Features

| Feature | Type |
|-------|------|
| Age | Numerical |
| Tumor Size | Numerical |
| Gender | Nominal |
| Family History | Nominal |
| Smoking History | Nominal |
| Tumor Grade | Ordinal |
| Symptoms Severity | Ordinal |
| Alcohol Consumption | Ordinal |
| Exercise Frequency | Ordinal |

---

## 🖥️ Tech Stack

- **Python**
- **Streamlit**
- **Scikit-learn**
- **Pandas**
- **Joblib**
- **XGBoost**

---

## ▶️ How to Run the App

1. Clone the repository
   ```bash
   git clone https://github.com/your-username/cancer-prediction-app.git
   cd cancer-prediction-app

2. Install dependencies
    pip install -r requirements.txt

3. Run the Streamlit app
    streamlit run app.py

📌 Model Selection:

Users can choose different machine learning models from the sidebar to compare predictions and performance.

⚠️ Disclaimer:

This application is intended for educational purposes only and should not be used as a substitute for professional medical advice or diagnosis.

🙌 Future Enhancements:

    Model performance comparison (accuracy, precision, recall)

    Probability-based predictions

    Deployment on cloud platforms