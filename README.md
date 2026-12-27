# Heart Disease Prediction Using Machine Learning

## Overview

This project uses machine learning to classify heart disease cases using health-related features. It includes data cleaning, exploratory data analysis (EDA), model training and evaluation, and an interactive web application built with Streamlit.

A Support Vector Machine (SVM) classifier is used in the web application to generate predictions from user-provided inputs.

**Note:** This is an educational project, not a clinically validated diagnostic system.

## Features

- Exploratory data analysis and data visualization
- Handling missing values
- One-hot encoding of categorical features
- Feature scaling using StandardScaler
- Training and comparison of five classification algorithms
- Model evaluation using accuracy and F1-score
- Interactive Streamlit application
- Saved model and preprocessing artifacts

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Joblib
- Streamlit
- Jupyter Notebook

## Dataset

The project uses `heart.csv`, which contains 918 records and 12 columns.

The dataset includes features such as:

- Age and sex
- Chest pain type
- Resting blood pressure
- Cholesterol
- Fasting blood sugar
- Resting ECG
- Maximum heart rate
- Exercise-induced angina
- Oldpeak
- ST slope
- Heart disease classification (`HeartDisease`)

The notebook checks for missing values and fills missing `RestingBP` values using the column mean.

## Machine Learning Workflow

1. Load the dataset.
2. Explore the data using descriptive statistics and visualizations.
3. Check for duplicates and missing values.
4. Handle missing values.
5. Encode categorical features using one-hot encoding.
6. Separate the input features and target variable.
7. Split the data into training and testing sets.
8. Scale the features using StandardScaler.
9. Train and compare five classification models.
10. Evaluate the models using accuracy and F1-score.
11. Save the SVM model, scaler, and feature-column list.
12. Use the saved artifacts in the Streamlit application.

## Models Compared

The notebook implements the following classifiers:

1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Gaussian Naive Bayes
4. Decision Tree
5. Support Vector Machine (SVM)

The models are evaluated using accuracy and F1-score. The SVM model is used by the Streamlit application.

## Project Structure

```text
heart-disease-prediction/
├── HeartDisease.ipynb
├── heart.csv
├── app.py
├── SVM_heart.pkl
├── scaler.pkl
├── columns.pkl
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/ishikadharpure0523-ship-it/heart-disease-prediction
```

### 2. Open the project directory

```bash
cd heart-disease-prediction
```

### 3. Create a virtual environment (recommended)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install the dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Streamlit application

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal.

## Running the Notebook

Open `HeartDisease.ipynb` in Jupyter Notebook, JupyterLab, or Google Colab.

Keep `heart.csv` in the same directory as the notebook when running it locally, and ensure the dataset path in the notebook points to that file.

Run the cells in order to perform data analysis, preprocessing, model evaluation, and model saving.

## Saved Model Files

- `SVM_heart.pkl`: Trained SVM classification model.
- `scaler.pkl`: Fitted feature scaler.
- `columns.pkl`: Expected feature names and ordering.

These files must correspond to the same training pipeline and feature columns used by `app.py`.

## Disclaimer

This project is intended for educational purposes and machine learning practice only. Its predictions are not medical diagnoses and must not be used to make healthcare or treatment decisions. Consult a qualified healthcare professional for medical advice.

## Author

Ishika Dharpure
