# Heart Disease Prediction Using Machine Learning

## Overview

This project is an educational machine learning application that uses a Support Vector Machine (SVM) classifier to predict the positive or negative class associated with heart disease based on selected health-related input features.

The application is built using Python, Pandas, Scikit-learn, Joblib, and Streamlit.

## Features

- Interactive Streamlit user interface
- Input fields for demographic and heart-related measurements
- Saved SVM classification model
- Feature scaling using a saved scaler
- One-hot encoded categorical input features
- Prediction results displayed through a simple interface

## Technology Stack

- **Python** — Core programming language
- **Pandas** — Input data preparation
- **Scikit-learn** — Machine learning and preprocessing
- **Joblib** — Saving and loading trained model artifacts
- **Streamlit** — Web application frontend

## Project Structure

```text
Heart-Disease-Prediction/
├── app.py
├── SVM_heart.pkl
├── scaler.pkl
├── columns.pkl
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

1. Clone the repository:

   ```bash
   git clone https://github.com/ishikadharpure0523-ship-it/heart-disease-prediction.git
   ```

2. Open the project directory:

   ```bash
   cd Heart-Disease-Prediction
   ```

3. Create and activate a virtual environment (recommended).

4. Install the required packages:

   ```bash
   pip install -r requirements.txt
   ```

5. Run the Streamlit application:

   ```bash
   streamlit run app.py
   ```

6. Open the local URL displayed in the terminal.

## How It Works

1. The user enters the required health-related details.
2. The application prepares the input in a Pandas DataFrame.
3. Categorical features are represented using the same one-hot encoded column structure expected by the trained model.
4. The saved scaler transforms the input features.
5. The trained SVM model generates a classification.
6. The application displays the predicted class.

## Disclaimer

This project was developed for educational and machine learning practice purposes. Its output is not a medical diagnosis, and the model has not been established as a clinically validated diagnostic tool. Consult a qualified healthcare professional for medical advice.

## Author

Ishika Dharpure
