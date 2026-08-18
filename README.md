# Customer Churn Prediction

An XGBoost-based customer churn prediction application with an interactive Streamlit interface for estimating churn risk and suggesting retention actions.

## Overview

Customer churn prediction can help identify customers who may be at higher risk of leaving a service. This project uses an XGBoost classifier to estimate churn probability from customer characteristics and provides an interactive interface for exploring individual predictions.

The application also allows the churn decision threshold to be adjusted, making it possible to trade off churn detection against the number of customers flagged for retention.

## Features

* XGBoost-based binary churn prediction
* Interactive Streamlit web interface
* Churn probability estimation
* Configurable churn decision threshold
* Low, medium, and high risk classification
* Suggested retention actions based on predicted risk
* Feature engineering for total charges and monthly-charge based risk
* Pre-trained model and feature configuration stored using Joblib

## Model

The prediction model is an `XGBClassifier` configured for binary classification.

Key model settings include:

* `n_estimators`: 400
* `max_depth`: 4
* `learning_rate`: 0.05
* `subsample`: 0.8
* `colsample_bytree`: 0.8
* `scale_pos_weight`: 2.77
* `eval_metric`: logloss
* `random_state`: 42

The trained model is stored in:

```text
xgb_churn_model.pkl
```

The feature ordering used during prediction is stored separately in:

```text
feature_columns.pkl
```

## Input Features

The Streamlit application accepts:

* Tenure
* Monthly charges
* Contract type
* Internet service
* Payment method

Additional features required by the trained model are initialized and encoded internally before prediction.

The application also derives:

* Total charges
* High monthly charge indicator

## Churn Risk Prediction

After entering customer information, the application calculates a churn probability using the trained XGBoost model.

A configurable decision threshold determines the final risk classification:

* **High Risk** — churn probability is at or above the selected threshold
* **Medium Risk** — probability falls within the intermediate range below the threshold
* **Low Risk** — probability is below the medium-risk range

The application also provides a suggested retention action for each risk level.

## Threshold Optimization

The decision threshold can be adjusted between `0.1` and `0.9`.

A lower threshold increases the number of customers identified as potential churners, improving churn detection at the cost of targeting more customers who may not churn.

This allows the prediction system to be adapted to different retention strategies.

## Streamlit Application

The user interface provides:

1. Customer information inputs
2. Churn decision threshold selection
3. Churn probability prediction
4. Risk-level classification
5. Suggested retention action

Run the application with:

```bash
streamlit run app.py
```

## Project Structure

```text
customer-churn-prediction/
├── app.py
├── xgb_churn_model.pkl
├── feature_columns.pkl
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone <this-repository-url>
cd customer-churn-prediction
```

Create and activate a virtual environment:

```bash
python -m venv venv
```

On Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Dependencies

The application uses:

* Python
* Streamlit
* Pandas
* NumPy
* Scikit-learn
* XGBoost
* Joblib

Install them using:

```bash
pip install -r requirements.txt
```

## Running the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

The application will open in the browser and provide an interactive interface for customer churn prediction.

## Future Improvements

* Add a larger set of customer-level input features to the interface.
* Compare multiple classification models.
* Add model performance and confusion-matrix analysis.
* Add ROC-AUC and precision-recall evaluation.
* Improve threshold selection using validation-set analysis.
* Extend retention recommendations using customer segments.
* Add batch prediction for multiple customers.
