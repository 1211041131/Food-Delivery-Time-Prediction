# 🛵 Food Delivery Time Prediction

An end-to-end Machine Learning project that predicts food delivery time based on delivery partner characteristics, order details, geographical distance, traffic density, and weather conditions.

## 🚀 Live Demo

Live Demo

[Launch Food Delivery Time Predictor](https://food-delivery-time-prediction-zyuafm2wh5eimztskbrxgt.streamlit.app/)

## 📌 Project Overview

Accurate delivery time estimation is important for food delivery platforms to improve customer satisfaction and operational efficiency.
s
This project uses machine learning regression algorithms to estimate delivery duration in minutes. The final optimized XGBoost model is integrated into an interactive Streamlit web application.

## 🎯 Project Objectives

- Perform exploratory data analysis to understand delivery patterns.
- Clean and preprocess real-world delivery data.
- Engineer meaningful features from geographical and temporal information.
- Compare multiple machine learning regression algorithms.
- Optimize model performance using hyperparameter tuning.
- Build an interactive web application for delivery time prediction.

## 📊 Dataset

**Dataset:** Zomato Delivery Operations Analytics

**Source:** Kaggle

**Original dataset size:** 45,584 records

**Target variable:** Delivery time in minutes.

## ⚙️ Machine Learning Workflow

1. Data Collection
2. Data Cleaning
3. Exploratory Data Analysis (EDA)
4. Feature Engineering
5. Categorical Encoding
6. Train-Test Split and Preprocessing
7. Model Training
8. Model Evaluation
9. Hyperparameter Tuning
10. Streamlit Integration

## 🧠 Feature Engineering

- Calculated geographical distance using the Haversine formula.
- Extracted order hour from order timestamps.
- Created a weekend indicator from order dates.
- Applied ordinal encoding to traffic density.
- Applied one-hot encoding to categorical features.
- Handled missing values.
- Maintained consistent feature ordering during inference.

The model uses 13 input features, transformed into 26 features after encoding.

## 🤖 Machine Learning Models

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- XGBoost Regressor

## 📈 Model Performance

| Model | Test RMSE | Test R² |
|---|---:|---:|
| Decision Tree | 11.278 min | -0.4419 |
| Random Forest | 4.068 min | 0.8124 |
| XGBoost | 4.031 min | 0.8158 |
| Tuned XGBoost | 4.009 min | 0.8178 |

### Final Selected Model: XGBoost

- **R² Score:** 0.8178
- **RMSE:** 4.01 minutes
- **Cross-validation RMSE:** 3.96 minutes
- **Hyperparameter tuning:** RandomizedSearchCV
- **Cross-validation folds:** 5

The tuned XGBoost model explains approximately 81.78% of the variance in delivery duration on the evaluated test split.

These metrics were recorded during model development.

## 🔧 Best Hyperparameters

| Parameter | Value |
|---|---:|
| n_estimators | 200 |
| max_depth | 6 |
| learning_rate | 0.05 |
| subsample | 0.8 |
| colsample_bytree | 1.0 |
| reg_alpha | 0 |
| reg_lambda | 1 |

## 💻 Web Application Features

- Interactive delivery time prediction.
- Delivery partner and vehicle information.
- Weather and traffic condition selection.
- Distance-based estimation.
- Festival and weekend indicators.
- Light and dark theme support.
- Model performance dashboard.
- Real-time inference using the trained XGBoost model.

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn, XGBoost |
| Model Serialization | Joblib |
| Web Application | Streamlit |
| Development | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |

## 📁 Project Structure

```
Food-Delivery-Time-Prediction/
│
├── .streamlit/
│   └── config.toml
├── app.py
├── main.ipynb
├── best_xgboost_model.pkl
├── encoder.pkl
├── feature_columns.pkl
├── requirements.txt
├── .gitignore
└── README.md
```

## ⚡ Run Locally

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Launch the Streamlit application:

```bash
python -m streamlit run app.py
```

Open the local application in your browser and enter the delivery details to generate a prediction.

## 🔮 Future Improvements

- Integrate real-time weather and traffic APIs.
- Use actual road distance instead of straight-line distance.
- Add location-based delivery estimation.
- Implement model explainability using SHAP.
- Improve model generalization through additional validation.
- Monitor model performance over time.

## 📚 Key Learnings

- Real-world data preprocessing.
- Exploratory data analysis.
- Feature engineering and categorical encoding.
- Regression model evaluation.
- Hyperparameter optimization.
- Model serialization and inference.
- End-to-end machine learning application development.

## 👨‍💻 Author

Developed as an end-to-end Machine Learning portfolio project.

## ⭐ Support

If you find this project useful, consider giving the repository a star!
