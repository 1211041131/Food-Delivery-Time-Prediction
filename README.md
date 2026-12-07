# Food Delivery Time Prediction

A machine learning project that predicts how many minutes a food delivery will take, using details about the delivery partner, the order, distance, traffic and weather.

**Live app:** [Food Delivery Time Predictor](https://food-delivery-time-prediction-zyuafm2wh5eimztskbrxgt.streamlit.app/)

## About

Delivery platforms need good time estimates to keep customers informed and plan their operations. In this project I compared a few regression models and used a tuned XGBoost model in a Streamlit app.

## Dataset

Zomato Delivery Operations Analytics from Kaggle, with 45,584 records before cleaning. The target is delivery time in minutes.

## What I did

- Cleaned the data, handled missing values and explored delivery patterns
- Calculated distance from coordinates using the Haversine formula
- Extracted the order hour and added a weekend flag
- Used ordinal encoding for traffic density and one-hot encoding for other categorical columns
- Trained and compared regression models
- Tuned XGBoost using RandomizedSearchCV with 5-fold cross-validation
- Built the Streamlit app, keeping the feature order the same as in training

The model takes 13 input features, which become 26 after encoding.

## Results

I tried Linear Regression, Decision Tree, Random Forest and XGBoost.

| Model | Test RMSE (min) | Test R² |
|---|---:|---:|
| Decision Tree | 11.278 | -0.4419 |
| Random Forest | 4.068 | 0.8124 |
| XGBoost | 4.031 | 0.8158 |
| **Tuned XGBoost** | **4.009** | **0.8178** |

Tuned XGBoost performed best, with a cross-validation RMSE of 3.96 minutes. It explains about 82% of the variation in delivery time on the test split.

**Best parameters:** `n_estimators=200`, `max_depth=6`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=1.0`, `reg_alpha=0`, `reg_lambda=1`

## App features

- Enter partner, vehicle, order, distance, weather and traffic details
- Festival and weekend options
- Instant prediction from the trained model
- Model performance dashboard
- Light and dark themes

## Tech stack

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, XGBoost, Joblib, Streamlit, Jupyter Notebook, VS Code, Git and GitHub

## Project structure

```
Food-Delivery-Time-Prediction/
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

## Run locally

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

## Future improvements

- Add live weather and traffic data
- Use road distance instead of straight-line distance
- Add location-based estimation
- Explain predictions using SHAP
- Validate the model further and monitor its performance over time

## Author

Adyut
