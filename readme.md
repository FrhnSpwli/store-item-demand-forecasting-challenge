# 📈 End-to-End Store Item Demand Forecasting Pipeline

An end-to-end machine learning pipeline for retail demand forecasting using **XGBoost** and **Meta Prophet**, featuring feature engineering, time-series validation, MLflow experiment tracking, and Streamlit visualization.

---

## 📌 Project Overview

Accurate demand forecasting plays a critical role in inventory planning, supply chain optimization, and business decision-making.

This project is based on the **Store Item Demand Forecasting Challenge** dataset, which contains 5 years of daily sales data across:

- 10 Stores
- 50 Items
- 500 Store-Item Time Series
- Daily observations from 2013–2017

The objective is to forecast future sales for the first quarter of 2018 using two different forecasting approaches:

1. **XGBoost (Global Forecasting Model)**
2. **Meta Prophet (Univariate Forecasting Model)**

The project demonstrates a complete machine learning workflow including:

- Data Processing
- Feature Engineering
- Time-Series Validation
- Model Training
- Forecast Generation
- Experiment Tracking
- Interactive Visualization

---

## 🏗️ Project Architecture

```text
Raw Data
    │
    ▼
Data Cleaning
    │
    ▼
Feature Engineering
    │
    ├── Calendar Features
    ├── Store Features
    └── Item Features
    │
    ▼
Time-Series Split
    │
    ├── XGBoost Model
    └── Prophet Model
    │
    ▼
Evaluation
    │
    ├── SMAPE
    └── MAE
    │
    ▼
MLflow Tracking
    │
    ▼
Streamlit Dashboard
```

---

## 📂 Dataset

Dataset source:

**Store Item Demand Forecasting Challenge**

Files:

| File | Description |
|--------|-------------|
| train.csv | Historical sales data |
| test.csv | Future dates requiring prediction |
| sample_submission.csv | Submission format |

### Features

| Feature | Description |
|----------|------------|
| date | Sales date |
| store | Store identifier |
| item | Item identifier |
| sales | Daily sales (target variable) |

---

## ⚙️ Feature Engineering

To enable machine learning models to learn temporal patterns, several date-based features were extracted.

### Calendar Features

- Year
- Month
- Day
- Day of Week
- Quarter
- Weekend Indicator

Example:

| Date | Month | DayOfWeek | IsWeekend |
|--------|---------|-------------|------------|
| 2017-01-01 | 1 | 6 | 1 |

These features help models capture:

- Weekly seasonality
- Monthly trends
- Annual trends
- Weekend effects

---

## 🤖 Models

### 1. XGBoost (Global Forecasting Model)

XGBoost was trained as a **single global forecasting model** using all store-item combinations.

#### Input Features

- Store
- Item
- Year
- Month
- Day
- Day of Week
- Is Weekend

#### Advantages

- Scalable across all 500 time series
- Fast training
- Handles nonlinear relationships
- Suitable for production environments

#### Hyperparameters

```python
XGBRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=6
)
```

---

### 2. Meta Prophet (Univariate Forecasting)

Meta Prophet was used as an interpretable forecasting baseline.

Prophet automatically models:

- Trend
- Weekly Seasonality
- Yearly Seasonality

#### Input Format

| ds | y |
|------|------|
| Date | Sales |

#### Advantages

- Minimal feature engineering
- Easy interpretation
- Strong seasonality handling

#### Limitation

Prophet requires a separate model for each Store-Item combination.

For this dataset:

```text
10 Stores × 50 Items = 500 Models
```

---

## 📊 Validation Strategy

Time-series forecasting requires preserving chronological order.

Instead of random train-test splitting:

```text
❌ train_test_split()
```

A time-based split was used:

```text
Train:
2013 → 2016

Validation:
2017
```

This prevents data leakage and better simulates real-world forecasting.

---

## 📏 Evaluation Metrics

### SMAPE

Symmetric Mean Absolute Percentage Error

```text
Lower is better
```

Used because it provides balanced percentage errors for sales forecasting.

---

### MAE

Mean Absolute Error

```text
Lower is better
```

Measures average prediction error in sales units.

---

## 📈 Results

### Validation Performance

| Metric | Score |
|----------|---------|
| SMAPE | 14.98% |
| MAE | 8.11 |

### Key Findings

- XGBoost successfully learned temporal sales patterns across all stores and items.
- Prophet effectively captured trend and seasonality for individual time series.
- Both models produced similar forecast directions during Q1 2018.
- XGBoost provides a more scalable solution for large-scale forecasting scenarios.

---

## 🧪 Experiment Tracking

MLflow was used to track:

- Parameters
- Metrics
- Models
- Experiments

Benefits:

- Reproducibility
- Experiment comparison
- Model versioning

---

## 🖥️ Streamlit Dashboard

![alt text](image.png)

The project includes an interactive Streamlit dashboard for:

- Historical sales visualization
- Forecast visualization
- Model comparison
- Store and item filtering

Example:

```text
Store: 1
Item : 1

Historical Sales
XGBoost Forecast
Prophet Forecast
```

---

## 🛠️ Tech Stack

### Programming

- Python

### Data Processing

- Pandas
- NumPy

### Machine Learning

- XGBoost
- Meta Prophet
- Scikit-Learn

### Experiment Tracking

- MLflow

### Visualization

- Matplotlib
- Streamlit

---

## 📁 Project Structure

```text
store-demand-forecasting/
│
├── data/
│   ├── train.csv
│   ├── test.csv
│
├── notebooks/
│   └── eda.ipynb
│
├── src/
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── train_xgboost.py
│   ├── train_prophet.py
│   ├── evaluate.py
│   └── predict.py
│
├── models/
│
├── mlruns/
│
├── app/
│   └── streamlit_app.py
│
├── requirements.txt
├── README.md
└── Dockerfile
```

---

## 🚀 Future Improvements

Potential improvements for future iterations:

- Lag Features (7, 14, 28 days)
- Rolling Statistics Features
- Hyperparameter Optimization
- Automated Retraining Pipeline
- Docker Deployment
- CI/CD Integration
- Forecast Monitoring
- Advanced MLOps Workflow

---

## 📚 Learning Outcomes

This project demonstrates practical experience in:

- Time-Series Forecasting
- Feature Engineering
- Machine Learning Pipelines
- Forecast Evaluation
- Experiment Tracking
- Model Comparison
- Dashboard Development
- MLOps Fundamentals

---

## 👨‍💻 Author

**Andi Farhan Sappewali**

Machine Learning & Data Science Enthusiast

- Python
- Machine Learning
- Forecasting
- Data Analytics
- MLOps