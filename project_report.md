# Project Report

See README.md for quickstart. This report covers the problem statement, dataset creation, preprocessing, model training, evaluation, API, and dashboard.

This document summarizes the complete pipeline and validation steps executed locally. Artifacts are stored under `trained_model/`, `visualizations/`, and `reports/`.

## Problem Statement
Provide an automated eligibility prediction system for NGO beneficiaries to prioritize aid.

## Objective
Build dataset, train models, expose API endpoints, create dashboard, and produce reports.

## Technologies
Python, FastAPI, SQLAlchemy, Pandas, NumPy, scikit-learn, joblib, Matplotlib, Seaborn, Streamlit, SQLite.

## Dataset Creation
Synthetic dataset generated via `backend/dataset_generator.py` with realistic Indian names and distributions. Data generation includes:
- Income sampled with triangular distribution (30k - 1M INR, mode ~150k) to reflect skew toward lower incomes.
- Family members 1-10, ages 18-70.
- Eligibility label determined by a heuristic score combining low income, unemployment, large family size, disability, and low education. Labels are adjusted to target a 45-55% class balance.

## Data Cleaning
Preprocessing removes missing values and duplicates, label-encodes categorical features and scales numeric features.

## Models
Decision Tree and Random Forest were trained on an 80/20 split. Best model (Decision Tree) selected by accuracy and persisted to `trained_model/eligibility_model.pkl`. Preprocessing artifacts `label_encoders.pkl` and `scaler.pkl` are also saved.

Evaluation metrics and human-readable report saved to `reports/model_evaluation.txt`.

## API
FastAPI endpoints in `backend/main.py` handle CRUD, training, prediction, CSV upload, and analytics.

## Dashboard
Streamlit app at `dashboard/streamlit_app.py` provides charts, metrics, and prediction form.

## Future Work
Persist model scaler stats, add authentication, add advanced feature engineering, and integrate real-world datasets.
