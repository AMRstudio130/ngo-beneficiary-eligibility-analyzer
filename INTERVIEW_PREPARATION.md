# Interview Preparation

**Project Overview**
The NGO Beneficiary Eligibility Analyzer predicts whether applicants are eligible for NGO assistance using a trained ML model. It includes a FastAPI backend, SQLite storage, an ML pipeline (Decision Tree and Random Forest), and a Streamlit dashboard.

**Dataset Creation Explanation**
- Synthetic dataset generated with `backend/dataset_generator.py`.
- 5000 records with realistic Indian names, ages 18-70, family income between 30,000 and 1,000,000 INR, family members 1-10, employment status (Employed/Unemployed/Self-Employed), education levels (School/Diploma/Undergraduate/Postgraduate), and disability status (Yes/No).
- Eligibility is derived from a heuristic score based on low income, unemployment, large family size, and disability status. The generator adjusts labels to ensure ~45-55% balance between Eligible and Not Eligible.

**Eligibility Logic Explanation**
- Score increases when family income is low (<100k: +3, <300k: +2, <600k: +1).
- Unemployment adds +2, self-employment +1.
- Family size >=6 adds +2, >=4 adds +1.
- Disability adds +2.
- Lower education (School) adds +1.
- Threshold for Eligible is score >= 3 (after balancing adjustments).

**Machine Learning Workflow**
- Preprocessing: missing values removed, duplicates dropped, categorical features label-encoded, numeric features scaled (StandardScaler). Encoders and scaler persisted in `trained_model/`.
- Models: Decision Tree and Random Forest trained on 80/20 train/test split.
- Evaluation: accuracy, precision, recall, F1 score, and confusion matrix computed. Best model selected by accuracy and persisted.

**FastAPI Architecture**
- Endpoints implemented in `backend/main.py`:
  - CRUD for beneficiaries stored in SQLite using SQLAlchemy models in `backend/models.py`.
  - `/train` to train models and persist best model and metrics.
  - `/predict` to run predictions using persisted encoders and scaler.
  - `/upload-csv` to accept CSV uploads and bulk insert.
  - `/analytics` and `/model-metrics` for reporting.
- Pydantic schemas ensure input validation.

**Streamlit Dashboard Explanation**
- Dashboard at `dashboard/streamlit_app.py` fetches analytics and model metrics from the API.
- Provides a prediction form for live predictions and displays saved visualization images from `visualizations/`.

**Common Interview Questions with Answers**
Q: How did you ensure dataset realism?
A: Used common Indian first/last names, realistic distributions for income (triangular skew towards lower incomes), and tuned heuristics to mirror socio-economic factors.

Q: Why both Decision Tree and Random Forest?
A: Decision Trees are interpretable; Random Forests provide better generalization and stability. Comparing both gives insight into trade-offs.

Q: How is data leakage prevented?
A: Preprocessing uses training set statistics for scaling and encoding; encoders and scaler are fitted only on training data and saved for inference.

Q: How would you improve the model for production?
A: Add cross-validation, hyperparameter tuning, class calibration, feature importance analysis, model explainability (SHAP), and integrate real-world datasets.

**Technical Challenges Faced**
- Balancing synthetic dataset while preserving realism.
- Persisting preprocessing artifacts (label encoders and scaler) for consistent inference.
- Building robust CSV upload validation in the API.

**Future Improvements**
- Add authentication and role-based access for API and dashboard.
- Add automated CI that trains models and runs tests.
- Integrate actual beneficiary datasets and retrain periodically.
- Add monitoring for model drift and performance.
