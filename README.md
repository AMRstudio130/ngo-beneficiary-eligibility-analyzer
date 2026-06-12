# NGO Beneficiary Eligibility Analyzer

This project provides a full-stack solution to analyze and predict beneficiary eligibility for an NGO. It includes a FastAPI backend, ML training pipeline, SQLite storage, and a Streamlit dashboard.

See `project_report.md` for a detailed writeup.

Quickstart

1. Create a virtualenv and install requirements:

```
pip install -r backend/requirements.txt
```

2. Generate dataset (optional):

```
python backend/dataset_generator.py
```

3. Run FastAPI backend:

```
uvicorn backend.main:app --reload
```

4. Run dashboard:

```
streamlit run dashboard/streamlit_app.py
```

Testing & Validation

Run unit/validation scripts (requires virtualenv and deps installed):

```
python -m backend.train_and_seed    # generate dataset and train models
python -m backend.test_prediction  # run 20 sample predictions
python -m backend.api_validation   # exercise API endpoints using TestClient
```

## Project Screenshots

Keep screenshots for documentation and demo purposes under the `screenshots/` folder using the structure below:

```
screenshots/
├── api/
├── dashboard/
├── dataset/
├── model_training/
├── visualizations/
└── reports/
```

Suggested screenshots and what they demonstrate:

- `dataset/dataset_preview.png`: sample rows from the generated dataset.
- `api/swagger_api_docs.png`: API Swagger/OpenAPI docs page.
- `api/beneficiaries_endpoint.png`: listing or detail response from the beneficiaries endpoint.
- `api/train_endpoint.png`: response after triggering model training.
- `api/predict_endpoint.png`: example prediction request/response.
- `dashboard/dashboard_home.png`: main dashboard home view.
- `dashboard/dashboard_metrics.png`: model metrics panel.
- `dashboard/dashboard_prediction_form.png`: the prediction input form.
- `dashboard/dashboard_prediction_result.png`: prediction result and explanation.
- `model_training/model_metrics.png`: consolidated training metrics report.
- `model_training/confusion_matrix.png`: confusion matrix visualization.
- `model_training/roc_curve.png`: ROC curve plot.
- `visualizations/feature_importance.png`: feature importance chart.
- `visualizations/model_comparison.png`: comparison of model metrics.
- `visualizations/eligibility_distribution.png`: eligibility distribution plot.
- `visualizations/income_distribution.png`: income distribution plot.
- `reports/working_status_report.png`: snapshot of the project status report.

See `screenshots/SCREENSHOT_GUIDE.md` for more details and naming conventions.

