# Model Report

Models trained:
- Decision Tree
- Random Forest

Metrics (from `reports/model_evaluation.txt`):
- Decision Tree: Accuracy 0.9970, Precision 0.9982, Recall 0.9964, F1 0.9973
- Random Forest: Accuracy 0.9950, Precision 0.9912, Recall 1.0000, F1 0.9956

Best model: Decision Tree (selected by highest accuracy).

Saved artifacts:
- `trained_model/eligibility_model.pkl`
- `trained_model/label_encoders.pkl`
- `trained_model/scaler.pkl`
- `reports/model_evaluation.txt`

Observations:
- Both models perform strongly on synthetic dataset. Decision Tree slightly outperforms Random Forest on accuracy and F1.
- ROC-AUC not currently computed in the text report (can be added). The dataset is synthetic and may be easy to separate; expect lower performance on real-world data.

Recommendations:
- Add cross-validation and hyperparameter tuning (GridSearchCV/RandomizedSearchCV).
- Add XGBoost/LightGBM for additional comparison.
- Use calibration (Platt scaling) if probability estimates are required.
- Implement SHAP for per-prediction explanations and global feature importance.
