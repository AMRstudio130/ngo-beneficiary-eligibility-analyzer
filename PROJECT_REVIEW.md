# NGO Beneficiary Eligibility Analyzer — Project Review

**Overview**

This document is a senior-technical review of the NGO Beneficiary Eligibility Analyzer codebase. It assesses architecture, code quality, dataset design, ML pipeline, feature engineering, model evaluation, explainability, API and DB design, dashboard, documentation, scalability and maintainability.

**1. Strengths**
- End-to-end full-stack implementation: data generation, preprocessing, model training, API, persistence and dashboard are present.
- Clear separation of concerns: `backend/preprocessing.py`, `backend/ml_model.py`, `backend/main.py`, and `dashboard/streamlit_app.py` isolate responsibilities.
- Reproducible artifacts: models, encoders, scaler and visualization images are persisted in `trained_model/` and `visualizations/`.
- Practical academic orientation: dataset generator (`backend/dataset_generator.py`) creates realistic synthetic records suitable for demo and testing.
- Robust training additions: implemented Stratified K-Fold CV, ROC, confusion matrices, feature importance, and permutation importance visualizations.
- Explainability support: per-prediction baseline perturbation explanation saved via `feature_stats.pkl` and returned in `predict_eligibility()`.
- CI-friendly plotting: matplotlib backend set to `Agg` to avoid GUI errors in headless environments.

**2. Weaknesses**
- Evaluation reliance on synthetic dataset — high metrics likely due to injected heuristics and label construction (overfitting risk).
- No holdout from generator for external validation; dataset may leak heuristics used by `compute_eligibility`.
- Limited feature engineering: many categorical features were label-encoded without exploring alternatives (one‑hot, target encoding) or interaction terms.
- Per-sample explainability is heuristic (baseline replacement) rather than SHAP/LIME; less faithful for correlated features.
- API error handling and concurrency considerations are minimal (long training in request thread; synchronous `/train` endpoint blocks).
- DB bulk insert uses provided `id` causing UNIQUE constraint errors; schema does not default to auto-increment robustly.
- Some modules still assume specific capitalization for categorical labels (encoder sensitivity to unseen labels).

**3. Technical Risks**
- Model validity: synthetic labels and near-perfect accuracy suggest a risk of brittle models in real-world data.
- Data pipeline drift: label encoders and scaler persisted; adding new categorical levels (real-world) will break `preprocess_for_predict()` unless retrained.
- Blocking operations: training endpoint runs full training synchronously which can make the API unresponsive under load.
- Explainability correctness: the baseline delta approach can misattribute importance when features interact non-linearly.
- Security and privacy: dataset contains generated names and no PII sanitization steps; deployment to public clouds would need data governance.

**4. Interview Questions Reviewers Will Ask**
(See `TOP_50_CRITICAL_VIVA_QUESTIONS.md` for full set.) Key examples:
- Why is accuracy extremely high? (expected answer: synthetic labels and deterministic heuristics create an easy classification boundary; overfitting risk)
- Why choose Decision Tree and Random Forest? (explain interpretability, fast prototyping, and ensemble robustness)
- How do you compute confidence? (model.predict_proba and selecting highest class probability)
- Why use LabelEncoder vs OneHotEncoder? (space/time tradeoffs, tree-based models tolerate ordinal encoding, but potential issues exist)
- How does the per-prediction explanation work and its limitations? (baseline replacement delta; not SHAP; provides local, approximate insight)

**5. Expected Answers (summary)**
- Training / evaluation: discuss CV, holdout test, ROC-AUC, precision/recall tradeoffs, and how synthetic label generation affects metrics.
- API design: explain why synchronous training is acceptable for prototype but suggest background task queues (Celery, RQ, FastAPI background tasks) for production.
- Database: recommend `INTEGER PRIMARY KEY AUTOINCREMENT` for `id`, or make insertions idempotent on natural keys to avoid UNIQUE constraint errors.

**6. Missing Features**
- Use of model-agnostic explainability (SHAP) for accurate local explanations.
- Data versioning and provenance (DVC or MLflow) to track datasets and model versions.
- Automated unit tests for key preprocessing/model functions and integration tests for API endpoints.
- Background training jobs and model registry to allow safe hot-swap of models.
- Support for incremental training or online learning to adapt to drift.
- Better error handling and validation for CSV upload (detect duplicates, upsert semantics).

**7. Suggested Improvements**
- Replace baseline delta explanations with SHAP (TreeExplainer for tree models) and cache SHAP explainer for fast per-request explanations.
- Introduce a background worker for training and an endpoint to check training status (`/train-status`).
- Add schema migrations (Alembic) and change primary key to auto-increment. Ensure `crud.bulk_insert()` does upserts or ignores existing ids.
- Add robust categorical handling: map unseen categories to `Unknown` bucket and retrain or fall back to nearest categories.
- Add unit tests for `preprocess`, `preprocess_for_predict`, and `predict_eligibility`; add CI job that runs them.
- Add dataset split reproducibility and a reserved external evaluation set that isn't used for any hyperparameter choices.
- Add README sections: deployment checklist, scaling considerations, and model limitations.

**8. Marks (out of 100)**
- Problem scoping & novelty: 12/15
- Dataset & preprocessing: 12/15
- ML pipeline & evaluation: 14/20
- Explainability & visualization: 8/10
- API & backend design: 10/15
- Documentation & deliverables: 6/10
- Deployment & scalability readiness: 3/5
Total: 65/100

Rationale: The project demonstrates solid end-to-end engineering and reproducible artifacts, but relies heavily on synthetic data and has architectural limitations for production deployment. Strengths in engineering are weighed against the robustness and evaluation gaps expected in a final-year or placement-ready project.

---
Appendix: quick actionable checklist for improvements
- Stop synchronous training in request handlers; add background job.
- Add SHAP for local explanations and unit-test explanation outputs.
- Fix DB id handling and add migrations.
- Add a non-synthetic holdout set or collect small real samples.
- Add CI (tests + lint) and a brief CONTRIBUTING.md.
