# System Architecture

Overview:
- Modular Python application with clear separation of concerns.
  - `backend/`: FastAPI service, database models, ML pipeline, preprocessing.
  - `dataset/`: Generated datasets (CSV).
  - `trained_model/`: Persisted ML artifacts (model, encoders, scaler).
  - `visualizations/`: Saved charts from data exploration.
  - `dashboard/`: Streamlit UI for analytics and live prediction.
  - `reports/`: Human-readable evaluation and dataset stats.

Design principles:
- Layered architecture: API layer (FastAPI) -> Service layer (ml_model, preprocessing) -> Persistence (SQLite via SQLAlchemy).
- Reusable components: preprocessing functions, ML model loader, CRUD operations.
- Configuration via relative paths in `backend/` with environment override possible.
- Logging and exception handling used in endpoints (FastAPI returns proper status codes).

Scalability:
- Stateless API endpoints; model artifacts can be loaded into scalable workers.
- SQLite is used for local demo; swap to PostgreSQL for production.
- ML training is synchronous in the current implementation; schedule long-running training jobs in background workers (Celery/RQ) for production.

Security:
- Input validation via Pydantic schemas.
- CSV upload validates required columns.
- For production: add authentication, HTTPS, rate limiting, and input sanitization.
