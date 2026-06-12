# API Documentation

Base URL: `http://localhost:8000`

Endpoints:

- `GET /health` — Service health check. Returns `{status: 'ok'}`.

- `GET /beneficiaries` — List beneficiaries (supports `skip` and `limit` query params).
  - Response: list of beneficiary objects.

- `GET /beneficiaries/{id}` — Retrieve a beneficiary by id.

- `POST /beneficiaries` — Create a beneficiary.
  - Body: `applicant_name, age, family_income, family_members, employment_status, education_level, disability_status`
  - Response: created object including `eligibility_status` predicted by the model.

- `PUT /beneficiaries/{id}` — Update beneficiary data; eligibility recalculated.

- `DELETE /beneficiaries/{id}` — Delete beneficiary.

- `POST /train` — Train models on `dataset/beneficiaries.csv`. Returns trained model path and metrics.

- `POST /predict` — Predict eligibility for a given applicant.
  - Body: `age, family_income, family_members, employment_status, education_level, disability_status`
  - Response: `prediction` and `confidence`.

- `POST /upload-csv` — Upload a CSV with required columns and bulk insert into the DB.
  - Required columns: `applicant_name, age, family_income, family_members, employment_status, education_level, disability_status, eligibility_status`.

- `GET /analytics` — Returns dataset analytics: total_records, average_family_income, eligible_count, not_eligible_count.

- `GET /model-metrics` — Returns saved model metrics and best model summary.

Notes:
- OpenAPI docs automatically available at `/docs` and `/openapi.json` when running the server.
- Use `uvicorn backend.main:app --reload` to start the server locally.
