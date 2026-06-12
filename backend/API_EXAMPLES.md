# API Examples

Base URL: http://localhost:8000

## GET /beneficiaries
Request:
```
GET /beneficiaries
```
Response (200):
```json
[
  {
    "id": 1,
    "applicant_name": "Aarav Kumar",
    "age": 32,
    "family_income": 85000.0,
    "family_members": 4,
    "employment_status": "Unemployed",
    "education_level": "School",
    "disability_status": "No",
    "eligibility_status": "Eligible"
  }
]
```

## GET /beneficiaries/{id}
Request:
```
GET /beneficiaries/1
```
Response (200):
```json
{
  "id": 1,
  "applicant_name": "Aarav Kumar",
  "age": 32,
  "family_income": 85000.0,
  "family_members": 4,
  "employment_status": "Unemployed",
  "education_level": "School",
  "disability_status": "No",
  "eligibility_status": "Eligible"
}
```

## POST /beneficiaries
Request:
```json
POST /beneficiaries
{
  "applicant_name": "Neha Sharma",
  "age": 29,
  "family_income": 60000,
  "family_members": 3,
  "employment_status": "Employed",
  "education_level": "Undergraduate",
  "disability_status": "No"
}
```
Response (201):
```json
{
  "id": 123,
  "applicant_name": "Neha Sharma",
  "age": 29,
  "family_income": 60000.0,
  "family_members": 3,
  "employment_status": "Employed",
  "education_level": "Undergraduate",
  "disability_status": "No",
  "eligibility_status": "Not Eligible"
}
```

## PUT /beneficiaries/{id}
Request:
```
PUT /beneficiaries/123
{
  "applicant_name": "Neha Sharma",
  "age": 29,
  "family_income": 45000,
  "family_members": 4,
  "employment_status": "Unemployed",
  "education_level": "Undergraduate",
  "disability_status": "No"
}
```
Response (200):
```json
{ /* updated beneficiary object, including recalculated eligibility_status */ }
```

## DELETE /beneficiaries/{id}
Request:
```
DELETE /beneficiaries/123
```
Response (204): empty body

## POST /train
Request:
```
POST /train
```
Response (200):
```json
{
  "model_path": "trained_model/eligibility_model.pkl",
  "metrics": { "results": [...], "best": { ... }, "report_path": "reports/model_evaluation.txt" }
}
```

## POST /predict
Request:
```
POST /predict
{
  "age": 30,
  "family_income": 90000,
  "family_members": 4,
  "employment_status": "Unemployed",
  "education_level": "School",
  "disability_status": "No"
}
```
Response (200):
```json
{
  "prediction": "Eligible",
  "confidence": 0.87
}
```

## POST /upload-csv
Request: multipart/form-data file upload of CSV with required columns.
Response (200):
```json
{ "inserted": 5000 }
```

## GET /analytics
Request:
```
GET /analytics
```
Response (200):
```json
{
  "total_records": 5000,
  "average_family_income": 123456.78,
  "eligible_count": 2500,
  "not_eligible_count": 2500
}
```

## GET /model-metrics
Request:
```
GET /model-metrics
```
Response (200):
```json
{ "results": [...], "best": { ... } }
```
