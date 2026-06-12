from fastapi.testclient import TestClient
from backend.main import app
import os

client = TestClient(app)

ROOT = os.path.dirname(os.path.dirname(__file__))
CSV_PATH = os.path.join(ROOT, 'dataset', 'beneficiaries.csv')


def test_health():
    r = client.get('/health')
    print('GET /health', r.status_code, r.json())


def test_model_metrics():
    r = client.get('/model-metrics')
    print('GET /model-metrics', r.status_code)
    if r.status_code == 200:
        print(r.json())


def test_train():
    r = client.post('/train')
    print('POST /train', r.status_code)
    print(r.json())


def test_upload_csv():
    with open(CSV_PATH, 'rb') as f:
        files = {'file': ('beneficiaries.csv', f, 'text/csv')}
        r = client.post('/upload-csv', files=files)
    print('POST /upload-csv', r.status_code, r.json())


def test_crud_and_predict():
    payload = {
        'applicant_name': 'Test User',
        'age': 30,
        'family_income': 50000.0,
        'family_members': 4,
        'employment_status': 'Unemployed',
        'education_level': 'School',
        'disability_status': 'No'
    }
    r = client.post('/beneficiaries', json=payload)
    print('POST /beneficiaries', r.status_code, r.json())
    b = r.json()
    bid = b['id']

    r = client.get(f'/beneficiaries/{bid}')
    print('GET /beneficiaries/{id}', r.status_code, r.json())

    payload['family_income'] = 40000.0
    r = client.put(f'/beneficiaries/{bid}', json=payload)
    print('PUT /beneficiaries/{id}', r.status_code, r.json())

    pred_payload = {
        'age': 30,
        'family_income': 40000.0,
        'family_members': 4,
        'employment_status': 'Unemployed',
        'education_level': 'School',
        'disability_status': 'No'
    }
    r = client.post('/predict', json=pred_payload)
    print('POST /predict', r.status_code, r.json())

    r = client.delete(f'/beneficiaries/{bid}')
    print('DELETE /beneficiaries/{id}', r.status_code)


def test_analytics():
    r = client.get('/analytics')
    print('GET /analytics', r.status_code, r.json())


if __name__ == '__main__':
    test_health()
    test_model_metrics()
    test_train()
    test_upload_csv()
    test_crud_and_predict()
    test_analytics()
