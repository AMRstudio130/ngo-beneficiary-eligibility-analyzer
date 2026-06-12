import requests, json
BASE='http://127.0.0.1:8000'

def do_get(path):
    print(f'--- GET {path} ---')
    r = requests.get(BASE+path, timeout=60)
    print('Status:', r.status_code)
    try:
        print(json.dumps(r.json(), indent=2))
    except Exception:
        print(r.text)

def do_post(path, data=None):
    print(f'--- POST {path} ---')
    r = requests.post(BASE+path, json=data, timeout=300)
    print('Status:', r.status_code)
    try:
        print(json.dumps(r.json(), indent=2))
    except Exception:
        print(r.text)

if __name__=='__main__':
    do_get('/health')
    do_get('/beneficiaries')
    sample = {
        "age": 25,
        "family_income": 100000,
        "family_members": 6,
        "employment_status": "Unemployed",
        "education_level": "School",
        "disability_status": "No"
    }
    do_post('/predict', sample)
    do_get('/model-metrics')
    # train may retrain; run it and wait
    do_post('/train')
    do_get('/analytics')
