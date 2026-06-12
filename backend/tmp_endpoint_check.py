import requests
import json

BASE='http://127.0.0.1:8000'
headers={'Content-Type':'application/json'}

def call(path, method='get', json_data=None):
    url = BASE+path
    try:
        if method=='get':
            r = requests.get(url, timeout=30)
        else:
            r = requests.post(url, json=json_data, timeout=300)
        print(f"{method.upper()} {path} -> {r.status_code}")
        try:
            print(json.dumps(r.json(), indent=2))
        except Exception:
            print(r.text[:1000])
    except Exception as e:
        print(f"ERROR calling {path}: {e}")

if __name__=='__main__':
    call('/health')
    call('/beneficiaries')
    sample = {
        "age": 25,
        "family_income": 100000,
        "family_members": 6,
        "employment_status": "Unemployed",
        "education_level": "School",
        "disability_status": "No"
    }
    call('/predict', method='post', json_data=sample)
    call('/model-metrics')
    # call /train (may take time)
    call('/train', method='post')
    call('/analytics')
