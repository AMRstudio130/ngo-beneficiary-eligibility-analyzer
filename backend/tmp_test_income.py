import requests
API='http://localhost:8000'
values=[120000,500000,900000]
for v in values:
    payload={
        'age':30,
        'family_income':float(v),
        'family_members':3,
        'employment_status':'Employed',
        'education_level':'School',
        'disability_status':'No'
    }
    try:
        r=requests.post(f"{API}/predict", json=payload, timeout=10)
        print('income',v,'status',r.status_code)
        print(r.json())
    except Exception as e:
        print('income',v,'error',e)
