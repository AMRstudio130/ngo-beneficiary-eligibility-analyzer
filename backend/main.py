import os
from fastapi import FastAPI, HTTPException, UploadFile, File, Depends
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session
import pandas as pd
import io
import joblib

from . import models, schemas, crud, ml_model
from .database import SessionLocal, engine, init_db
from .models import Base

app = FastAPI(title='NGO Beneficiary Eligibility Analyzer')

# initialize DB
init_db(Base)

# dependency
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@app.get('/beneficiaries', response_model=list[schemas.BeneficiaryOut])
def list_beneficiaries(skip: int = 0, limit: int = 100, db: Session = Depends(get_db)):
    return crud.get_beneficiaries(db, skip=skip, limit=limit)


@app.get('/beneficiaries/{beneficiary_id}', response_model=schemas.BeneficiaryOut)
def get_beneficiary(beneficiary_id: int, db: Session = Depends(get_db)):
    obj = crud.get_beneficiary(db, beneficiary_id)
    if not obj:
        raise HTTPException(status_code=404, detail='Beneficiary not found')
    return obj


@app.post('/beneficiaries', response_model=schemas.BeneficiaryOut, status_code=201)
def create_beneficiary(b: schemas.BeneficiaryCreate, db: Session = Depends(get_db)):
    # predict eligibility
    try:
        res = ml_model.predict_eligibility(b.age, b.family_income, b.family_members, b.employment_status, b.education_level, b.disability_status)
        eligibility = res['prediction']
    except Exception:
        eligibility = 'Not Eligible'
    obj = crud.create_beneficiary(db, b, eligibility)
    return obj


@app.put('/beneficiaries/{beneficiary_id}', response_model=schemas.BeneficiaryOut)
def update_beneficiary(beneficiary_id: int, updates: schemas.BeneficiaryUpdate, db: Session = Depends(get_db)):
    obj = crud.get_beneficiary(db, beneficiary_id)
    if not obj:
        raise HTTPException(status_code=404, detail='Beneficiary not found')
    try:
        res = ml_model.predict_eligibility(updates.age, updates.family_income, updates.family_members, updates.employment_status, updates.education_level, updates.disability_status)
        eligibility = res['prediction']
    except Exception:
        eligibility = obj.eligibility_status
    return crud.update_beneficiary(db, obj, updates, eligibility)


@app.delete('/beneficiaries/{beneficiary_id}', status_code=204)
def delete_beneficiary(beneficiary_id: int, db: Session = Depends(get_db)):
    obj = crud.get_beneficiary(db, beneficiary_id)
    if not obj:
        raise HTTPException(status_code=404, detail='Beneficiary not found')
    crud.delete_beneficiary(db, obj)
    return JSONResponse(status_code=204, content={})


@app.post('/train')
def train_endpoint():
    res = ml_model.train_models()
    return res


@app.post('/predict', response_model=schemas.PredictResponse)
def predict_endpoint(r: schemas.PredictRequest):
    try:
        res = ml_model.predict_eligibility(r.age, r.family_income, r.family_members, r.employment_status, r.education_level, r.disability_status)
        return schemas.PredictResponse(**res)
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post('/upload-csv')
def upload_csv(file: UploadFile = File(...), db: Session = Depends(get_db)):
    content = file.file.read()
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f'Invalid CSV: {e}')

    required = ['applicant_name','age','family_income','family_members','employment_status','education_level','disability_status','eligibility_status']
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise HTTPException(status_code=400, detail=f'Missing columns: {missing}')

    records = df.to_dict(orient='records')
    # assign ids automatically
    # convert rows to expected types and validate
    cleaned = []
    for idx, row in enumerate(records, start=1):
        try:
            cleaned.append({
                'id': row.get('id', None),
                'applicant_name': str(row['applicant_name']),
                'age': int(row['age']),
                'family_income': float(row['family_income']),
                'family_members': int(row['family_members']),
                'employment_status': str(row['employment_status']),
                'education_level': str(row['education_level']),
                'disability_status': str(row['disability_status']),
                'eligibility_status': str(row['eligibility_status']),
            })
        except Exception as e:
            raise HTTPException(status_code=400, detail=f'Row {idx} invalid: {e}')

    # insert into DB
    inserted = 0
    try:
        inserted = crud.bulk_insert(db, cleaned)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f'Database insert failed: {e}')

    return {'inserted': inserted}


@app.get('/analytics')
def analytics(db: Session = Depends(get_db)):
    allb = crud.get_beneficiaries(db, skip=0, limit=1000000)
    import statistics
    total = len(allb)
    avg_income = statistics.mean([b.family_income for b in allb]) if total>0 else 0
    eligible = len([b for b in allb if b.eligibility_status=='Eligible'])
    not_eligible = total - eligible
    return {'total_records': total, 'average_family_income': avg_income, 'eligible_count': eligible, 'not_eligible_count': not_eligible}


@app.get('/model-metrics')
def model_metrics():
    m = ml_model.load_metrics()
    if not m:
        raise HTTPException(status_code=404, detail='No metrics available')
    return m


@app.get('/health')
def health():
    return {'status': 'ok'}
