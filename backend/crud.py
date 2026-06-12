from sqlalchemy.orm import Session
from . import models, schemas


def get_beneficiary(db: Session, beneficiary_id: int):
    return db.query(models.Beneficiary).filter(models.Beneficiary.id == beneficiary_id).first()


def get_beneficiaries(db: Session, skip: int = 0, limit: int = 100):
    return db.query(models.Beneficiary).offset(skip).limit(limit).all()


def create_beneficiary(db: Session, beneficiary: schemas.BeneficiaryCreate, eligibility_status: str):
    db_obj = models.Beneficiary(
        applicant_name=beneficiary.applicant_name,
        age=beneficiary.age,
        family_income=beneficiary.family_income,
        family_members=beneficiary.family_members,
        employment_status=beneficiary.employment_status,
        education_level=beneficiary.education_level,
        disability_status=beneficiary.disability_status,
        eligibility_status=eligibility_status,
    )
    db.add(db_obj)
    db.commit()
    db.refresh(db_obj)
    return db_obj


def update_beneficiary(db: Session, db_obj: models.Beneficiary, updates: schemas.BeneficiaryUpdate, eligibility_status: str):
    for field, value in updates.dict().items():
        setattr(db_obj, field, value)
    db_obj.eligibility_status = eligibility_status
    db.add(db_obj)
    db.commit()
    db.refresh(db_obj)
    return db_obj


def delete_beneficiary(db: Session, db_obj: models.Beneficiary):
    db.delete(db_obj)
    db.commit()
    return True


def bulk_insert(db: Session, rows: list):
    objs = [models.Beneficiary(**r) for r in rows]
    db.bulk_save_objects(objs)
    db.commit()
    return len(objs)
