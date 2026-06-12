from pydantic import BaseModel, Field
from typing import Optional
from typing import List, Dict, Any

class BeneficiaryBase(BaseModel):
    applicant_name: str = Field(...)
    age: int = Field(..., ge=0)
    family_income: float = Field(..., ge=0)
    family_members: int = Field(..., ge=1)
    employment_status: str = Field(...)
    education_level: str = Field(...)
    disability_status: str = Field(...)

class BeneficiaryCreate(BeneficiaryBase):
    pass

class BeneficiaryUpdate(BeneficiaryBase):
    pass

class BeneficiaryOut(BeneficiaryBase):
    id: int
    eligibility_status: str

    class Config:
        orm_mode = True

class TrainResponse(BaseModel):
    message: str

class PredictRequest(BaseModel):
    age: int
    family_income: float
    family_members: int
    employment_status: str
    education_level: str
    disability_status: str

class PredictResponse(BaseModel):
    prediction: str
    confidence: float
    explanation: List[Dict[str, Any]] = Field(default_factory=list)
