import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from backend.ml_model import predict_eligibility
print(predict_eligibility(34, 5000, 4, 'Unemployed', 'School', 'No'))
