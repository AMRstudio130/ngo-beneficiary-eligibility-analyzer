import random
import os
import sys
# ensure project root is on path so `backend` package can be imported
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from backend import ml_model


def random_sample():
    employment = ['Employed', 'Unemployed', 'Self-Employed']
    education = ['School', 'Diploma', 'Undergraduate', 'Postgraduate']
    disability = ['Yes', 'No']
    sample = {
        'age': random.randint(18, 70),
        'family_income': round(random.uniform(30000, 1000000), 2),
        'family_members': random.randint(1, 10),
        'employment_status': random.choice(employment),
        'education_level': random.choice(education),
        'disability_status': random.choice(disability),
    }
    return sample


def run_tests(n=20):
    model = ml_model.load_model()
    if model is None:
        print('No trained model found. Please run training first (POST /train or ml_model.train_models()).')
        return

    for i in range(n):
        s = random_sample()
        res = ml_model.predict_eligibility(**s)
        print(f"Sample {i+1}: input={s} => prediction={res['prediction']}, confidence={res['confidence']:.4f}")


if __name__ == '__main__':
    run_tests(20)
