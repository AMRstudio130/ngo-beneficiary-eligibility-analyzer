import csv
import random
import os
from statistics import mean

N = 5000

# Realistic Indian first and last names
first_names = [
    "Aarav","Vivaan","Aditya","Vihaan","Arjun","Ishaan","Sai","Rahul","Rohit","Saurabh",
    "Priya","Aisha","Ananya","Sanya","Neha","Pooja","Kavya","Sneha","Divya","Ritika"
]
last_names = [
    "Kumar","Sharma","Singh","Patel","Reddy","Iyer","Gupta","Khan","Mehta","Joshi",
    "Nair","Nath","Bhat","Chowdhury","Desai","Malhotra","Rao","Shetty","Verma","Varma"
]

employment = ["Employed", "Unemployed", "Self-Employed"]
education = ["School", "Diploma", "Undergraduate", "Postgraduate"]
disability = ["Yes", "No"]

OUT = os.path.join(os.path.dirname(__file__), '..', 'dataset')
os.makedirs(OUT, exist_ok=True)
CSV_PATH = os.path.join(OUT, 'beneficiaries.csv')


def compute_eligibility(family_income, employment_status, family_members, disability_status, education_level):
    """Heuristic scoring to determine eligibility. Higher score -> more likely eligible."""
    score = 0
    # lower income -> higher score
    if family_income < 100000:  # <100k INR
        score += 3
    elif family_income < 300000:
        score += 2
    elif family_income < 600000:
        score += 1

    # unemployment
    if employment_status == 'Unemployed':
        score += 2
    elif employment_status == 'Self-Employed':
        score += 1

    # large family
    if family_members >= 6:
        score += 2
    elif family_members >= 4:
        score += 1

    # disability
    if disability_status == 'Yes':
        score += 2

    # low education increases likelihood
    if education_level == 'School':
        score += 1

    return score


def generate_row(i):
    name = f"{random.choice(first_names)} {random.choice(last_names)}"
    age = random.randint(18, 70)
    # income uniform-ish but skewed towards lower incomes
    family_income = round(random.triangular(30000, 1000000, 150000), 2)
    family_members = random.randint(1, 10)
    employment_status = random.choices(employment, weights=[0.5, 0.3, 0.2])[0]
    education_level = random.choices(education, weights=[0.4, 0.25, 0.25, 0.1])[0]
    disability_status = random.choices(disability, weights=[0.12, 0.88])[0]

    score = compute_eligibility(family_income, employment_status, family_members, disability_status, education_level)
    # threshold tuned to obtain roughly balanced classes; we'll adjust later
    eligibility_status = 'Eligible' if score >= 3 else 'Not Eligible'

    return {
        'id': i,
        'applicant_name': name,
        'age': age,
        'family_income': family_income,
        'family_members': family_members,
        'employment_status': employment_status,
        'education_level': education_level,
        'disability_status': disability_status,
        'eligibility_status': eligibility_status,
    }


def generate_csv(n=N):
    # generate records
    rows = [generate_row(i) for i in range(1, n + 1)]

    # check balance
    eligible_count = sum(1 for r in rows if r['eligibility_status'] == 'Eligible')
    perc = eligible_count / len(rows)

    # target between 45% and 55%
    target_low = 0.45
    target_high = 0.55

    # If unbalanced, flip some labels to reach target
    if perc < target_low:
        # need more eligible -> flip some Not Eligible to Eligible starting from most needy (lowest income)
        not_eligible = [r for r in rows if r['eligibility_status'] == 'Not Eligible']
        not_eligible.sort(key=lambda x: x['family_income'])
        need = int(target_low * n) - eligible_count
        for r in not_eligible[:max(0, need)]:
            r['eligibility_status'] = 'Eligible'
    elif perc > target_high:
        # too many eligible -> flip some Eligible to Not Eligible starting from highest income
        eligible = [r for r in rows if r['eligibility_status'] == 'Eligible']
        eligible.sort(key=lambda x: x['family_income'], reverse=True)
        need = eligible_count - int(target_high * n)
        for r in eligible[:max(0, need)]:
            r['eligibility_status'] = 'Not Eligible'

    # final stats
    eligible_count = sum(1 for r in rows if r['eligibility_status'] == 'Eligible')
    avg_income = mean([r['family_income'] for r in rows])

    # write CSV
    with open(CSV_PATH, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['id', 'applicant_name', 'age', 'family_income', 'family_members', 'employment_status', 'education_level', 'disability_status', 'eligibility_status'])
        writer.writeheader()
        writer.writerows(rows)

    return CSV_PATH


if __name__ == '__main__':
    path = generate_csv()
    print('Generated', path)
