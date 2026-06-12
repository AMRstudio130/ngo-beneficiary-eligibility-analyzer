import matplotlib
matplotlib.use('Agg')
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import os


def load_dataset(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def explore_and_save_charts(df: pd.DataFrame, out_dir: str = "../visualizations"):
    import matplotlib.pyplot as plt
    import seaborn as sns
    os.makedirs(out_dir, exist_ok=True)

    # Income distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(df['family_income'].dropna(), kde=True)
    plt.title('Income Distribution')
    path1 = os.path.join(out_dir, 'income_distribution.png')
    plt.savefig(path1)
    plt.close()

    # Eligibility distribution
    plt.figure(figsize=(6, 4))
    sns.countplot(x='eligibility_status', data=df)
    plt.title('Eligibility Distribution')
    path2 = os.path.join(out_dir, 'eligibility_distribution.png')
    plt.savefig(path2)
    plt.close()

    # Education distribution
    plt.figure(figsize=(8, 5))
    sns.countplot(x='education_level', data=df)
    plt.title('Education Distribution')
    path3 = os.path.join(out_dir, 'education_distribution.png')
    plt.savefig(path3)
    plt.close()

    return path1, path2, path3


def dataset_stats(df: pd.DataFrame, out_dir: str = "../reports"):
    """Compute basic dataset stats and save to a text file."""
    os.makedirs(out_dir, exist_ok=True)
    total = int(len(df))
    avg_income = float(df['family_income'].dropna().mean()) if total > 0 else 0.0
    eligible = int((df['eligibility_status'] == 'Eligible').sum())
    not_eligible = total - eligible

    stats = {
        'total_records': total,
        'average_family_income': avg_income,
        'eligible_count': eligible,
        'not_eligible_count': not_eligible,
    }

    out_path = os.path.join(out_dir, 'dataset_stats.txt')
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(f"Total Records: {total}\n")
        f.write(f"Average Family Income: {avg_income:.2f}\n")
        f.write(f"Eligible Count: {eligible}\n")
        f.write(f"Non-Eligible Count: {not_eligible}\n")

    return stats, out_path


def preprocess(df: pd.DataFrame, fit_encoders: bool = True, encoders_path: str = "../trained_model/label_encoders.pkl"):
    df = df.copy()
    # Missing values
    df = df.dropna()
    # Duplicates
    df = df.drop_duplicates()

    # Label encoding for categorical
    categorical = ['employment_status', 'education_level', 'disability_status']
    encoders = {}
    for col in categorical:
        le = LabelEncoder()
        if fit_encoders:
            df[col] = le.fit_transform(df[col])
            encoders[col] = le
        else:
            encoders = joblib.load(encoders_path)
            df[col] = encoders[col].transform(df[col])

    # Map eligibility to binary
    df['eligibility_label'] = df['eligibility_status'].map({'Eligible': 1, 'Not Eligible': 0})

    # Scaling numeric features
    scaler = StandardScaler()
    numeric = ['age', 'family_income', 'family_members']
    df[numeric] = scaler.fit_transform(df[numeric])

    if fit_encoders:
        os.makedirs(os.path.dirname(encoders_path), exist_ok=True)
        joblib.dump(encoders, encoders_path)
        # save scaler
        scaler_path = os.path.join(os.path.dirname(encoders_path), 'scaler.pkl')
        joblib.dump(scaler, scaler_path)

    return df, encoders


def preprocess_for_predict(data: dict, encoders_path: str = "trained_model/label_encoders.pkl") -> pd.DataFrame:
    """Prepare a single record for prediction."""
    df = pd.DataFrame([data])
    encoders = joblib.load(encoders_path)
    for col in ['employment_status', 'education_level', 'disability_status']:
        df[col] = encoders[col].transform(df[col])
    # load scaler
    scaler_path = os.path.join(os.path.dirname(encoders_path), 'scaler.pkl')
    if os.path.exists(scaler_path):
        scaler = joblib.load(scaler_path)
        numeric = ['age', 'family_income', 'family_members']
        df[numeric] = scaler.transform(df[numeric])

    return df
