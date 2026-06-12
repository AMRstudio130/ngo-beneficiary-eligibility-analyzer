import streamlit as st
import requests
import pandas as pd
from PIL import Image

API = st.sidebar.text_input('API Base URL', value='http://localhost:8000')

st.title('NGO Beneficiary Eligibility Analyzer')

# Analytics
if st.button('Refresh Analytics'):
    try:
        r = requests.get(f"{API}/analytics")
        r.raise_for_status()
        data = r.json()
        st.metric('Total Applicants', data['total_records'])
        st.metric('Eligible Applicants', data['eligible_count'])
        st.metric('Non Eligible', data['not_eligible_count'])
        st.metric('Average Income', f"{data['average_family_income']:.2f}")
    except Exception as e:
        st.error(f'Failed to fetch analytics: {e}')

st.markdown('---')

st.header('Predict Eligibility')
with st.form('predict'):
    name = st.text_input('Applicant Name')
    age = st.number_input('Age', 18, 70, 30)
    family_income = st.number_input('Family Income', 30000.0, 1000000.0, 100000.0)
    family_members = st.number_input('Family Members', 1, 10, 3)
    employment_status = st.selectbox('Employment Status', ['Employed','Unemployed','Self-Employed'])
    education_level = st.selectbox('Education Level', ['School','Diploma','Undergraduate','Postgraduate'])
    disability_status = st.selectbox('Disability Status', ['Yes','No'])
    submitted = st.form_submit_button('Predict')
    if submitted:
        payload = {
            'age': int(age),
            'family_income': float(family_income),
            'family_members': int(family_members),
            'employment_status': employment_status,
            'education_level': education_level,
            'disability_status': disability_status,
        }
        try:
            r = requests.post(f"{API}/predict", json=payload)
            r.raise_for_status()
            out = r.json()
            st.success(f"Prediction: {out['prediction']} (confidence {out['confidence']:.2f})")
        except Exception as e:
            st.error(f'Prediction failed: {e}')

st.markdown('---')

st.header('Visualizations')
cols = st.columns(3)
try:
    for i, img in enumerate(['visualizations/income_distribution.png','visualizations/eligibility_distribution.png','visualizations/education_distribution.png']):
        try:
            im = Image.open(img)
            cols[i].image(im, use_column_width=True)
        except Exception:
            cols[i].write('No image')
except Exception:
    st.write('No visualizations found')

st.markdown('---')

st.header('Model Metrics')
try:
    r = requests.get(f"{API}/model-metrics")
    if r.status_code == 200:
        m = r.json()
        df = pd.DataFrame(m.get('results', []))

        # Define expected simple metric names and try to map from available keys
        expected = ['accuracy', 'precision', 'recall', 'f1']
        col_map = {}
        found = []
        for metric in expected:
            if metric in df.columns:
                col_map[metric] = metric
                found.append(metric)
            elif f'test_{metric}' in df.columns:
                col_map[metric] = f'test_{metric}'
                found.append(metric)
            elif f'cv_{metric}' in df.columns:
                col_map[metric] = f'cv_{metric}'
                found.append(metric)

        display_cols = ['algorithm']
        for metric in expected:
            mapped = col_map.get(metric)
            if mapped:
                display_cols.append(mapped)

        if len(display_cols) > 1:
            # show mapped columns but rename headers to friendly names
            disp = df[display_cols].copy()
            rename_map = {col_map[k]: k for k in col_map}
            disp = disp.rename(columns=rename_map)
            st.dataframe(disp)
        else:
            st.warning('Model metrics are available but do not contain expected accuracy/precision/recall/f1 fields. Showing raw metrics table instead.')
            st.dataframe(df)

        st.write('Best model:')
        st.json(m.get('best', {}))
    else:
        st.write('No model metrics available. Train model using the API /train')
except Exception as e:
    st.error(f'Could not fetch model metrics: {e}')
