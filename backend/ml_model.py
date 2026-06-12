import os
import pandas as pd
import joblib
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
from sklearn.inspection import permutation_importance
import matplotlib.pyplot as plt
from .preprocessing import preprocess, explore_and_save_charts

TRAINED_DIR = os.path.join(os.path.dirname(__file__), '..', 'trained_model')
VIS_DIR = os.path.join(os.path.dirname(__file__), '..', 'visualizations')

os.makedirs(TRAINED_DIR, exist_ok=True)
os.makedirs(VIS_DIR, exist_ok=True)


def train_models(csv_path: str = None):
    # Resolve dataset path relative to project root if not provided
    if csv_path is None:
        csv_path = os.path.join(os.path.dirname(__file__), '..', 'dataset', 'beneficiaries.csv')
    csv_path = os.path.abspath(csv_path)
    df = pd.read_csv(csv_path)
    # exploration charts
    explore_and_save_charts(df, out_dir=VIS_DIR)

    df_proc, encoders = preprocess(df, fit_encoders=True, encoders_path=os.path.join(TRAINED_DIR, 'label_encoders.pkl'))

    X = df_proc[['age', 'family_income', 'family_members', 'employment_status', 'education_level', 'disability_status']]
    y = df_proc['eligibility_label']

    # split holdout test set
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    results = []

    models = [
        ('Decision Tree', DecisionTreeClassifier(random_state=42)),
        ('Random Forest', RandomForestClassifier(n_estimators=100, random_state=42)),
    ]

    # K-Fold CV (5-fold) on training set
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    comparison = {}
    for name, clf in models:
        all_y_true = []
        all_y_pred = []
        all_y_prob = []
        for train_idx, val_idx in skf.split(X_train, y_train):
            X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
            clf.fit(X_tr, y_tr)
            pred = clf.predict(X_val)
            prob = clf.predict_proba(X_val)[:, 1]
            all_y_true.extend(y_val.tolist())
            all_y_pred.extend(pred.tolist())
            all_y_prob.extend(prob.tolist())

        acc = accuracy_score(all_y_true, all_y_pred)
        prec = precision_score(all_y_true, all_y_pred, zero_division=0)
        rec = recall_score(all_y_true, all_y_pred, zero_division=0)
        f1s = f1_score(all_y_true, all_y_pred, zero_division=0)

        # evaluate on holdout test set as well
        clf.fit(X_train, y_train)
        test_pred = clf.predict(X_test)
        test_prob = clf.predict_proba(X_test)[:, 1]
        cm = confusion_matrix(y_test, test_pred).tolist()

        metrics = {
            'algorithm': name,
            'cv_accuracy': acc,
            'cv_precision': prec,
            'cv_recall': rec,
            'cv_f1': f1s,
            'test_accuracy': accuracy_score(y_test, test_pred),
            'test_precision': precision_score(y_test, test_pred, zero_division=0),
            'test_recall': recall_score(y_test, test_pred, zero_division=0),
            'test_f1': f1_score(y_test, test_pred, zero_division=0),
            'roc_auc': float(auc(*roc_curve(y_test, test_prob)[:2])),
            'confusion_matrix': cm,
        }

        results.append((clf, metrics))
        comparison[name] = metrics

    # choose best by test accuracy
    best_model, best_metrics = max(results, key=lambda x: x[1]['test_accuracy'])

    # persist best model and metrics
    model_path = os.path.join(TRAINED_DIR, 'eligibility_model.pkl')
    metrics_path = os.path.join(TRAINED_DIR, 'model_metrics.pkl')
    joblib.dump(best_model, model_path)
    joblib.dump({'results': [m for _, m in results], 'best': best_metrics}, metrics_path)

    # write human-readable evaluation report and include dataset stats
    reports_dir = os.path.join(os.path.dirname(__file__), '..', 'reports')
    os.makedirs(reports_dir, exist_ok=True)
    try:
        from .preprocessing import dataset_stats
        stats, _ = dataset_stats(df, out_dir=reports_dir)
    except Exception:
        stats = {}

    report_path = os.path.join(reports_dir, 'model_evaluation.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('Model Evaluation Report\n')
        f.write('=======================\n\n')
        for _, m in results:
            f.write(f"Algorithm: {m['algorithm']}\n")
            f.write(f"CV Accuracy: {m.get('cv_accuracy', m.get('accuracy', 0)):.4f}\n")
            f.write(f"CV Precision: {m.get('cv_precision', 0):.4f}\n")
            f.write(f"CV Recall: {m.get('cv_recall', 0):.4f}\n")
            f.write(f"CV F1 Score: {m.get('cv_f1', 0):.4f}\n")
            f.write(f"Test Accuracy: {m.get('test_accuracy', 0):.4f}\n")
            f.write(f"Test Precision: {m.get('test_precision', 0):.4f}\n")
            f.write(f"Test Recall: {m.get('test_recall', 0):.4f}\n")
            f.write(f"Test F1 Score: {m.get('test_f1', 0):.4f}\n")
            f.write(f"ROC AUC: {m.get('roc_auc', 'N/A')}\n")
            f.write(f"Confusion Matrix: {m['confusion_matrix']}\n\n")
        f.write('Best Model:\n')
        f.write(str(best_metrics) + '\n\n')
        f.write('Dataset Stats:\n')
        for k, v in stats.items():
            f.write(f"{k}: {v}\n")

    # Feature importance and visualizations
    try:
        os.makedirs(VIS_DIR, exist_ok=True)
        feature_names = X.columns.tolist()

        # Feature importances from best model
        if hasattr(best_model, 'feature_importances_'):
            importances = best_model.feature_importances_
            fi = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)
            fi_path = os.path.join(VIS_DIR, 'feature_importance.png')
            plt.figure(figsize=(8, 5))
            names = [n for n, _ in fi]
            vals = [v for _, v in fi]
            plt.barh(names[::-1], vals[::-1])
            plt.title('Feature Importances')
            plt.tight_layout()
            plt.savefig(fi_path)
            plt.close()

        # ROC curves for each model
        roc_path = os.path.join(VIS_DIR, 'roc_comparison.png')
        plt.figure(figsize=(8, 6))
        for clf, m in results:
            name = m['algorithm']
            # compute ROC on test set
            probs = clf.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, probs)
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc:.3f})")
        plt.plot([0, 1], [0, 1], 'k--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Comparison')
        plt.legend(loc='lower right')
        plt.savefig(roc_path)
        plt.close()

        # Confusion matrices saved per model
        for clf, m in results:
            cm = np.array(m['confusion_matrix'])
            plt.figure(figsize=(4, 4))
            plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
            plt.title(f"Confusion Matrix - {m['algorithm']}")
            plt.colorbar()
            ticks = np.arange(2)
            plt.xticks(ticks, ['Not Eligible', 'Eligible'])
            plt.yticks(ticks, ['Not Eligible', 'Eligible'])
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    plt.text(j, i, cm[i, j], ha='center', va='center', color='white' if cm[i, j] > cm.max()/2 else 'black')
            plt.ylabel('True label')
            plt.xlabel('Predicted label')
            cm_path = os.path.join(VIS_DIR, f"confusion_{m['algorithm'].replace(' ','_')}.png")
            plt.tight_layout()
            plt.savefig(cm_path)
            plt.close()

        # Model comparison bar chart
        comp_path = os.path.join(VIS_DIR, 'model_comparison.png')
        metrics_to_plot = ['test_accuracy', 'test_precision', 'test_recall', 'test_f1']
        names = [m['algorithm'] for _, m in results]
        vals = {metric: [m[metric] for _, m in results] for metric in metrics_to_plot}
        x = np.arange(len(names))
        width = 0.18
        plt.figure(figsize=(10, 6))
        for i, metric in enumerate(metrics_to_plot):
            plt.bar(x + i*width, vals[metric], width, label=metric)
        plt.xticks(x + width*1.5, names)
        plt.ylim(0, 1.05)
        plt.legend()
        plt.title('Model Comparison')
        plt.tight_layout()
        plt.savefig(comp_path)
        plt.close()

        # permutation importance on best model using test set
        try:
            r = permutation_importance(best_model, X_test, y_test, n_repeats=10, random_state=42)
            perm = sorted(zip(feature_names, r.importances_mean), key=lambda x: x[1], reverse=True)
            perm_path = os.path.join(VIS_DIR, 'permutation_importance.png')
            plt.figure(figsize=(8,5))
            names = [p[0] for p in perm]
            vals = [p[1] for p in perm]
            plt.barh(names[::-1], vals[::-1])
            plt.title('Permutation Importances')
            plt.tight_layout()
            plt.savefig(perm_path)
            plt.close()
        except Exception:
            pass

        # save feature stats (median/mode) for explainability
        feature_stats = {}
        for col in X.columns:
            if col in ['age','family_income','family_members']:
                feature_stats[col] = float(df[col].median())
            else:
                feature_stats[col] = df[col].mode().iloc[0]
        joblib.dump({'feature_stats': feature_stats, 'feature_names': feature_names}, os.path.join(TRAINED_DIR, 'feature_stats.pkl'))
    except Exception as e:
        print('Visualization generation failed:', e)

    return {'model_path': model_path, 'metrics': {'results': [m for _, m in results], 'best': best_metrics, 'report_path': report_path}}


def load_model():
    model_path = os.path.join(TRAINED_DIR, 'eligibility_model.pkl')
    if os.path.exists(model_path):
        return joblib.load(model_path)
    return None


def load_metrics():
    metrics_path = os.path.join(TRAINED_DIR, 'model_metrics.pkl')
    if os.path.exists(metrics_path):
        return joblib.load(metrics_path)
    return None


def predict_eligibility(age, family_income, family_members, employment_status, education_level, disability_status):
    from .preprocessing import preprocess_for_predict
    model = load_model()
    if model is None:
        raise RuntimeError('Model not trained yet')

    raw = {
        'age': age,
        'family_income': family_income,
        'family_members': family_members,
        'employment_status': employment_status,
        'education_level': education_level,
        'disability_status': disability_status,
    }

    enc_path = os.path.join(TRAINED_DIR, 'label_encoders.pkl')
    df = preprocess_for_predict(raw, encoders_path=enc_path)
    X = df[['age', 'family_income', 'family_members', 'employment_status', 'education_level', 'disability_status']]
    proba = model.predict_proba(X)[0]
    pred = model.predict(X)[0]
    label = 'Eligible' if int(pred) == 1 else 'Not Eligible'
    confidence = float(proba.max())

    # explainability: compute top contributing factors by replacing each feature with its baseline (median/mode)
    explanation = []
    try:
        stats_file = os.path.join(TRAINED_DIR, 'feature_stats.pkl')
        fs = joblib.load(stats_file)
        feature_stats = fs.get('feature_stats', {})
        deltas = []
        base_prob = proba[1] if len(proba) > 1 else proba[0]
        for feat in ['age', 'family_income', 'family_members', 'employment_status', 'education_level', 'disability_status']:
            modified = raw.copy()
            if feat in feature_stats:
                modified[feat] = feature_stats[feat]
            # preprocess modified
            dfm = preprocess_for_predict(modified, encoders_path=enc_path)
            Xm = dfm[['age', 'family_income', 'family_members', 'employment_status', 'education_level', 'disability_status']]
            pm = model.predict_proba(Xm)[0]
            mod_prob = pm[1] if len(pm) > 1 else pm[0]
            delta = float(base_prob - mod_prob)
            deltas.append((feat, raw[feat], feature_stats.get(feat), delta))

        # Sort by absolute impact
        deltas.sort(key=lambda x: abs(x[3]), reverse=True)
        for feat, orig, base, delta in deltas[:3]:
            explanation.append({'feature': feat, 'original_value': orig, 'baseline': base, 'impact': delta, 'direction': 'increases' if delta>0 else 'decreases'})
    except Exception:
        explanation = []

    return {'prediction': label, 'confidence': confidence, 'explanation': explanation}
