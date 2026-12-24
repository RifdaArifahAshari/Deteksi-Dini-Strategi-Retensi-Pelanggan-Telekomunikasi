"""
build_data.py — Generator data statis dashboard TelcoPulse Analytics.

Script ini mereproduksi alur CRISP-DM dari notebook (cleaning, feature engineering,
split 80/20 stratified, baseline, SMOTE, tuning XGBoost) lalu menyimpan:
  1. static/data.json          -> ringkasan angka train/test + metrik model
  2. blok JSON tersemat di index.html (agar dashboard tetap tampil walau dibuka via file://)
  3. best_telco_churn_pipeline.joblib (opsional, --save-model) bila belum ada file model

Pemakaian:
  python tools/build_data.py --csv path/ke/WA_Fn-UseC_-Telco-Customer-Churn.csv [--save-model]
"""
import argparse
import json
import os
import re
import warnings
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SERVICE_COLS = ['PhoneService', 'MultipleLines', 'OnlineSecurity', 'OnlineBackup',
                'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']
TENURE_BINS = [-1, 6, 12, 24, 36, 48, 60, 72]
TENURE_LABELS = ['0-6 bln', '7-12 bln', '13-24 bln', '25-36 bln', '37-48 bln', '49-60 bln', '61-72 bln']

# Hasil resmi dari notebook (dipakai untuk tabel & kartu metrik agar identik dengan laporan)
NOTEBOOK_RESULTS = [
    {"iteration": 1, "model": "Baseline - Logistic Regression (No SMOTE)", "cv_auc": None, "cv_std": None,
     "accuracy": 0.8098, "precision": 0.6803, "recall": 0.5348, "f1": 0.5988, "roc_auc": 0.8467},
    {"iteration": 2, "model": "Logistic Regression + SMOTE", "cv_auc": 0.8467, "cv_std": 0.0121,
     "accuracy": 0.7402, "precision": 0.5069, "recall": 0.7861, "f1": 0.6164, "roc_auc": 0.8453},
    {"iteration": 2, "model": "Decision Tree + SMOTE", "cv_auc": 0.6673, "cv_std": 0.0102,
     "accuracy": 0.7353, "precision": 0.5012, "recall": 0.5615, "f1": 0.5296, "roc_auc": 0.6796},
    {"iteration": 2, "model": "Random Forest + SMOTE", "cv_auc": 0.8238, "cv_std": 0.0128,
     "accuracy": 0.7672, "precision": 0.5608, "recall": 0.5668, "f1": 0.5638, "roc_auc": 0.8244},
    {"iteration": 2, "model": "Gradient Boosting + SMOTE", "cv_auc": 0.8461, "cv_std": 0.0136,
     "accuracy": 0.7736, "precision": 0.5624, "recall": 0.6631, "f1": 0.6086, "roc_auc": 0.8399},
    {"iteration": 2, "model": "XGBoost + SMOTE", "cv_auc": 0.8230, "cv_std": 0.0059,
     "accuracy": 0.7736, "precision": 0.5722, "recall": 0.5829, "f1": 0.5775, "roc_auc": 0.8240},
    {"iteration": 3, "model": "Tuned XGBoost + SMOTE", "cv_auc": 0.8467, "cv_std": None,
     "accuracy": 0.7750, "precision": 0.5629, "recall": 0.6818, "f1": 0.6167, "roc_auc": 0.8429, "best": True},
]
NOTEBOOK_BEST_PARAMS = {"subsample": 0.8, "n_estimators": 200, "min_child_weight": 1,
                        "max_depth": 3, "learning_rate": 0.05, "colsample_bytree": 0.8}


def prepare(df):
    """Fase 3 — Data Preparation (identik dengan notebook)."""
    d = df.copy().drop(columns=['customerID'])
    d['TotalCharges'] = pd.to_numeric(d['TotalCharges'], errors='coerce').fillna(0)
    d['avg_monthly_spend'] = d['TotalCharges'] / (d['tenure'] + 1)
    d['total_services'] = d[SERVICE_COLS].apply(lambda r: (r == 'Yes').sum(), axis=1)
    d['is_auto_pay'] = d['PaymentMethod'].str.contains('automatic', case=False).astype(int)
    d['Churn'] = d['Churn'].map({'No': 0, 'Yes': 1})
    return d


def r(x, n=4):
    return None if x is None else round(float(x), n)


def split_summary(d):
    """Ringkasan KPI, distribusi tenure, dan faktor churn untuk satu subset data."""
    total = len(d)
    churn = int(d['Churn'].sum())
    out = {
        "kpi": {
            "total": total, "churn": churn, "retain": total - churn,
            "churn_rate": r(churn / total), "retention_rate": r(1 - churn / total),
            "avg_monthly": r(d['MonthlyCharges'].mean(), 2),
            "avg_tenure": r(d['tenure'].mean(), 1),
            "monthly_revenue": r(d['MonthlyCharges'].sum(), 2),
            "revenue_at_risk": r(d.loc[d['Churn'] == 1, 'MonthlyCharges'].sum(), 2),
        }
    }
    tb = pd.cut(d['tenure'], bins=TENURE_BINS, labels=TENURE_LABELS)
    g = d.groupby(tb, observed=False)['Churn'].agg(['count', 'sum'])
    out["tenure"] = {
        "labels": TENURE_LABELS,
        "churn": [int(v) for v in g['sum']],
        "retain": [int(c - s) for c, s in zip(g['count'], g['sum'])],
    }
    factors = {}
    for col in ['Contract', 'InternetService', 'PaymentMethod']:
        g = d.groupby(col)['Churn'].agg(['count', 'sum']).sort_values('sum', ascending=False)
        factors[col] = {
            "labels": g.index.tolist(),
            "churn": [int(v) for v in g['sum']],
            "retain": [int(c - s) for c, s in zip(g['count'], g['sum'])],
            "churn_rate": [r(s / c) for c, s in zip(g['count'], g['sum'])],
        }
    out["factors"] = factors
    return out


def downsample_roc(fpr, tpr, n=60):
    idx = np.unique(np.linspace(0, len(fpr) - 1, n).astype(int))
    return [[r(fpr[i], 4), r(tpr[i], 4)] for i in idx]


def segment_insights(d):
    """Segmen prioritas retensi (kombinasi atribut dengan churn rate tertinggi)."""
    segs = []
    rules = [
        ("Kontrak Bulanan + Fiber Optic", (d.Contract == 'Month-to-month') & (d.InternetService == 'Fiber optic')),
        ("Electronic Check + Tenure ≤ 12 bln", (d.PaymentMethod == 'Electronic check') & (d.tenure <= 12)),
        ("Tanpa TechSupport & OnlineSecurity", (d.TechSupport == 'No') & (d.OnlineSecurity == 'No')),
        ("Senior Citizen + Kontrak Bulanan", (d.SeniorCitizen == 1) & (d.Contract == 'Month-to-month')),
        ("Tagihan > $70 + Tenure ≤ 12 bln", (d.MonthlyCharges > 70) & (d.tenure <= 12)),
        ("Kontrak 2 Tahun (pembanding)", d.Contract == 'Two year'),
    ]
    for name, m in rules:
        sub = d[m]
        segs.append({"segment": name, "customers": int(len(sub)), "churn": int(sub.Churn.sum()),
                     "churn_rate": r(sub.Churn.mean()),
                     "revenue_at_risk": r(sub.loc[sub.Churn == 1, 'MonthlyCharges'].sum(), 2)})
    return segs


def fallback_model(X_train, y_train):
    """Model logistik ringan (fitur form saja) untuk simulasi di browser saat Flask offline."""
    cols_num = ['tenure', 'MonthlyCharges', 'TotalCharges', 'total_services', 'is_auto_pay']
    Xf = X_train[cols_num].copy()
    dummies = {
        'Contract': ['One year', 'Two year'],
        'InternetService': ['Fiber optic', 'No'],
        'PaymentMethod': ['Electronic check', 'Mailed check', 'Credit card (automatic)'],
    }
    for col, cats in dummies.items():
        for c in cats:
            Xf[f'{col}={c}'] = (X_train[col] == c).astype(int)
    mean, std = Xf[cols_num].mean(), Xf[cols_num].std()
    Xs = Xf.copy()
    Xs[cols_num] = (Xf[cols_num] - mean) / std
    lr = LogisticRegression(max_iter=2000, class_weight='balanced').fit(Xs, y_train)
    return {
        "intercept": r(lr.intercept_[0], 5),
        "numeric": {c: {"mean": r(mean[c], 5), "std": r(std[c], 5)} for c in cols_num},
        "coef": {f: r(w, 5) for f, w in zip(Xs.columns, lr.coef_[0])},
        "note": "Logistic Regression ringan (class_weight=balanced) — hanya untuk fallback offline.",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True)
    ap.add_argument('--save-model', action='store_true')
    ap.add_argument('--search', action='store_true', help='Ulangi RandomizedSearchCV (lebih lama)')
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    d = prepare(df)
    X, y = d.drop(columns=['Churn']), d['Churn']
    num = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    cat = X.select_dtypes(include=['object']).columns.tolist()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    pre = ColumnTransformer([('num', StandardScaler(), num),
                             ('cat', OneHotEncoder(handle_unknown='ignore', drop='first'), cat)])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Iterasi 1 — Baseline
    base = Pipeline([('preprocessor', pre), ('classifier', LogisticRegression(random_state=42, max_iter=1000))])
    base.fit(X_train, y_train)

    # Iterasi 3 — Tuning XGBoost + SMOTE (ruang parameter sama dengan notebook)
    xgb_pipe = ImbPipeline([('preprocessor', pre), ('smote', SMOTE(random_state=42)),
                            ('classifier', XGBClassifier(random_state=42, eval_metric='logloss'))])
    param_dist = {
        'classifier__n_estimators': [100, 200, 300, 400], 'classifier__max_depth': [3, 4, 5, 6, 8],
        'classifier__learning_rate': [0.01, 0.03, 0.05, 0.1, 0.2], 'classifier__subsample': [0.7, 0.8, 0.9, 1.0],
        'classifier__colsample_bytree': [0.7, 0.8, 0.9, 1.0], 'classifier__min_child_weight': [1, 3, 5]}
    if args.search:
        rs = RandomizedSearchCV(xgb_pipe, param_dist, n_iter=20, scoring='roc_auc', cv=cv, random_state=42, n_jobs=1)
        rs.fit(X_train, y_train)
        best = rs.best_estimator_
        print('Best params:', rs.best_params_, 'CV AUC:', round(rs.best_score_, 4))
    else:
        # Default: langsung pakai parameter terbaik hasil RandomizedSearchCV di notebook
        xgb_pipe.set_params(**{f'classifier__{k}': v for k, v in NOTEBOOK_BEST_PARAMS.items()})
        best = xgb_pipe.fit(X_train, y_train)

    pb, pt = base.predict_proba(X_test)[:, 1], best.predict_proba(X_test)[:, 1]
    yp = best.predict(X_test)
    repro = {"accuracy": r(accuracy_score(y_test, yp)), "precision": r(precision_score(y_test, yp)),
             "recall": r(recall_score(y_test, yp)), "f1": r(f1_score(y_test, yp)), "roc_auc": r(roc_auc_score(y_test, pt))}
    print('Reproduksi metrik tuned:', repro)
    cm = confusion_matrix(y_test, yp).tolist()
    fb, tb_, _ = roc_curve(y_test, pb)
    ft, tt, _ = roc_curve(y_test, pt)

    # Feature importance top 10
    ohe = best.named_steps['preprocessor'].named_transformers_['cat']
    names = num + list(ohe.get_feature_names_out(cat))
    imp = best.named_steps['classifier'].feature_importances_
    fi = sorted(zip(names, imp), key=lambda t: t[1], reverse=True)[:10]

    # Matriks konfusi resmi notebook (dihitung dari support 1035/374, recall 0.6818, precision 0.5629)
    nb_cm = [[837, 198], [119, 255]]

    data = {
        "meta": {
            "project": "TelcoPulse Analytics",
            "dataset": "blastchar/telco-customer-churn (Kaggle)",
            "rows": int(len(d)), "features": int(X.shape[1]),
            "train_size": int(len(X_train)), "test_size": int(len(X_test)),
            "model": "Tuned XGBoost + SMOTE (best_telco_churn_pipeline.joblib)",
            "generated_at": datetime.now().strftime('%Y-%m-%d %H:%M'),
        },
        "splits": {
            "all": split_summary(d),
            "train": split_summary(d.loc[X_train.index]),
            "test": split_summary(d.loc[X_test.index]),
        },
        "model": {
            "results": NOTEBOOK_RESULTS,
            "best_params": NOTEBOOK_BEST_PARAMS,
            "confusion_matrix": nb_cm,
            "reproduced": {"metrics": repro, "confusion_matrix": cm},
            "roc": {
                "baseline": {"auc": 0.8467, "points": downsample_roc(fb, tb_)},
                "tuned": {"auc": 0.8429, "points": downsample_roc(ft, tt)},
            },
            "feature_importance": [{"feature": n, "importance": r(v, 4)} for n, v in fi],
        },
        "segments": segment_insights(d),
        "fallback_model": fallback_model(X_train, y_train),
    }

    os.makedirs(os.path.join(ROOT, 'static'), exist_ok=True)
    with open(os.path.join(ROOT, 'static', 'data.json'), 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    print('static/data.json ditulis.')

    # Sematkan JSON ke index.html (fallback saat fetch tidak tersedia, mis. file://)
    idx = os.path.join(ROOT, 'index.html')
    if os.path.exists(idx):
        html = open(idx, encoding='utf-8').read()
        compact = json.dumps(data, ensure_ascii=False, separators=(',', ':'))
        html = re.sub(r'(<script id="embedded-data" type="application/json">)(.*?)(</script>)',
                      lambda m: m.group(1) + compact + m.group(3), html, flags=re.S)
        open(idx, 'w', encoding='utf-8').write(html)
        print('Data tersemat di index.html diperbarui.')

    mp = os.path.join(ROOT, 'best_telco_churn_pipeline.joblib')
    if args.save_model and not os.path.exists(mp):
        joblib.dump(best, mp)
        print('Model disimpan:', mp)


if __name__ == '__main__':
    main()
