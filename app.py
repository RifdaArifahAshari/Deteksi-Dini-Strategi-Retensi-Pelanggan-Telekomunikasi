"""
app.py — Backend Flask TelcoPulse Analytics
-------------------------------------------
Fungsi:
  GET  /             -> menyajikan index.html dari ROOT folder (kompatibel GitHub Pages)
  GET  /api/metrics  -> ringkasan statistik train/test + metrik model (static/data.json)
  GET  /api/health   -> status server & model
  POST /predict      -> prediksi churn real-time dari best_telco_churn_pipeline.joblib

Jalankan:  python app.py   lalu buka http://127.0.0.1:5000
"""
import json
import os

import joblib
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'best_telco_churn_pipeline.joblib')
DATA_PATH = os.path.join(BASE_DIR, 'static', 'data.json')

# static_folder diarahkan ke /static, sedangkan index.html dibaca langsung dari root proyek
app = Flask(__name__, static_folder=os.path.join(BASE_DIR, 'static'), static_url_path='/static')
CORS(app)  # Izinkan akses dari GitHub Pages / origin lain ke API lokal

# ---------------------------------------------------------------------------
# Memuat model pipeline (StandardScaler + OneHotEncoder + SMOTE + XGBoost)
# ---------------------------------------------------------------------------
try:
    model = joblib.load(MODEL_PATH)
    MODEL_ERROR = None
    print(f"[OK] Model dimuat: {MODEL_PATH}")
except Exception as e:  # Model tidak ada / versi library tidak cocok
    model = None
    MODEL_ERROR = str(e)
    print(f"[PERINGATAN] Model gagal dimuat: {e}")

SERVICE_COLS = ['PhoneService', 'MultipleLines', 'OnlineSecurity', 'OnlineBackup',
                'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']
INTERNET_SERVICES = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport',
                     'StreamingTV', 'StreamingMovies']
# Urutan default bila klien hanya mengirim "total_services" tanpa rincian layanan
DEFAULT_SERVICE_ORDER = ['PhoneService', 'OnlineSecurity', 'TechSupport', 'OnlineBackup',
                         'DeviceProtection', 'StreamingTV', 'StreamingMovies', 'MultipleLines']


@app.after_request
def add_headers(resp):
    # Header Private Network Access: agar halaman https (GitHub Pages) boleh memanggil 127.0.0.1
    resp.headers['Access-Control-Allow-Private-Network'] = 'true'
    return resp


def build_features(p):
    """Mengubah input form menjadi 1 baris DataFrame dengan 22 kolom sesuai pipeline notebook."""
    tenure = int(float(p.get('tenure', 1)))
    monthly = float(p.get('MonthlyCharges', 70))
    total = p.get('TotalCharges')
    total = float(total) if total not in (None, '') else monthly * max(tenure, 1)
    internet = p.get('InternetService', 'Fiber optic')
    payment = p.get('PaymentMethod', 'Electronic check')

    # Auto-pay: jika diaktifkan tetapi metode bukan otomatis -> dipetakan ke Bank transfer (automatic)
    auto_pay = p.get('is_auto_pay')
    if auto_pay is not None:
        auto_pay = int(bool(int(auto_pay))) if str(auto_pay).isdigit() else int(str(auto_pay).lower() in ('true', 'yes'))
        if auto_pay and 'automatic' not in payment:
            payment = 'Bank transfer (automatic)'
        elif not auto_pay and 'automatic' in payment:
            payment = 'Electronic check'

    # Layanan tambahan: pakai rincian 'services' (list) atau jumlah 'total_services'
    services = p.get('services')
    if services is None:
        n = int(p.get('total_services', 0))
        services = DEFAULT_SERVICE_ORDER[:max(0, min(n, 8))]
    services = set(services)

    row = {
        'gender': p.get('gender', 'Female'),
        'SeniorCitizen': int(p.get('SeniorCitizen', 0)),
        'Partner': p.get('Partner', 'No'),
        'Dependents': p.get('Dependents', 'No'),
        'tenure': tenure,
        'InternetService': internet,
        'Contract': p.get('Contract', 'Month-to-month'),
        'PaperlessBilling': p.get('PaperlessBilling', 'Yes'),
        'PaymentMethod': payment,
        'MonthlyCharges': monthly,
        'TotalCharges': total,
    }
    row['PhoneService'] = 'Yes' if 'PhoneService' in services else 'No'
    if row['PhoneService'] == 'No':
        row['MultipleLines'] = 'No phone service'
    else:
        row['MultipleLines'] = 'Yes' if 'MultipleLines' in services else 'No'
    for s in INTERNET_SERVICES:
        row[s] = 'No internet service' if internet == 'No' else ('Yes' if s in services else 'No')

    # Feature engineering — identik dengan Fase 3 notebook
    row['avg_monthly_spend'] = total / (tenure + 1)
    row['total_services'] = sum(row[c] == 'Yes' for c in SERVICE_COLS)
    row['is_auto_pay'] = int('automatic' in payment.lower())
    return pd.DataFrame([row]), row


def recommendations(row, prob):
    """Rekomendasi strategi pemasaran otomatis berbasis aturan bisnis + probabilitas churn."""
    recs = []
    if row['Contract'] == 'Month-to-month':
        recs.append({'icon': '📝', 'title': 'Tawarkan upgrade kontrak tahunan',
                     'desc': 'Diskon 15–20% untuk migrasi ke kontrak 1 tahun (churn kontrak bulanan ±43% vs 2 tahun ±3%).'})
    if row['TechSupport'] == 'No' and row['InternetService'] != 'No':
        recs.append({'icon': '🛠️', 'title': 'Bonus TechSupport gratis 3 bulan',
                     'desc': 'Pelanggan tanpa TechSupport jauh lebih rentan churn; dukungan teknis meningkatkan loyalitas.'})
    if row['OnlineSecurity'] == 'No' and row['InternetService'] != 'No':
        recs.append({'icon': '🔒', 'title': 'Bundling OnlineSecurity',
                     'desc': 'Tambahkan proteksi keamanan online sebagai paket bundling hemat.'})
    if row['PaymentMethod'] == 'Electronic check':
        recs.append({'icon': '💳', 'title': 'Dorong pembayaran otomatis (auto-pay)',
                     'desc': 'Cashback Rp/USD kecil untuk beralih ke kartu kredit/transfer bank otomatis.'})
    if row['tenure'] <= 12:
        recs.append({'icon': '🎁', 'title': 'Program onboarding pelanggan baru',
                     'desc': 'Welcome call, panduan layanan, dan loyalty point di 12 bulan pertama (fase churn tertinggi).'})
    if row['InternetService'] == 'Fiber optic' and row['MonthlyCharges'] > 80:
        recs.append({'icon': '📉', 'title': 'Evaluasi harga paket Fiber Optic',
                     'desc': 'Tawarkan paket fiber yang lebih terjangkau atau upgrade kecepatan tanpa biaya tambahan.'})
    if prob < 0.3:
        recs.insert(0, {'icon': '✅', 'title': 'Pertahankan & lakukan upselling',
                        'desc': 'Pelanggan loyal: tawarkan layanan premium/streaming dan program referral.'})
    elif prob >= 0.7:
        recs.insert(0, {'icon': '🚨', 'title': 'Prioritas retensi — hubungi dalam 7 hari',
                        'desc': 'Tim retensi melakukan personal call dengan penawaran khusus.'})
    return recs[:5]


@app.route('/')
def index():
    # index.html berada di root agar juga bisa dipakai langsung oleh GitHub Pages
    return send_from_directory(BASE_DIR, 'index.html')


@app.route('/api/metrics')
def metrics():
    with open(DATA_PATH, encoding='utf-8') as f:
        data = json.load(f)
    data['server'] = {'model_loaded': model is not None}
    return jsonify(data)


@app.route('/api/health')
def health():
    return jsonify({'status': 'ok', 'model_loaded': model is not None, 'model_error': MODEL_ERROR})


@app.route('/predict', methods=['POST', 'OPTIONS'])
def predict():
    if request.method == 'OPTIONS':
        return ('', 204)
    if model is None:
        return jsonify({'error': 'Model belum dimuat', 'detail': MODEL_ERROR}), 503
    try:
        payload = request.get_json(force=True) or {}
        X, row = build_features(payload)
        prob = float(model.predict_proba(X)[0][1])   # Probabilitas kelas Churn (1)
        pred = int(prob >= 0.5)                       # Threshold default 0.5 (sama dgn model.predict)
        level = 'Tinggi' if prob >= 0.7 else ('Sedang' if prob >= 0.4 else 'Rendah')
        return jsonify({
            'prediction': pred,
            'label': 'Berisiko Churn' if pred else 'Aman (Retain)',
            'probability': round(prob, 4),
            'risk_level': level,
            'recommendations': recommendations(row, prob),
            'features_used': row,
            'source': 'flask-model',
        })
    except Exception as e:
        return jsonify({'error': 'Input tidak valid', 'detail': str(e)}), 400


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print(f"TelcoPulse Analytics berjalan di http://127.0.0.1:{port}")
    app.run(host='0.0.0.0', port=port, debug=False)
