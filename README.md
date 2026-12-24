# TelcoPulse Analytics

Dashboard prediksi & monitoring Telco Customer Churn (CRISP-DM · Tuned XGBoost + SMOTE).

- **GitHub Pages (statis):** buka `index.html` — dashboard, evaluasi, dan insight memakai `static/data.json`; prediksi memakai simulasi ringan jika Flask tidak aktif.
- **Lokal (prediksi real-time):**
  ```powershell
  pip install -r requirements.txt
  python app.py   # buka http://127.0.0.1:5000
  ```
- Perbarui data statis: `python tools/build_data.py --csv WA_Fn-UseC_-Telco-Customer-Churn.csv`
