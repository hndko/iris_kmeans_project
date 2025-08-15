# Iris Supervised (Logistic Regression) — siap Streamlit Cloud
## Jalankan lokal
pip install -r requirements.txt
python src/train.py
streamlit run app/app.py

## Deploy ke Streamlit Cloud
- Push semua file ke GitHub repo.
- Di Streamlit Cloud: New app → pilih repo & branch → set file utama: `app/app.py` → Deploy.
