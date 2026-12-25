# Instruksi Menjalankan Ulang Eksperimen

## Opsi 1 — Google Colab (Paling Praktis)
1. Buka Google Colab (https://colab.research.google.com).
2. Unggah file `notebooks/00_Unified_Final_Project_Colab.ipynb`.
3. Klik menu **Runtime -> Run all**. Dataset resmi UCI akan diunduh otomatis dan seluruh tabel, grafik, serta file model `.joblib` akan dihasilkan secara identik.

## Opsi 2 — Lingkungan Lokal (Linux / macOS / Windows)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/00_Unified_Final_Project_Colab.ipynb
```
