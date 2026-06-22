import streamlit as st
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt

# 1. Konfigurasi Halaman Utama Streamlit
st.set_page_config(page_title="Store Item Forecast Dashboard", layout="wide")

# @st.cache_data adalah fungsi khusus (decorator) dari Streamlit.
# Ini mencegah Streamlit memuat (load) ulang file CSV berukuran puluhan MegaByte berulang kali 
# setiap kali pengguna mengklik sesuatu di dashboard. Ini membuat website kita super cepat!
@st.cache_data
def load_data():
    """Fungsi untuk memuat data asli (Train) dan data prediksi dari XGBoost & Prophet."""
    
    # Memuat data asli untuk menggambar garis biru (Masa lalu)
    train_df = pd.read_csv('data/train.csv')
    train_df['date'] = pd.to_datetime(train_df['date'])
    
    # Menyiapkan wadah kosong untuk data masa depan (jika ada)
    preds_xgb = None
    preds_prophet = None
    test_df = None
    
    if os.path.exists('data/test.csv'):
        # Kita butuh data Test agar tahu daftar tanggal di masa depan
        test_df = pd.read_csv('data/test.csv')
        test_df['date'] = pd.to_datetime(test_df['date'])
        
        # Jika file submission XGBoost ada, kita gabungkan (merge) tebakannya ke tanggal test_df
        if os.path.exists('output/submission_xgboost.csv'):
            xgb_sub = pd.read_csv('output/submission_xgboost.csv')
            preds_xgb = test_df.merge(xgb_sub, on='id', how='left')
            
        # Jika file submission Prophet ada, kita gabungkan juga.
        # (Ingat: Prophet hanya memprediksi kombinasi Store 1 Item 1-3, makanya kita pakai 'inner' merge)
        if os.path.exists('output/submission_prophet_subset.csv'):
            prophet_sub = pd.read_csv('output/submission_prophet_subset.csv')
            preds_prophet = test_df.merge(prophet_sub, on='id', how='inner')
            
    return train_df, preds_xgb, preds_prophet

# 2. Judul di antarmuka Dashboard
st.title("Demand Forecasting Dashboard")

# 3. Panggil fungsi yang telah kita buat untuk menarik data ke memori
train_df, preds_xgb, preds_prophet = load_data()

# 4. Membuat Menu Sidebar (Bilah Samping)
st.sidebar.header("Filter Options")

# Ambil daftar unik seluruh nama/nomor Store dan Item (misal: Store 1 sampai 10)
stores = sorted(train_df['store'].unique())
items = sorted(train_df['item'].unique())

# Membuat dropdown pilihan (Selectbox) untuk user. 
# Variabel 'selected_store' akan otomatis terupdate setiap kali user memilih nomor toko yang baru.
selected_store = st.sidebar.selectbox("Select Store", stores)
selected_item = st.sidebar.selectbox("Select Item", items)

st.write(f"### Historical Data and Forecasts for Store {selected_store}, Item {selected_item}")

# 5. Memfilter Data berdasarkan pilihan user
# Dari ribuan baris, kita hanya ambil baris yang sesuai dengan toko dan item yang diklik user
hist_data = train_df[(train_df['store'] == selected_store) & (train_df['item'] == selected_item)]

# 6. Area Menggambar Grafik Menggunakan Matplotlib
fig, ax = plt.subplots(figsize=(14, 6)) # Siapkan kanvas kosong

# Gambar garis biru tipis (alpha=0.6) untuk sejarah masa lalu
ax.plot(hist_data['date'], hist_data['sales'], label='Historical Sales', color='blue', alpha=0.6)

# Jika ada data XGBoost, filter data tersebut dan gambar garis warna Oranye
if preds_xgb is not None:
    xgb_data = preds_xgb[(preds_xgb['store'] == selected_store) & (preds_xgb['item'] == selected_item)]
    if len(xgb_data) > 0:
        ax.plot(xgb_data['date'], xgb_data['sales'], label='XGBoost Forecast', color='orange')

# Jika ada data Prophet, filter data tersebut dan gambar garis warna Hijau
if preds_prophet is not None:
    prophet_data = preds_prophet[(preds_prophet['store'] == selected_store) & (preds_prophet['item'] == selected_item)]
    if len(prophet_data) > 0:
        ax.plot(prophet_data['date'], prophet_data['sales'], label='Prophet Forecast', color='green')

# 7. Mempercantik dan Menyajikan Grafik
ax.set_xlabel("Date")
ax.set_ylabel("Sales")
ax.legend()    # Tampilkan legenda/keterangan warna di pojok grafik
st.pyplot(fig) # Lempar kanvas yang sudah digambar ke halaman Streamlit agar dilihat user

# 8. Catatan Kaki (Markdown)
st.markdown("""
---
**Note**: 
- XGBoost was trained as a global model for all stores and items.
- Prophet might only show up for specific Store-Item combinations (e.g., Store 1, Items 1-3) based on the subset demonstration.
""")
