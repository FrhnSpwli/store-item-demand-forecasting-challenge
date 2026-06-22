import pandas as pd
import numpy as np

class DataLoader:
    """
    Kelas ini bertanggung jawab HANYA untuk memuat data mentah (CSV) 
    dan melakukan pra-pemrosesan (preprocessing) dasar seperti membuat fitur waktu.
    Pemisahan ini penting agar logika data tidak bercampur dengan logika model.
    """
    def __init__(self, train_path='data/train.csv', test_path='data/test.csv'):
        # Menyimpan lokasi file dataset
        self.train_path = train_path
        self.test_path = test_path

    def load_data(self):
        """Membaca file CSV dan mengubah tipe data kolom tanggal."""
        print(f"Loading data from {self.train_path} and {self.test_path}...")
        
        # pandas read_csv digunakan untuk mengubah file teks CSV menjadi DataFrame (tabel di dalam memori Python)
        train_df = pd.read_csv(self.train_path)
        test_df = pd.read_csv(self.test_path)
        
        # Model Machine Learning tidak mengerti teks tanggal (misal: "2013-01-01").
        # Jadi kita mengubah teks tersebut menjadi format 'datetime' khusus Pandas 
        # agar kita bisa mengekstrak informasi detail seperti bulan, hari, tahun nanti.
        train_df['date'] = pd.to_datetime(train_df['date'])
        test_df['date'] = pd.to_datetime(test_df['date'])
        
        return train_df, test_df

    def extract_time_features(self, df):
        """
        Feature Engineering (Rekayasa Fitur):
        XGBoost tidak bisa membaca 'tanggal'. Ia hanya mengerti angka.
        Fungsi ini memecah 1 kolom tanggal menjadi beberapa kolom angka (fitur baru).
        """
        df = df.copy() # Membuat salinan data agar data aslinya tidak rusak/berubah
        
        # Mengekstrak tahun, bulan, dan hari. Ini membantu XGBoost mengerti pola musiman tahunan.
        df['year'] = df['date'].dt.year
        df['month'] = df['date'].dt.month
        df['day'] = df['date'].dt.day
        
        # Mengekstrak hari dalam seminggu (0 = Senin, 6 = Minggu)
        # Membantu model menangkap pola musiman mingguan (misal penjualan naik di hari Jumat)
        df['dayofweek'] = df['date'].dt.dayofweek
        
        # Membuat kolom penanda (1 jika akhir pekan, 0 jika hari kerja).
        # Ini disebut 'binary feature'. Membantu model lebih cepat memahami pola *weekend*.
        df['is_weekend'] = (df['date'].dt.dayofweek >= 5).astype(int)
        
        return df

    def get_xgboost_data(self):
        """Menyiapkan data khusus untuk model XGBoost Global."""
        train_df, test_df = self.load_data()
        
        # XGBoost membutuhkan fitur tambahan (hari, bulan, dsb) untuk memprediksi
        train_df = self.extract_time_features(train_df)
        test_df = self.extract_time_features(test_df)
        
        # Mengurutkan data berdasarkan toko, item, dan tanggal.
        # Pengurutan waktu (Chronological order) sangat penting di Time-Series 
        # untuk mencegah *data leakage* (kebocoran data masa depan ke masa lalu).
        train_df = train_df.sort_values(by=['store', 'item', 'date'])
        test_df = test_df.sort_values(by=['store', 'item', 'date'])
        
        return train_df, test_df

    def get_prophet_data(self, store_id=1, item_ids=[1, 2, 3]):
        """
        Menyiapkan data khusus untuk model Meta Prophet.
        Prophet bekerja secara berbeda: ia hanya memproses 1 pasang (1 toko, 1 item) dalam satu waktu.
        Fungsi ini memotong (subset) data besar hanya untuk toko dan item tertentu saja (untuk demonstrasi).
        """
        train_df, test_df = self.load_data()
        
        # Memfilter data hanya untuk store_id dan item_ids yang diminta
        train_subset = train_df[(train_df['store'] == store_id) & (train_df['item'].isin(item_ids))]
        test_subset = test_df[(test_df['store'] == store_id) & (test_df['item'].isin(item_ids))]
        
        return train_subset, test_subset
