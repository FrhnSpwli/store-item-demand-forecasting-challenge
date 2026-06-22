import xgboost as xgb
import pandas as pd
import numpy as np
import mlflow
import mlflow.xgboost
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
from sklearn.model_selection import train_test_split

def smape(y_true, y_pred):
    """
    Fungsi buatan (Custom Metric) untuk menghitung SMAPE (Symmetric Mean Absolute Percentage Error).
    Dalam kompetisi forecasting Kaggle atau industri, SMAPE sering digunakan 
    karena ia menghukum error secara simetris (baik saat model menebak terlalu tinggi maupun terlalu rendah).
    """
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    diff = np.abs(y_true - y_pred) / denominator
    diff[denominator == 0] = 0.0 # Mencegah pembagian dengan nol (Error Division by Zero)
    return np.mean(diff) * 100

class XGBoostForecaster:
    """
    Kelas untuk melatih model XGBoost.
    XGBoost adalah algoritma berbasis Decision Tree berjenis Gradient Boosting.
    Ini adalah algoritma ML "Tradisional" yang paling sering memenangkan kompetisi Kaggle untuk data tabular.
    """
    def __init__(self, params=None):
        # Default Hyperparameters. Parameter ini mengontrol bagaimana XGBoost belajar.
        if params is None:
            self.params = {
                'objective': 'reg:squarederror', # Tujuan model: Regresi (Menebak angka, bukan kelas/kategori)
                'max_depth': 6,                  # Seberapa dalam/kompleks pohon keputusannya.
                'learning_rate': 0.1,            # Seberapa cepat/lambat model merevisi kesalahannya di tiap iterasi.
                'n_estimators': 100,             # Jumlah pohon (iterasi) yang akan dibangun.
                'random_state': 42,              # Agar hasil bisa direproduksi (selalu sama saat di-run ulang).
                'n_jobs': -1                     # Gunakan seluruh inti CPU komputer agar proses training lebih cepat.
            }
        else:
            self.params = params
            
        self.model = xgb.XGBRegressor(**self.params)
        
        # Fitur-fitur angka yang akan dimasukkan ke model
        self.features = ['store', 'item', 'year', 'month', 'day', 'dayofweek', 'is_weekend']

    def train_and_evaluate(self, train_df):
        print("Preparing data for XGBoost...")
        
        # Mengurutkan berdasarkan waktu. Aturan Emas Time-Series: Jangan merusak urutan waktu!
        train_df = train_df.sort_values(by='date')
        
        # Memisahkan mana Fitur (X) dan mana Target yang ingin ditebak (y)
        X = train_df[self.features]
        y = train_df['sales']
        
        # SPLITTING DATA
        # Kita menggunakan Split berbasis Waktu (Time-based split). 
        # 80% data masa lalu untuk Train, 20% data paling akhir untuk Validasi.
        # Catatan: Jangan pernah menggunakan 'random_split' di time-series karena akan menyebabkan Data Leakage!
        split_idx = int(len(X) * 0.8)
        X_train, X_val = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_val = y.iloc[:split_idx], y.iloc[split_idx:]

        print(f"Training XGBoost model on {len(X_train)} samples, validating on {len(X_val)} samples...")
        
        # MLFLOW TRACKING: Bagian MLOps (Machine Learning Operations)
        # Digunakan untuk mencatat semua eksperimen agar tidak ada riwayat training yang hilang
        mlflow.set_experiment("Store_Item_Forecasting_XGBoost")
        
        # context manager `with` akan mengakhiri logging secara otomatis ketika blok kode selesai
        with mlflow.start_run():
            # 1. Mencatat Hyperparameter
            mlflow.log_params(self.params)
            
            # 2. Proses Melatih Model (Training)
            self.model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)], # Model akan diuji pada data validasi di setiap iterasi
                verbose=10 # Mencetak log setiap 10 pohon
            )
            
            # 3. Mencoba memprediksi data validasi untuk melihat akurasi model yang baru saja dilatih
            y_pred = self.model.predict(X_val)
            
            # 4. Menghitung Error (semakin kecil semakin baik)
            mae = mean_absolute_error(y_val, y_pred) # Rata-rata tebakan meleset berapa angka
            val_smape = smape(y_val, y_pred)         # Rata-rata tebakan meleset dalam persen
            
            print(f"Validation MAE: {mae:.2f}")
            print(f"Validation SMAPE: {val_smape:.2f}%")
            
            # 5. Mencatat hasil Error ke MLflow
            mlflow.log_metric("val_mae", mae)
            mlflow.log_metric("val_smape", val_smape)
            
            # 6. Menyimpan model (file binary/pickle) secara otomatis ke MLflow
            # Ini sangat penting agar model siap untuk tahap Deployment
            mlflow.xgboost.log_model(self.model, "xgboost_model")
            print("Model logged to MLflow successfully.")

    def predict(self, test_df):
        """Menggunakan model yang sudah dilatih untuk memprediksi data Test/Masa Depan"""
        X_test = test_df[self.features]
        predictions = self.model.predict(X_test)
        
        # Post-processing: Memastikan tidak ada prediksi penjualan di bawah 0 (karena tidak mungkin minus)
        predictions = np.clip(predictions, 0, None)
        return predictions
