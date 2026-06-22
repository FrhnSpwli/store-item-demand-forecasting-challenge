import argparse
import os
import pandas as pd
from data_loader import DataLoader
from xgboost_model import XGBoostForecaster
from prophet_model import ProphetForecaster

def run_xgboost_pipeline():
    """Menjalankan seluruh tahapan (Pipeline) untuk melatih XGBoost Model"""
    print("\n--- Running Global XGBoost Pipeline ---")
    
    # 1. Panggil Dapur Data Loader untuk menyiapkan bahan
    loader = DataLoader()
    train_df, test_df = loader.get_xgboost_data()
    
    # 2. Panggil Dapur XGBoost untuk melatih bahan tersebut
    xgb_model = XGBoostForecaster()
    xgb_model.train_and_evaluate(train_df)
    
    # 3. Minta model untuk memprediksi data ujian (test_df)
    print("Generating predictions for test data...")
    predictions = xgb_model.predict(test_df)
    
    # 4. Ambil format submission yang diminta Kaggle (hanya kolom 'id' dan 'sales')
    submission = test_df[['id']].copy()
    submission['sales'] = predictions
    
    # 5. Simpan hasil sebagai CSV di folder output
    output_dir = 'output'
    os.makedirs(output_dir, exist_ok=True) # Buat folder 'output' jika belum ada
    out_path = os.path.join(output_dir, 'submission_xgboost.csv')
    submission.to_csv(out_path, index=False)
    print(f"XGBoost predictions saved to {out_path}")

def run_prophet_pipeline():
    """Menjalankan seluruh tahapan (Pipeline) untuk melatih Prophet Model"""
    print("\n--- Running Subset Prophet Pipeline ---")
    
    # 1. Panggil Data Loader
    loader = DataLoader()
    # Demonstrasi: Kita hanya memanggil data untuk Store 1, dan Item 1, 2, 3 saja agar cepat selesai.
    train_df, test_df = loader.get_prophet_data(store_id=1, item_ids=[1, 2, 3])
    
    # 2. Panggil Prophet Model dan latih
    prophet_model = ProphetForecaster(store_id=1, item_ids=[1, 2, 3])
    predictions_df = prophet_model.train_and_predict(train_df, test_df)
    
    # 3. Simpan prediksi jika ada hasilnya
    if predictions_df is not None:
        output_dir = 'output'
        os.makedirs(output_dir, exist_ok=True)
        out_path = os.path.join(output_dir, 'submission_prophet_subset.csv')
        predictions_df.to_csv(out_path, index=False)
        print(f"Prophet predictions saved to {out_path}")
    else:
        print("No predictions generated.")

# Blok ini adalah "Pintu Masuk Utama" (Entry Point) dari script Python ini.
# Hanya akan dieksekusi jika Anda memanggil script ini dari terminal menggunakan `python pipeline.py`
if __name__ == "__main__":
    # Argparse berfungsi untuk menerima perintah dari luar (terminal command line arguments)
    # Contoh penggunaan di terminal: python src/pipeline.py --model xgboost
    parser = argparse.ArgumentParser(description="Store Item Demand Forecasting Pipeline")
    parser.add_argument('--model', type=str, choices=['xgboost', 'prophet', 'all'], default='all',
                        help='Model pipeline to run (xgboost, prophet, or all)')
    
    args = parser.parse_args()
    
    # Menjalankan fungsi sesuai dengan perintah di terminal
    if args.model in ['xgboost', 'all']:
        run_xgboost_pipeline()
        
    if args.model in ['prophet', 'all']:
        run_prophet_pipeline()
