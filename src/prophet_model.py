import pandas as pd
import numpy as np
from prophet import Prophet

class ProphetForecaster:
    """
    Kelas untuk melatih model Meta Prophet.
    Prophet adalah model open-source buatan Facebook (Meta).
    Berbeda dengan XGBoost, Prophet sangat hebat secara spesifik di 'Univariate Time Series'
    yaitu memprediksi masa depan murni berdasarkan urutan waktu dan pola kalender (musiman, hari libur),
    tanpa membutuhkan fitur lain.
    """
    def __init__(self, store_id=1, item_ids=[1, 2, 3]):
        self.store_id = store_id
        self.item_ids = item_ids
        self.models = {} # Dictionary untuk menyimpan ratusan/ribuan model

    def prepare_prophet_df(self, df):
        """
        Aturan Mutlak Prophet: 
        Prophet sangat manja. Ia HANYA bisa menerima DataFrame dengan 2 kolom spesifik:
        1. 'ds' (datestamp) -> Kolom berisi tanggal
        2. 'y' -> Kolom berisi target yang ingin diprediksi (contoh: sales)
        Fungsi ini melakukan rename (mengganti nama) kolom agar sesuai dengan format yang diminta Prophet.
        """
        prophet_df = df[['date', 'sales']].copy()
        prophet_df.rename(columns={'date': 'ds', 'sales': 'y'}, inplace=True)
        return prophet_df

    def train_and_predict(self, train_df, test_df):
        print(f"Training Prophet models for Store {self.store_id}, Items {self.item_ids}...")
        
        predictions_list = []
        
        # PROPHET LOOP: 
        # Prophet HANYA BISA melatih 1 kombinasi urutan waktu pada satu waktu.
        # Jadi jika ada 10 Toko dan 50 Item, kita harus menggunakan Looping For
        # untuk membuat dan melatih 500 Model Prophet yang berbeda secara individual!
        for item_id in self.item_ids:
            print(f"  Training model for Item {item_id}...")
            
            # 1. Ekstrak data yang HANYA milik Toko X dan Item Y
            item_train = train_df[(train_df['store'] == self.store_id) & (train_df['item'] == item_id)]
            prophet_train = self.prepare_prophet_df(item_train)
            
            # 2. Inisialisasi Model Prophet
            model = Prophet(
                yearly_seasonality=True,  # Beritahu Prophet untuk mencari pola tahunan (Misal: Desember selalu naik)
                weekly_seasonality=True,  # Beritahu Prophet untuk mencari pola mingguan (Misal: Sabtu selalu ramai)
                daily_seasonality=False   # False karena data kita harian, bukan data jam-jaman.
            )
            
            # 3. Proses Latih Model (Fit)
            model.fit(prophet_train)
            self.models[item_id] = model # Simpan modelnya ke dalam Dictionary
            
            # 4. Filter data Test masa depan khusus untuk Item Y
            item_test = test_df[(test_df['store'] == self.store_id) & (test_df['item'] == item_id)]
            
            if len(item_test) > 0:
                # Siapkan format 'ds' untuk diprediksi
                future = item_test[['date']].copy()
                future.rename(columns={'date': 'ds'}, inplace=True)
                
                # 5. Prediksi Masa Depan (Forecast)
                forecast = model.predict(future)
                
                # Prophet menghasilkan banyak kolom (seperti batas atas, batas bawah dsb).
                # Namun kolom prediksi utamanya bernama 'yhat' (Y-hat / Prediksi Y).
                pred_df = item_test[['id']].copy()
                pred_df['sales'] = forecast['yhat'].values
                pred_df['sales'] = np.clip(pred_df['sales'], 0, None) # Cegah prediksi bernilai minus
                predictions_list.append(pred_df)
                
        # Menggabungkan kembali semua prediksi masing-masing item ke dalam 1 tabel utuh (DataFrame)
        if len(predictions_list) > 0:
            final_predictions = pd.concat(predictions_list)
            return final_predictions
        return None
