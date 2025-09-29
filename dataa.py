import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error
import numpy as np

# --- Fungsi untuk Memuat dan Memproses Data ---
@st.cache_data
def load_and_process_data(file_path):
    """
    Memuat data dari file CSV, memilih fitur yang relevan,
    dan menangani nilai yang hilang.
    """
    try:
        # Memuat dataset
        df = pd.read_csv(file_path)

        # Memilih fitur (features) dan target
        # **PENTING**: Sesuaikan nama kolom ini jika berbeda di file Anda!
        features = ['periodYear', 'period']
        target = 'cpi'
        
        # Membuat salinan untuk menghindari SettingWithCopyWarning
        df_selected = df[features + [target]].copy()

        # Menghapus baris dengan nilai yang hilang (missing values)
        df_selected.dropna(inplace=True)

        return df_selected, features, target

    except FileNotFoundError:
        st.error(f"File tidak ditemukan di path: {file_path}")
        st.info("Pastikan file 'Consumer_Price_Index_in_Denver.csv' berada di direktori yang sama dengan script ini.")
        return None, None, None
    except KeyError as e:
        st.error(f"Kolom tidak ditemukan: {e}. Pastikan nama kolom di dalam script (features & target) sesuai dengan file CSV Anda.")
        return None, None, None


# --- Fungsi untuk Melatih Model ---
def train_model(df, features, target):
    """
    Membagi data dan melatih model Decision Tree Regressor.
    """
    # Mendefinisikan X dan y
    X = df[features]
    y = df[target]

    # Membagi data menjadi data latih (train) dan data uji (test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Membuat dan melatih model
    model = DecisionTreeRegressor(random_state=42)
    model.fit(X_train, y_train)

    # Mengevaluasi model (opsional, untuk informasi)
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    
    return model, mse

# --- UI Streamlit ---

# Judul Aplikasi
st.title('Prediksi Consumer Price Index (CPI) Denver 📈')
st.write(
    "Aplikasi ini menggunakan model *Decision Tree* untuk memprediksi nilai CPI "
    "berdasarkan tahun dan periode (bulan/semester)."
)

# Memuat data
file_name = 'Consumer_Price_Index_in_Denver.csv'
data, features, target = load_and_process_data(file_name)

if data is not None:
    # Melatih model
    model, mse = train_model(data, features, target)

    st.sidebar.header('Input Parameter Prediksi')
    st.sidebar.write('Masukkan nilai untuk melakukan prediksi.')

    # Membuat input dari pengguna di sidebar
    # Mengambil nilai min/max dari data untuk slider
    min_year = int(data['periodYear'].min())
    max_year = int(data['periodYear'].max())
    
    # Input Tahun
    year_input = st.sidebar.slider(
        'Tahun', 
        min_value=min_year, 
        max_value=max_year + 5, # Memberi ruang untuk prediksi masa depan
        value=max_year 
    )

    # Input Periode (asumsi 'period' adalah bulan atau semester)
    period_input = st.sidebar.number_input(
        'Periode (misal: 6 untuk Juni/Semester 1, 12 for Des/Semester 2)',
        min_value=1,
        max_value=12,
        value=6
    )

    # Tombol untuk prediksi
    if st.sidebar.button('🚀 Prediksi CPI'):
        # Membuat dataframe dari input pengguna
        input_df = pd.DataFrame({
            'periodYear': [year_input],
            'period': [period_input]
        })
        
        # Melakukan prediksi
        prediction = model.predict(input_df)
        
        st.subheader('Hasil Prediksi')
        st.metric(label="Prediksi Nilai CPI", value=f"{prediction[0]:.2f}")
    
    # Menampilkan informasi tambahan
    st.markdown("---")
    st.subheader("Informasi Model")
    st.write(f"Model yang digunakan: **Decision Tree Regressor**")
    st.write(f"Mean Squared Error (MSE) pada data uji: **{mse:.2f}**")
    
    # Menampilkan cuplikan data
    st.subheader("Cuplikan Data yang Digunakan")
    st.dataframe(data.head())