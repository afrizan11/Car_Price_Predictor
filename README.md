# Car Price Prediction App 🚘

Aplikasi Prediksi Harga Mobil berbasis web menggunakan **Streamlit** dan **Machine Learning** (Regresi Linear). Aplikasi ini memprediksi harga mobil berdasarkan dataset historis penjualan mobil.

## Fitur
- **Prediksi Harga:** Memprediksi harga mobil secara interaktif menggunakan model Linear Regression.
- **Visualisasi Data:** Menampilkan grafik dan insight dari dataset menggunakan Matplotlib dan Seaborn.
- **Antarmuka Web Modern:** UI interaktif, intuitif, dan responsif dengan custom CSS menggunakan Streamlit.

## Struktur Direktori
- `app.py`: Kode utama aplikasi Streamlit.
- `Car_sales.csv`: Dataset penjualan/harga mobil yang digunakan untuk training dan testing model.
- `requirements.txt`: Daftar dependensi library Python yang dibutuhkan untuk menjalankan aplikasi.

## Persyaratan (Requirements)
Aplikasi ini membutuhkan Python 3.7 ke atas. Beberapa library utama yang digunakan meliputi:
- `streamlit`
- `pandas`
- `numpy`
- `matplotlib`
- `seaborn`
- `scikit-learn`

Catatan: Pastikan semua dependensi sudah ada di file `requirements.txt`.

## Cara Instalasi dan Penggunaan

1. **Clone atau Unduh Repository**
   Buka terminal, lalu masuk ke dalam folder proyek:
   ```bash
   cd Car_Price_Prediction
   ```

2. **Buat Virtual Environment (Opsional namun disarankan)**
   ```bash
   python -m venv venv
   # Di Windows:
   venv\Scripts\activate
   # Di Mac/Linux:
   source venv/bin/activate
   ```

3. **Install Dependensi**
   Instal semua library yang dibutuhkan melalui requirements:
   ```bash
   pip install -r requirements.txt
   ```

4. **Jalankan Aplikasi Streamlit**
   Mulai server pengembangan lokal dengan menjalankan:
   ```bash
   streamlit run app.py
   ```

5. **Akses Aplikasi**
   Buka Web Browser menuju URL lokal yang dimunculkan oleh Streamlit, biasanya di `http://localhost:8501`.

## Teknologi yang Digunakan
- [Streamlit](https://streamlit.io/)
- [Scikit-Learn](https://scikit-learn.org/)
- [Pandas](https://pandas.pydata.org/)
- [Matplotlib](https://matplotlib.org/)
- [Seaborn](https://seaborn.pydata.org/)
