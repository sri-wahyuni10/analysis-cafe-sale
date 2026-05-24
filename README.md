# analysis-cafe-sale
This is a first code i made for learning numpy and pandas

[Mulai]
   │
   ▼
[1. Load Data] ──> Gunakan Pandas untuk membaca 'dirty_cafe_sales.csv'
   │
   ▼
[2. Modul Pembersihan Data (Data Cleaning & Wrangling)]
   │
   ├──> Bersihkan Kolom 'Item': Hapus / filter baris bernilai 'ERROR' atau 'UNKNOWN'
   ├──> Bersihkan Kolom Numerik: Ubah 'Quantity' & 'Price Per Unit' ke tipe Float/Int
   ├──> Handle Missing Data: Isi nilai kosong/eror (misal dengan median produk atau hitung ulang lewat rumus)
   ├──> Perbaiki Formula: Hitung ulang 'Total Spent' = Quantity * Price Per Unit
   └──> Standarisasi Waktu: Ubah 'Transaction Date' ke format Datetime YYYY-MM-DD
   │
   ▼
[3. Modul Agregasi (Mempersiapkan Data Elastisitas)]
   │
   ├──> Ekstrak Fitur: Buat kolom baru (Month, Day of Week, Is_Weekend)
   └──> Group By Data: Kelompokkan data per produk berdasarkan interval waktu (misal: Mingguan)
        untuk mendapatkan total kuantitas terjual (Q) pada rata-rata tingkat harga (P) tertentu.
   │
   ▼
[4. Modul Pemodelan Elastisitas Harga (Log-Linear Regression Loop)]
   │
   ▼ Looping untuk setiap jenis Item unik (Coffee, Tea, Sandwich, dll):
   │
   ├──> Ambil data histori (P dan Q) mingguan untuk Item saat ini
   ├──> Transformasi Logaritma: Hitung ln(Q) dan ln(P)
   ├──> Fit Model (Menggunakan Statsmodels / Scikit-Learn):
   │    Formula: OLS -> ln(Q) ~ ln(P) + Is_Weekend
   ├──> Ekstrak Koefisien (Beta 1): Nilai Koefisien ln(P) = Nilai Elastisitas (PED)
   └──> Klasifikasi:
        ├── Jika |PED| > 1  ──> Simpan sebagai menu "ELASTIS" (Sensitif Harga)
        └── Jika |PED| <= 1 ──> Simpan sebagai menu "INELASTIS" (Kurang Sensitif)
   │
   ▼ Selesai Looping
   │
   ▼
[5. Modul Optimasi & Simulasi Pendapatan]
   │
   ├──> Definisikan Fungsi Revenue: R(P) = P * Q_predicted(P)
   ├──> Lakukan iterasi simulasi rentang harga baru (misal: rentang harga awal - 20% s/d + 50%)
   └──> Cari Nilai Maksimum: Tentukan Titik Harga Optimal ("Sweet Spot") yang menghasilkan Revenue tertinggi
   │
   ▼
[6. Output & Visualisasi]
   │
   ├──> Plot Kurva Permintaan (Demand Curve) & Kurva Pendapatan (Revenue Optimization Curve)
   └──> Export Dataframe hasil akhir: [Nama Menu, Harga Lama, Harga Optimal, Estimasi Kenaikan Revenue]
   │
   ▼
[Selesai]
