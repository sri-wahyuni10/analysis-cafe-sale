import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm


#load data
df = pd.read_csv('dirty_cafe_sales.csv')

#print(df.head())

#check dubplicate
#print(df.duplicated().sum())
#df = df.drop_duplicates()

#check missing value
#(df.isnull().sum())  in this data, there is much missing value, but is okey

#check data type
#print(df.dtypes)

#change data type
df['Transaction_Date'] = pd.to_datetime(df['Transaction_Date'],format='%m/%d/%Y',errors='coerce')
df['Quantity'] = pd.to_numeric(df['Quantity'], errors='coerce')
df['Price_Per_Unit'] =pd.to_numeric( df['Price_Per_Unit'], errors='coerce')
#df['Total_Spent'] = pd.to_numeric(df['Total_Spent'], errors='coerce')
df['Total_Spent'] = df['Quantity'] * df['Price_Per_Unit']


# Buang baris yang item-nya kosong, harganya NaN, atau kuantitasnya NaN
df = df.dropna(subset=['Item', 'Quantity', 'Price_Per_Unit'])

# Buang juga baris jika ada nilai string 'ERROR' atau 'UNKNOWN' yang tersisa di kolom Item
df = df[~df['Item'].isin(['ERROR', 'UNKNOWN', 'None'])]
# =================================================================

# Baru hitung total spent
df['Total_Spent'] = df['Quantity'] * df['Price_Per_Unit']
#print('data setelah diubah')
#print(df.dtypes)

#print(df['Transaction_Date'])
 

#save data cleaned
df.to_csv('cleaned_cafe_sales.csv', index=False)
data_cleaned = pd.read_csv('cleaned_cafe_sales.csv')

def prepare_elasticity_data(newdata):
    print('Preparing data for elasticity analysis...')
    
    #1. ekstrak fitur waktu
    df_elasticity = newdata.copy()
    df_elasticity['Transaction_Date'] = pd.to_datetime(df_elasticity['Transaction_Date'], errors='coerce')
    df_elasticity['Year'] = df_elasticity['Transaction_Date'].dt.year
    df_elasticity['Month'] = df_elasticity['Transaction_Date'].dt.month
    df_elasticity['week'] = df_elasticity['Transaction_Date'].dt.isocalendar().week
    df_elasticity['day_of_week'] = df_elasticity['Transaction_Date'].dt.dayofweek
    df_elasticity['Is_Weekend'] = df_elasticity['day_of_week'].isin([5, 6]).astype(int)
    
    #2. agregasi data mingguan per item
    aggregated_data = df_elasticity.groupby(['Item', 'Year', 'week']).agg(
        Total_Quantity=('Quantity', 'sum'),
        Avg_price=('Price_Per_Unit', 'mean'),
        Weekend_ratio =('Is_Weekend', 'mean')
    ).reset_index()
    
    
    #filter data minumum (validasi data)
    # Menghapus produk yang datanya terlalu sedikit (misal kurang dari 4 minggu penjualan)
    # karena tidak akan valid jika dipaksa masuk ke model regresi.
    item_counts = aggregated_data['Item'].value_counts()
    valid_items = item_counts[item_counts >= 4].index
    
    df_final_modeling = aggregated_data[aggregated_data['Item'].isin(valid_items)].copy()
    
    #4. check hasil agregasi
    print(f'Agregasi data selesai. Total baris siap model : {len(df_final_modeling)}')
    print(df_final_modeling.head())
    
    return df_final_modeling


#panggil fungsi
#data = prepare_elasticity_data(data_cleaned)

#print(prepared_data.head())

def model_price_elasticity(prepared_data):
    print('modeling price elasticity...')
    
    elasticity_results = []
    
    unique_items = prepared_data['Item'].unique()
    
    for item in unique_items:
        df_item = prepared_data[prepared_data['Item'] == item].copy()
        
        #syart regresi: memerlukan variasi harga dan quantity, jika tidak ada variasi, maka tidak bisa dihitung elastisitasnya
        if len(df_item) < 3 or df_item['Avg_price'].nunique() == 1:

            print(f'Skipping item {item} : Data terlalu sedikit atau tidak ada variasa')
            continue
        
        #transformasi logaritma (long-liner)
        #tambahkan small constant(1e-5) untuk menghindari log(0) jika kuadnity atau harga ada yang nol
        df_item['log_q'] = np.log(df_item['Total_Quantity'] + 1e-5)
        df_item['log_p'] = np.log(df_item['Avg_price'])
        
        #tentukan variable independe x dan dependen y
        #seterakan weekend ration sebagai kontraol variabel agar model lebih akurat
        x = df_item[['log_p', 'Weekend_ratio']]
        x = sm.add_constant(x)  # tambahkan intercept
        y = df_item['log_q']
        
        try:
            #fit model ols(ordinary least square)
            model = sm.OLS(y, x).fit()
            
            #ekstrak nilai elastitas harga (koefisien log_p)
            ped = model.params['log_p']
            p_value = model. pvalues['log_p'] # Mengukur signifikansi statistik
            r_squared = model.rsquared # Mengukur seberapa fit model kita
            
            #klasifikasi karekteristik permintaan menu, menggunakan nilai mutlak PED
            if abs (ped) > 1:
                classification = "Elastits (Sensitif Harga)"
                strategy = " Hati-hati menaikkan harga, diskon bisa meningkatka volume penjualan"
                
            else :
                classification = "Inelastis (Tidak Sensitif Harga)"
                strategy = "Naikkan harga bisa meningkatkan pendapatan, diskon tidak terlalu berpengaruh"
                
            #simpan hasil pemodelan item ke dalam list
            elasticity_results.append({
                'Item': item,
                'Price_Elasticity': ped,
                'P_value': p_value,
                'R_squared': r_squared,
                'Classification': classification,
                'Strategy': strategy,
                'Model_Object': model
            })
        except Exception as e:
            print(f'Error modeling item {item} : {e}')
            
    #konversi hasil modeling ke dalam dataframe
    df_results = pd.DataFrame(elasticity_results)
    print('Modeling price elasticity selesai.')
    print(df_results.drop(columns=['P_value', 'R_squared'], errors='ignore')) # Menampilkan hasil tanpa p-value dan R-squared untuk fokus pada elastisitas dan klasifikasi
    print(df_results.drop(columns=['Model_Object'], errors='ignore').to_string(index=False)) # Menampilkan hasil tanpa objek model dan tanpa index
    return df_results

#print('Memulai analisis price elasticity...')
#t = model_price_elasticity(data)
#print(t)


def simulate_revenue_optimization(prepared_data, elasticity_result):
    print("Simulating revenue optimization...")
    
    optimization_summary = []
    
    #iterasi setiap item yang berhasil di modelkan sebelumnya
    
    for index, row in elasticity_result.iterrows():
        item_name = row['Item']
        model = row['Model_Object']
        
        #dapatkn harga rata-rata saat ini (baseline price)
        #sertakan rata-rata weeken sebgai kontrol variable 
        df_item_data = prepared_data[prepared_data['Item'] == item_name]
        baseline_price = df_item_data['Avg_price'].mean()
        avg_weekend_ratio = df_item_data['Weekend_ratio'].mean()
        
        #simulasikan rentang harga (Skenario: -20% s/d +50% dari harga saat ini)
        # uji 100 titik harga yang berbeda dalam rentang tersebut
        
        price_scenarios = np.linspace(baseline_price * 0.80, baseline_price * 1.50, 100)
        max_revenue = 0
        optimal_price = baseline_price
        predicted_quantities = 0
        
        #hitung estimasi reveneue untuk setiap skenario harag
        
        for p_sim in price_scenarios:
            #transpormasikan harga simulasi ke bentuk logaritma untuk input model
            log_p_asim = np.log(p_sim)

            
            #buat dataframe input untuk prediksi model, sertakan kontrol weekend ratio
            #struktur colum wajis persisi :[const, log_P, Weekend_Ratio]
            input_data = pd.DataFrame({
                'const':[1.0],
                'log_p':[log_p_asim],
                'Weekend_ratio':[avg_weekend_ratio]
                
            })
            
            #prediksi log quantity menggunakan model regresi
            predicted_log_q = model.predict(input_data)[0]
            
            #kembalikan log_q ke skala kuantias asli dengan eksponensial
            predicted_q = np.exp(predicted_log_q)
            
            #hitung revenue = price * quantity
            revenue = p_sim * predicted_q
            
            #update optimal price jika revenue lebih tinggi dari sebelumnya
            if revenue > max_revenue:
                max_revenue = revenue
                optimal_price = p_sim
                predicted_quantities = predicted_q
                predicted_q_at_optimal = predicted_q


        #hitung kondisi awal untuk perbandingan
        baseline_log_q = model.predict(pd.DataFrame({
            'const':[1.0],
            'log_p':[np.log(baseline_price)],
            'Weekend_ratio':[avg_weekend_ratio]
        }))[0]
        baseline_q = np.exp(baseline_log_q)
        baseline_revenue = baseline_price * baseline_q
        
        #hitung persentasi potensi kenaikan revenue
        revenue_lift_pct = ((max_revenue - baseline_revenue) / baseline_revenue) * 100
        
        #simpan hasil optimasi
        optimization_summary.append({
            'Item': item_name,
            'Harga_Saat_Ini': round(baseline_price, 2),
            'Harga_Optimal': round(optimal_price, 2),
            'Perubahan_Harga_%': round(((optimal_price - baseline_price) / baseline_price) * 100, 1),
            'Estimasi_Q_Lama': round(baseline_q, 1),
            'Estimasi_Q_Baru': round(predicted_q_at_optimal, 1),
            'Revenue_Saat_Ini': round(baseline_revenue, 2),
            'Revenue_Optimal': round(max_revenue, 2),
            'Potensi_Kenaikan_Omzet_%': round(revenue_lift_pct, 1)
        })
        
        #konversi hasil simulasi menjadi dataframe
    df_optimization_final = pd.DataFrame(optimization_summary)
    print("Simulasi revenue optimization selesai.")
    print(df_optimization_final.to_string(index=False) )
    
    return df_optimization_final

#df_rekomendasi = simulate_revenue_optimization(data,t)


def plot_price_optimization_curves(prepared_data, elasticity_result):
    print("Plotting price optimization curves...")

    try:
        import seaborn as sns
        sns.set_theme(style='whitegrid')
    except ModuleNotFoundError:
        pass

    for index, row in elasticity_result.iterrows():
        item_name = row['Item']
        model = row['Model_Object']
        
        df_item_data = prepared_data[prepared_data['Item'] == item_name]
        baseline_price = df_item_data['Avg_price'].mean()
        avg_weekend_ratio = df_item_data['Weekend_ratio'].mean()
        
        price_scenarios = np.linspace(baseline_price * 0.70, baseline_price * 1.60, 100)
        predicted_quantities = []
        predicted_revenues = [] # Gunakan satu variabel saja
        
        for p_sim in price_scenarios:
            log_p_sim = np.log(p_sim)
            input_data = pd.DataFrame({
                'const': [1.0],
                'log_p': [log_p_sim],
                'Weekend_ratio': [avg_weekend_ratio]
            })

            predicted_log_q = model.predict(input_data)[0]
            predicted_q = np.exp(predicted_log_q)

            predicted_quantities.append(predicted_q)
            predicted_revenues.append(p_sim * predicted_q)
           
        # Perbaikan: Menggunakan predicted_revenues yang sudah diisi datanya
        max_rev_index = np.argmax(predicted_revenues) 
        optimal_price = price_scenarios[max_rev_index]
        max_revenue = predicted_revenues[max_rev_index]

        # Plotting
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        fig.suptitle(f"Analisis Optimasi Harga untuk Menu: {item_name.upper()}", fontsize=16, fontweight='bold', y=1.05)
        
        ax1.plot(price_scenarios, predicted_quantities, label='Predicted Quantity', color='blue', linewidth=2)
        ax1.scatter(df_item_data['Avg_price'], df_item_data['Total_Quantity'], color='gray', alpha=0.5, label='Data Historis Riil')
        ax1.axvline(x=baseline_price, color='orange', linestyle='--', label=f'Harga Saat Ini (${baseline_price:.2f})')
        ax1.axvline(x=optimal_price, color='green', linestyle='--', label=f'Harga Optimal (${optimal_price:.2f})')
        ax1.set_title("Kurva Permintaan (Demand Curve)")
        ax1.set_xlabel("Harga per Unit ($)")
        ax1.set_ylabel("Total Kuantitas Terjual (Mingguan)")
        ax1.legend()
        
        # --- GRAFIK 2 ---
        ax2.plot(price_scenarios, predicted_revenues, label='Predicted Revenue', color='purple', linewidth=2)
        ax2.axvline(x=baseline_price, color='orange', linestyle='--', label=f'Harga Saat Ini (${baseline_price:.2f})')
        ax2.plot(optimal_price, max_revenue, marker='o', color='red', label=f'Titik Optimal (${optimal_price:.2f})', markersize=10)
        ax2.set_title("Kurva Optimasi Pendapatan (Revenue Curve)")
        ax2.set_xlabel("Harga per Unit ($)")
        ax2.set_ylabel("Estimasi Total Pendapatan ($)")
        ax2.legend()
        
        plt.tight_layout()
        plt.show()
 
df_siap_modeling = prepare_elasticity_data(data_cleaned)
df_hasil_elastisitas = model_price_elasticity(df_siap_modeling)
df_rekomendasi_harga = simulate_revenue_optimization(df_siap_modeling, df_hasil_elastisitas)
plot_price_optimization_curves(df_siap_modeling, df_hasil_elastisitas)

df_rekomendasi_harga.to_csv("rekomendasi_harga_kafe_optimal.csv", index=False)
print("\n[PROYEK SELESAI] File rekomendasi bisnis telah disimpan!")