import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from prophet import Prophet
import logging
import numpy as np  # tambahan untuk label

# Matikan log berisik
logging.getLogger("cmdstanpy").disabled = True
logging.getLogger("prophet.plot").disabled = True

st.set_page_config(page_title="Prediksi Penjualan Kopi", layout="wide")

st.title("☕ Prediksi Penjualan Kopi dengan Prophet")
st.markdown("Masukkan jumlah hari yang ingin diprediksi, lalu klik tombol!")

# 1. Load data
@st.cache_data
def load_data():
    df = pd.read_csv('penjualan_kopi_harian.csv')
    df['Tanggal'] = pd.to_datetime(df['Tanggal'])
    df = df.rename(columns={'Tanggal': 'ds', 'Penjualan': 'y'})
    return df

df_prophet = load_data()

# Tampilkan data asli
with st.expander("Lihat Data Historis"):
    st.dataframe(df_prophet.tail(10))
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(df_prophet['ds'], df_prophet['y'], 'k.', label='Aktual')
    ax.set_title('Penjualan Kopi Historis')
    ax.set_xlabel('Tanggal')
    ax.set_ylabel('Jumlah Gelas')
    ax.grid(True)
    st.pyplot(fig)

# 2. Input pengguna
st.sidebar.header("Pengaturan Prediksi")
periods = st.sidebar.number_input("Jumlah hari ke depan untuk prediksi",
                                  min_value=1, max_value=90, value=7, step=1)
add_holidays = st.sidebar.checkbox("Tambah hari libur Indonesia (Lebaran, Natal, dll)", value=True)

if st.sidebar.button("Jalankan Prediksi", type="primary"):
    with st.spinner("Sedang melatih model Prophet..."):
        model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False,
            seasonality_mode='multiplicative'
        )
        if add_holidays:
            model.add_country_holidays(country_name='ID')
        
        model.fit(df_prophet)
        
        future = model.make_future_dataframe(periods=periods)
        forecast = model.predict(future)
    
    # 3. Tampilkan hasil
    st.success("Prediksi selesai!")
    
    # Plot forecast utama (full view)
    fig_forecast = model.plot(forecast)
    ax = fig_forecast.gca()
    ax.set_title(f'Prediksi Penjualan Kopi {periods} Hari ke Depan (Full View)')
    st.pyplot(fig_forecast)
    
    # ────────────────────────────────────────────────
    # VISUALISASI KHUSUS: Prediksi X hari ke depan
    # ────────────────────────────────────────────────
    st.subheader(f"Zoom: Prediksi {periods} Hari ke Depan")
    
    # Tentukan berapa hari ke belakang untuk konteks (maks 30 atau 2×periods)
    lookback = min(30, max(14, periods * 2))
    
    # Data aktual untuk lookback hari terakhir
    last_actual = df_prophet.tail(lookback)
    
    # Prediksi masa depan (X hari)
    future_only = forecast.tail(periods)
    
    # Prediksi overlap + future (untuk garis nyambung)
    overlap_days = min(lookback, len(forecast) - periods)
    plot_forecast = forecast.iloc[-(overlap_days + periods):]
    
    fig_zoom, ax_zoom = plt.subplots(figsize=(10, 5.5))
    
    # Aktual (titik + garis)
    ax_zoom.plot(last_actual['ds'], last_actual['y'], 'o-', 
                 color='black', linewidth=1.5, markersize=6, label='Aktual (terakhir)')
    
    # Prediksi (garis putus-putus + area)
    ax_zoom.plot(plot_forecast['ds'], plot_forecast['yhat'], '--', 
                 color='blue', linewidth=2.5, label='Prediksi')
    
    # Area uncertainty HANYA di masa depan
    future_mask = plot_forecast['ds'] > df_prophet['ds'].max()
    ax_zoom.fill_between(plot_forecast['ds'][future_mask],
                         plot_forecast['yhat_lower'][future_mask],
                         plot_forecast['yhat_upper'][future_mask],
                         color='blue', alpha=0.18, label='Rentang 80%')
    
    # Tambah label nilai di setiap titik prediksi (supaya jelas)
    for i, row in future_only.iterrows():
        ax_zoom.text(row['ds'], row['yhat'] + 3, f"{int(row['yhat'])}", 
                     fontsize=9, ha='center', va='bottom', color='darkblue',
                     bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=1))
    
    ax_zoom.set_title(f'Prediksi Detail {periods} Hari ke Depan (dari data terakhir)')
    ax_zoom.set_xlabel('Tanggal')
    ax_zoom.set_ylabel('Jumlah Gelas Kopi')
    ax_zoom.legend()
    ax_zoom.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    st.pyplot(fig_zoom)
    
    # Plot components (tetap)
    st.subheader("Komponen Prediksi")
    fig_components = model.plot_components(forecast)
    st.pyplot(fig_components)
    
    # Tabel prediksi depan
    st.subheader(f"Detail Prediksi {periods} Hari ke Depan")
    future_pred = future_only[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].copy()
    future_pred['yhat'] = future_pred['yhat'].round(0).astype(int)
    future_pred['yhat_lower'] = future_pred['yhat_lower'].round(0).astype(int)
    future_pred['yhat_upper'] = future_pred['yhat_upper'].round(0).astype(int)
    future_pred = future_pred.rename(columns={
        'ds': 'Tanggal', 
        'yhat': 'Prediksi (gelas)', 
        'yhat_lower': 'Min (80% CI)', 
        'yhat_upper': 'Max (80% CI)'
    })
    st.dataframe(future_pred)
    
    # Download
    csv = future_pred.to_csv(index=False).encode('utf-8')
    st.download_button("Download Prediksi (CSV)", csv, "prediksi_kopi.csv", "text/csv")

# Footer
st.markdown("---")
st.caption("Dibuat dengan :fire: oleh **Adi Setiawan** | Menggunakan Prophet & Streamlit")
