"""
Aplikasi Prediksi Harga Mobil
Arie Afriza Pahrozan — 237006012
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# ─── Konfigurasi Halaman ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="Car Price Predictor",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─── Custom CSS (Tema Light Silver / Mobil) ───────────────────────────────────
st.markdown("""
<style>
/* Import Google Font */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    color: #111827;
}

/* Background gradien abu metalik / silver */
.stApp {
    background: linear-gradient(135deg, #e5e7eb, #f3f4f6, #d1d5db);
    min-height: 100vh;
}

/* Sembunyikan sidebar secara default jika memungkinkan */
[data-testid="collapsedControl"] { display: none; }
section[data-testid="stSidebar"] { display: none; }

/* Prediction badge */
.price-badge {
    background: linear-gradient(135deg, #4b5563, #1f2937);
    border-radius: 16px;
    padding: 32px;
    text-align: center;
    box-shadow: 0 8px 32px rgba(0,0,0,0.15);
    margin: 24px 0 32px;
}

.price-label {
    color: rgba(255,255,255,0.8);
    font-size: 14px;
    font-weight: 500;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 8px;
}

.price-value {
    color: #ffffff;
    font-size: 52px;
    font-weight: 700;
    line-height: 1;
}

.price-sub {
    color: rgba(255,255,255,0.6);
    font-size: 13px;
    margin-top: 8px;
}

/* Metric cards */
.metric-card {
    background: rgba(255,255,255,0.8);
    border: 1px solid rgba(0,0,0,0.1);
    border-radius: 12px;
    padding: 20px;
    text-align: center;
    margin-bottom: 16px;
}

.metric-label {
    color: #4b5563;
    font-size: 12px;
    letter-spacing: 1px;
    text-transform: uppercase;
    margin-bottom: 6px;
}

.metric-value {
    color: #111827;
    font-size: 28px;
    font-weight: 700;
}

.metric-unit {
    color: #6b7280;
    font-size: 12px;
}

/* Section header */
.section-title {
    color: #111827;
    font-size: 24px;
    font-weight: 700;
    margin-bottom: 4px;
}

.section-sub {
    color: #4b5563;
    font-size: 14px;
    margin-bottom: 24px;
}

.chart-title {
    color: #111827;
    font-size: 16px;
    font-weight: 600;
    margin-bottom: 2px;
}

.chart-sub {
    color: #4b5563;
    font-size: 12px;
    margin-bottom: 16px;
}

/* Divider */
hr {
    border-color: rgba(0,0,0,0.1) !important;
    margin: 40px 0 !important;
}

/* Info box */
.info-box {
    background: rgba(255,255,255,0.7);
    border-left: 3px solid #374151;
    border-radius: 0 8px 8px 0;
    padding: 16px 20px;
    margin: 16px auto;
    color: #111827;
    font-size: 14px;
    border-top: 1px solid rgba(0,0,0,0.05);
    border-right: 1px solid rgba(0,0,0,0.05);
    border-bottom: 1px solid rgba(0,0,0,0.05);
    max-width: 600px;
    text-align: center;
}

/* Footer */
.footer {
    text-align: center;
    color: #6b7280;
    font-size: 13px;
    padding: 40px 0 20px;
    line-height: 1.6;
}
</style>
""", unsafe_allow_html=True)


# ─── Load & Train Model ───────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    df = pd.read_csv("Car_sales.csv")

    df["Car_Name"] = df["Manufacturer"] + " " + df["Model"]
    df.drop(columns=["Manufacturer", "Model", "Latest_Launch", "Power_perf_factor"], inplace=True)
    df.dropna(subset=["Price_in_thousands"], inplace=True)

    num_cols = df.select_dtypes(include="number").columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    features = ["Engine_size", "Horsepower", "Wheelbase", "Width",
                "Length", "Curb_weight", "Fuel_capacity", "Fuel_efficiency"]
    target = "Price_in_thousands"

    X = df[features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    return model, df, X_test, y_test, y_pred, rmse, r2, features

model, df, X_test, y_test, y_pred, rmse, r2, FEATURES = load_model()
stats = df[FEATURES].describe()


# ─── 1 & 2: Header & Headline ─────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center; padding: 40px 0 40px 0;">
    <div style="font-size:56px; margin-bottom:12px; line-height:1;">🚘</div>
    <h1 style="color:#111827; font-size:42px; font-weight:800; margin-bottom:8px;">
        Car Price Predictor
    </h1>
    <p style="color:#374151; font-size:18px; font-weight:500; margin-bottom:16px;">
        Arie Afriza Pahrozan · 237006012
    </p>
    <p style="color:#4b5563; font-size:15px; max-width:700px; margin: 0 auto; line-height:1.6;">
        Sistem prediksi harga kendaraan berbasis <b>Linear Regression</b> menggunakan metodologi <b>CRISP-DM</b>.
        Aplikasi ini memprediksi estimasi harga jual berdasarkan 8 spesifikasi teknis dan dimensi kendaraan.
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# ─── 3: Spesifikasi Kendaraan & Prediksi ──────────────────────────────────────
st.markdown("<h2 class='section-title'>⚙️ Spesifikasi Kendaraan</h2>", unsafe_allow_html=True)
st.markdown("<p class='section-sub'>Ketik parameter teknis kendaraan di bawah ini untuk mendapatkan estimasi harga secara real-time.</p>", unsafe_allow_html=True)

# Grid Input
c1, c2, c3, c4 = st.columns(4)

with c1:
    engine_size = st.number_input(
        "🔧 Engine Size (Liter)",
        min_value=float(round(stats.loc["min", "Engine_size"], 1)),
        max_value=float(round(stats.loc["max", "Engine_size"], 1)),
        value=float(round(stats.loc["50%", "Engine_size"], 1)),
        step=0.1
    )
    horsepower = st.number_input(
        "⚡ Horsepower (HP)",
        min_value=int(stats.loc["min", "Horsepower"]),
        max_value=int(stats.loc["max", "Horsepower"]),
        value=int(stats.loc["50%", "Horsepower"]),
        step=5
    )

with c2:
    wheelbase = st.number_input(
        "📏 Wheelbase (inch)",
        min_value=float(round(stats.loc["min", "Wheelbase"], 1)),
        max_value=float(round(stats.loc["max", "Wheelbase"], 1)),
        value=float(round(stats.loc["50%", "Wheelbase"], 1)),
        step=0.5
    )
    width = st.number_input(
        "↔️ Width (inch)",
        min_value=float(round(stats.loc["min", "Width"], 1)),
        max_value=float(round(stats.loc["max", "Width"], 1)),
        value=float(round(stats.loc["50%", "Width"], 1)),
        step=0.5
    )

with c3:
    length = st.number_input(
        "↕️ Length (inch)",
        min_value=float(round(stats.loc["min", "Length"], 1)),
        max_value=float(round(stats.loc["max", "Length"], 1)),
        value=float(round(stats.loc["50%", "Length"], 1)),
        step=0.5
    )
    curb_weight = st.number_input(
        "⚖️ Curb Weight (ton)",
        min_value=float(round(stats.loc["min", "Curb_weight"], 2)),
        max_value=float(round(stats.loc["max", "Curb_weight"], 2)),
        value=float(round(stats.loc["50%", "Curb_weight"], 2)),
        step=0.05
    )

with c4:
    fuel_capacity = st.number_input(
        "🛢️ Fuel Capacity (gallon)",
        min_value=float(round(stats.loc["min", "Fuel_capacity"], 1)),
        max_value=float(round(stats.loc["max", "Fuel_capacity"], 1)),
        value=float(round(stats.loc["50%", "Fuel_capacity"], 1)),
        step=0.5
    )
    fuel_efficiency = st.number_input(
        "🌿 Fuel Efficiency (MPG)",
        min_value=int(stats.loc["min", "Fuel_efficiency"]),
        max_value=int(stats.loc["max", "Fuel_efficiency"]),
        value=int(stats.loc["50%", "Fuel_efficiency"]),
        step=1
    )

# Proses Prediksi
input_data = pd.DataFrame([{
    "Engine_size": engine_size, "Horsepower": horsepower, "Wheelbase": wheelbase, "Width": width,
    "Length": length, "Curb_weight": curb_weight, "Fuel_capacity": fuel_capacity, "Fuel_efficiency": fuel_efficiency,
}])

predicted_price = model.predict(input_data)[0]
predicted_price = max(0, predicted_price)

# Tampilkan Hasil
st.markdown(f"""
<div class="price-badge">
    <div class="price-label">Estimated Market Price</div>
    <div class="price-value">${predicted_price:,.1f}K</div>
    <div class="price-sub">≈ Rp {predicted_price * 16_000:,.0f} (kurs estimasi)</div>
</div>
""", unsafe_allow_html=True)

if predicted_price < 15:
    segment, seg_color, seg_icon = "Budget / Economy", "#059669", "💚"
elif predicted_price < 25:
    segment, seg_color, seg_icon = "Mid-Range", "#2563eb", "💙"
elif predicted_price < 40:
    segment, seg_color, seg_icon = "Premium", "#d97706", "🌟"
else:
    segment, seg_color, seg_icon = "Luxury", "#db2777", "💎"

st.markdown(f"""
<div class="info-box">
    {seg_icon} <b>Segmen Pasar:</b>
    <span style="color:{seg_color}; font-weight:600;"> {segment}</span>
    &nbsp; Rentang harga yang diprediksi sesuai dengan kelas kendaraan ini.
</div>
""", unsafe_allow_html=True)


st.markdown("---")

# ─── 4: Tentang Model & Evaluasi ──────────────────────────────────────────────
st.markdown("<h2 class='section-title'>📊 Tentang Model & Evaluasi</h2>", unsafe_allow_html=True)
st.markdown("<p class='section-sub'>Evaluasi performa model Regresi Linear dan visualisasi data penjualan dari dataset <b>Car_sales</b>.</p>", unsafe_allow_html=True)

# Metrics Model (Grid)
col_m1, col_m2, col_m3 = st.columns([1,1,2])
with col_m1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Akurasi (R² Score)</div>
        <div class="metric-value">{r2:.3f}</div>
        <div class="metric-unit">Variasi data yang dijelaskan</div>
    </div>
    """, unsafe_allow_html=True)
with col_m2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Rata-rata Error (RMSE)</div>
        <div class="metric-value">${rmse:.2f}K</div>
        <div class="metric-unit">Simpangan harga prediksi</div>
    </div>
    """, unsafe_allow_html=True)
with col_m3:
    st.markdown("""
    <div style="background:rgba(255,255,255,0.5); padding:16px; border-radius:12px; height:100%;">
        <strong style="color:#111827; font-size:14px;">Insight Model:</strong><br>
        <span style="color:#4b5563; font-size:13px; line-height:1.5;">
            Model dilatih menggunakan rasio 80:20. Nilai R² sebesar <b>0.746</b> menunjukkan bahwa algoritma 
            mampu memprediksi harga dengan akurasi yang memadai berdasarkan 8 spesifikasi teknis tersebut.
        </span>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# Set global matplotlib style
plt.style.use('default')
top10 = df.nlargest(10, "Sales_in_thousands").reset_index(drop=True)

# Grafik Baris 1: Actual vs Predicted & Distribusi
col_g1, col_g2 = st.columns(2, gap="large")

with col_g1:
    st.markdown("<div class='chart-title'>📈 Actual vs Predicted Price</div>", unsafe_allow_html=True)
    st.markdown("<div class='chart-sub'>Sebaran prediksi model pada data uji</div>", unsafe_allow_html=True)

    fig1, ax1 = plt.subplots(figsize=(6, 4))
    fig1.patch.set_facecolor("none")
    ax1.set_facecolor("none")

    ax1.scatter(y_test, y_pred, alpha=0.7, color="#3b82f6", edgecolors="#1e3a8a", linewidths=0.5, s=55, zorder=3)
    lims = [min(y_test.min(), y_pred.min()) - 2, max(y_test.max(), y_pred.max()) + 2]
    ax1.plot(lims, lims, "r--", linewidth=1.5, alpha=0.7, label="Perfect Fit", zorder=2)
    ax1.axhline(predicted_price, color="#ea580c", linewidth=1.5, linestyle=":", alpha=0.9, label="Prediksi Saat Ini")

    ax1.set_xlabel("Actual Price ($K)", color="#374151", fontsize=9)
    ax1.set_ylabel("Predicted Price ($K)", color="#374151", fontsize=9)
    ax1.tick_params(colors="#374151", labelsize=8.5)
    ax1.spines[:].set_color("#d1d5db")
    ax1.grid(color=(0, 0, 0, 0.05), linestyle="--", linewidth=0.5)
    ax1.legend(fontsize=8, facecolor="#f3f4f6", edgecolor="#d1d5db")
    st.pyplot(fig1, use_container_width=True)
    plt.close(fig1)

with col_g2:
    st.markdown("<div class='chart-title'>📊 Distribusi Harga Keseluruhan</div>", unsafe_allow_html=True)
    st.markdown("<div class='chart-sub'>Histogram dataset dengan penanda prediksi saat ini</div>", unsafe_allow_html=True)

    fig2, ax2 = plt.subplots(figsize=(6, 4))
    fig2.patch.set_facecolor("none")
    ax2.set_facecolor("none")

    prices = df["Price_in_thousands"].dropna()
    n, bins, patches = ax2.hist(prices, bins=20, color="#94a3b8", alpha=0.75, edgecolor="#64748b", linewidth=0.5)
    
    for patch, left, right in zip(patches, bins[:-1], bins[1:]):
        if left <= predicted_price < right:
            patch.set_facecolor("#f59e0b")
            patch.set_alpha(1.0)

    ax2.axvline(predicted_price, color="#d97706", linewidth=2, linestyle="--", label=f"Prediksi: ${predicted_price:.1f}K")
    ax2.set_xlabel("Price ($K)", color="#374151", fontsize=9)
    ax2.set_ylabel("Frekuensi", color="#374151", fontsize=9)
    ax2.tick_params(colors="#374151", labelsize=8.5)
    ax2.spines[:].set_color("#d1d5db")
    ax2.grid(color=(0, 0, 0, 0.05), linestyle="--", linewidth=0.5, alpha=0.5)
    ax2.legend(fontsize=8, facecolor="#f3f4f6", edgecolor="#d1d5db")
    st.pyplot(fig2, use_container_width=True)
    plt.close(fig2)

st.markdown("<br>", unsafe_allow_html=True)

# Grafik Baris 2: Top 10 Sales & Top 10 Price
col_g3, col_g4 = st.columns(2, gap="large")

with col_g3:
    st.markdown("<div class='chart-title'>🏆 Top 10 Mobil Terlaris</div>", unsafe_allow_html=True)
    st.markdown("<div class='chart-sub'>Berdasarkan volume penjualan (ribu unit)</div>", unsafe_allow_html=True)

    fig3, ax3 = plt.subplots(figsize=(6, 4))
    fig3.patch.set_facecolor("none")
    ax3.set_facecolor("none")
    
    colors = plt.cm.Blues_r(np.linspace(0.2, 0.8, 10))
    bars = ax3.barh(top10["Car_Name"][::-1], top10["Sales_in_thousands"][::-1], color=colors, height=0.65)
    
    for bar, val in zip(bars, top10["Sales_in_thousands"][::-1]):
        ax3.text(bar.get_width() + 4, bar.get_y() + bar.get_height()/2, f"{val:.0f}K", va="center", ha="left", color="#111827", fontsize=8.5, fontweight="600")

    ax3.set_xlim(0, top10["Sales_in_thousands"].max() * 1.18)
    ax3.set_xlabel("Sales (thousands)", color="#374151", fontsize=9)
    ax3.tick_params(colors="#374151", labelsize=8.5)
    ax3.spines[:].set_visible(False)
    ax3.grid(axis="x", color=(0, 0, 0, 0.05), linestyle="--", linewidth=0.5)
    st.pyplot(fig3, use_container_width=True)
    plt.close(fig3)

with col_g4:
    st.markdown("<div class='chart-title'>💰 Harga Top 10 Terlaris</div>", unsafe_allow_html=True)
    st.markdown("<div class='chart-sub'>Perbandingan harga mobil paling diminati pasar</div>", unsafe_allow_html=True)

    fig4, ax4 = plt.subplots(figsize=(6, 4))
    fig4.patch.set_facecolor("none")
    ax4.set_facecolor("none")
    
    colors2 = plt.cm.Oranges_r(np.linspace(0.2, 0.85, 10))
    bars4 = ax4.barh(top10["Car_Name"][::-1], top10["Price_in_thousands"][::-1], color=colors2, height=0.65)
    
    for bar, val in zip(bars4, top10["Price_in_thousands"][::-1]):
        ax4.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2, f"${val:.1f}K", va="center", ha="left", color="#9a3412", fontsize=8.5, fontweight="600")

    ax4.axvline(predicted_price, color="#4f46e5", linewidth=1.5, linestyle="--", label=f"Prediksi: ${predicted_price:.1f}K")
    ax4.legend(fontsize=8, facecolor="#f3f4f6", edgecolor="#d1d5db")
    
    ax4.set_xlim(0, top10["Price_in_thousands"].max() * 1.2)
    ax4.set_xlabel("Price ($K)", color="#374151", fontsize=9)
    ax4.tick_params(colors="#374151", labelsize=8.5)
    ax4.spines[:].set_visible(False)
    ax4.grid(axis="x", color=(0, 0, 0, 0.05), linestyle="--", linewidth=0.5)
    st.pyplot(fig4, use_container_width=True)
    plt.close(fig4)

st.markdown("<br>", unsafe_allow_html=True)

# Heatmap
with st.expander("🔎 Lihat Correlation Matrix (Hubungan Antar-Variabel)", expanded=False):
    fig5, ax5 = plt.subplots(figsize=(10, 5))
    fig5.patch.set_facecolor("none")
    ax5.set_facecolor("none")

    corr_cols = ["Sales_in_thousands", "__year_resale_value", "Price_in_thousands",
                 "Engine_size", "Horsepower", "Wheelbase", "Width", "Length",
                 "Curb_weight", "Fuel_capacity", "Fuel_efficiency"]
    corr = df[corr_cols].corr()

    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                ax=ax5, cbar_kws={"shrink": 0.8}, annot_kws={"size": 8},
                linewidths=0.3, linecolor=(0, 0, 0, 0.1))

    ax5.tick_params(colors="#374151", labelsize=8.5, rotation=45)
    st.pyplot(fig5, use_container_width=True)
    plt.close(fig5)

st.markdown("---")

# ─── 5: Footer ────────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
    Car Price Prediction System &nbsp;·&nbsp;
    Arie Afriza Pahrozan (237006012) &nbsp;·&nbsp;
    <a href="https://github.com/afrizan11" target="_blank" style="color: #4b5563; text-decoration: none; font-weight: 600; border-bottom: 1px dashed #9ca3af;">GitHub</a>
    <br><br>Data Science Project — CRISP-DM Methodology
</div>
""", unsafe_allow_html=True)
