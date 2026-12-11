import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error
from io import BytesIO

# ==========================================
# KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(
    page_title="EggPrice Analytics",
    page_icon="🥚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# DESAIN CSS - SOFT PINK
# ==========================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');

/* ---------- FONT (ikon Streamlit sengaja TIDAK ditimpa) ---------- */
html, body, .stApp, .stMarkdown, .stMarkdown p, p, label, h1, h2, h3, h4,
button, input, textarea, [data-testid="stSidebar"] p,
[data-testid="stSidebar"] label, [data-testid="stFileUploader"] small,
[data-testid="stFileUploaderDropzoneInstructions"] * {
    font-family: 'Poppins', sans-serif;
}

/* Pertahankan font ikon bawaan Streamlit agar teks seperti
   "keyboard_double_arrow_left" / "upload" tidak muncul sebagai tulisan */
span[data-testid="stIconMaterial"],
.material-symbols-rounded,
.material-symbols-outlined,
.material-icons {
    font-family: 'Material Symbols Rounded', 'Material Icons' !important;
    font-feature-settings: 'liga';
    -webkit-font-feature-settings: 'liga';
}

/* ---------- LATAR & LAYOUT ---------- */
.stApp {
    background-color: #FFFFFF;
}

[data-testid="stHeader"] {
    background-color: #FFFFFF;
}

.block-container {
    padding-top: 3rem;
    padding-bottom: 2rem;
    max-width: 1250px;
}

/* ---------- SIDEBAR ---------- */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #F7F7F7 0%, #F7F7F7 100%);
    border-right: 1px solid #E8E8E8;
}

[data-testid="stSidebar"] * {
    color: #1F1F1F;
}

[data-testid="stSidebar"] hr {
    border-color: #E2E2E2;
    margin: 14px 0;
}

[data-testid="stSidebar"] [role="radiogroup"] {
    gap: 6px;
}

[data-testid="stSidebar"] [role="radiogroup"] label {
    padding: 4px 0;
}

[data-testid="stSidebar"] h4 {
    font-size: 15px !important;
    margin-bottom: 8px;
}

/* ---------- JUDUL ---------- */
h1, h2, h3 {
    color: #1F1F1F !important;
    font-weight: 800 !important;
}

.main-title {
    font-size: 30px;
    font-weight: 800;
    color: #C2467A;
    line-height: 1.3;
    margin-bottom: 6px;
}

.subtitle {
    color: #6E6E6E;
    font-size: 14px;
    line-height: 1.6;
    margin-bottom: 28px;
}

.section-title {
    font-size: 19px;
    font-weight: 700;
    color: #1F1F1F;
    margin-top: 28px;
    margin-bottom: 14px;
}

/* ---------- KARTU ---------- */
.stat-card {
    background: #F5F5F5;
    border: 1px solid #E6E6E6;
    border-radius: 16px;
    padding: 20px 22px;
    box-shadow: 0 3px 10px rgba(0, 0, 0, 0.10);
    min-height: 125px;
    height: 100%;
    box-sizing: border-box;
}

.stat-label {
    color: #6E6E6E;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.5px;
    line-height: 1.4;
    margin-bottom: 10px;
}

.stat-value {
    color: #C2467A;
    font-size: 24px;
    font-weight: 800;
    line-height: 1.25;
    margin-bottom: 8px;
    overflow-wrap: anywhere;
}

.stat-caption {
    color: #8A8A8A;
    font-size: 12px;
    line-height: 1.5;
}

.info-card {
    background: #F5F5F5;
    border: 1px solid #E6E6E6;
    border-radius: 16px;
    padding: 22px 24px;
    margin-bottom: 16px;
    box-shadow: 0 3px 10px rgba(0, 0, 0, 0.08);
}

.info-card b {
    display: block;
    margin-bottom: 4px;
}

.info-card p {
    color: #555555;
    line-height: 1.7;
    margin: 0 0 14px 0;
}

.info-card p:last-child {
    margin-bottom: 0;
}

.info-card h3 {
    margin: 0 0 10px 0;
    padding: 0;
}

/* ---------- TOMBOL ---------- */
div.stButton > button,
div.stDownloadButton > button {
    background: linear-gradient(90deg, #C2467A, #DD6A97);
    color: #FFFFFF;
    border: none;
    border-radius: 11px;
    padding: 11px 22px;
    font-family: 'Poppins', sans-serif;
    font-weight: 700;
    transition: 0.2s;
}

div.stButton > button:hover,
div.stDownloadButton > button:hover {
    background: #A63768;
    color: #FFFFFF;
    border: none;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.25);
}

div.stButton > button p,
div.stDownloadButton > button p {
    color: #FFFFFF !important;
}

/* ---------- UPLOADER ---------- */
[data-testid="stFileUploader"] {
    background: #F5F5F5;
    border: 1px dashed #C2467A;
    border-radius: 13px;
    padding: 12px;
}

[data-testid="stFileUploaderDropzone"] {
    background: #FFFFFF;
    border: none;
    padding: 14px;
}

[data-testid="stFileUploaderDropzone"] button {
    background: #F5F5F5;
    border: 1px solid #DDDDDD;
    color: #1F1F1F;
}

/* ---------- LAIN-LAIN ---------- */
[data-testid="stMetric"] {
    background: #F5F5F5;
    border: 1px solid #E6E6E6;
    padding: 16px;
    border-radius: 14px;
}

[data-testid="stMetricLabel"] {
    color: #6E6E6E;
    font-weight: 600;
}

[data-testid="stMetricValue"] {
    color: #C2467A;
    font-weight: 800;
}

hr {
    border-color: #E6E6E6;
}

.stDataFrame {
    border: 1px solid #E6E6E6;
    border-radius: 12px;
}

[data-testid="stAlert"] {
    border-radius: 12px;
}

.footer {
    text-align: center;
    color: #6E6E6E;
    font-size: 12px;
    line-height: 1.8;
    padding: 30px 0 10px 0;
}

/* menu aktif berwarna pink */
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {
    color: #C2467A;
    font-weight: 700;
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) > div:first-child {
    background-color: #C2467A !important;
    border-color: #C2467A !important;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# FUNGSI TAMPILAN
# ==========================================
def judul_halaman(judul, deskripsi):
    st.markdown(f"""
    <div class="main-title">{judul}</div>
    <div class="subtitle">{deskripsi}</div>
    """, unsafe_allow_html=True)


def kartu_statistik(label, nilai, keterangan):
    st.markdown(f"""
    <div class="stat-card">
        <div class="stat-label">{label}</div>
        <div class="stat-value">{nilai}</div>
        <div class="stat-caption">{keterangan}</div>
    </div>
    """, unsafe_allow_html=True)


def format_rupiah(nilai):
    return "Rp " + f"{nilai:,.0f}".replace(",", ".")


def buat_grafik_historis(data):
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=data["ds"],
        y=data["y"],
        mode="lines+markers",
        name="Harga Historis",
        line=dict(color="#C2467A", width=3),
        marker=dict(size=6, color="#C2467A"),
        fill="tozeroy",
        fillcolor="rgba(194,70,122,0.12)"
    ))

    fig.update_layout(
        template="plotly_white",
        height=420,
        margin=dict(l=20, r=20, t=50, b=20),
        xaxis_title="Tanggal",
        yaxis_title="Harga (Rupiah)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        paper_bgcolor="#F5F5F5",
        plot_bgcolor="#F5F5F5",
        font=dict(family="Poppins", color="#1F1F1F"),
        xaxis=dict(showgrid=False),
        yaxis=dict(gridcolor="#E8E8E8")
    )

    return fig


# ==========================================
# SIDEBAR
# ==========================================
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding:15px 0 20px 0;">
        <div style="font-size:42px;">🥚</div>
        <div style="font-size:21px; font-weight:800; color:#C2467A;">
            EggPrice
        </div>
        <div style="font-size:11px; color:#6E6E6E;">
            ANALYTICS DASHBOARD
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    menu = st.radio(
        "NAVIGASI",
        ["Dashboard", "Data Historis", "Peramalan"],
        index=0
    )

    st.markdown("---")
    st.markdown("#### Upload Dataset")

    file = st.file_uploader(
        "Masukkan file Excel",
        type=["xlsx", "xls"]
    )

    st.markdown("---")
    st.caption("EggPrice Analytics: Forecasting with Prophet")
    st.caption("BY: RIZA & JIHAN")
    st.caption("© 2026")


# ==========================================
# MEMBACA DATA
# ==========================================
data = None

if file is not None:
    try:
        df = pd.read_excel(file, header=9)

        if not {"Tanggal", "Harga (Rp)"}.issubset(df.columns):
            st.error(
                "Kolom Tanggal atau Harga (Rp) tidak ditemukan. "
                "Pastikan menggunakan dataset yang sesuai."
            )
            st.stop()

        data = df[["Tanggal", "Harga (Rp)"]].copy()
        data.columns = ["ds", "y"]

        data["ds"] = pd.to_datetime(data["ds"], errors="coerce")

        if pd.api.types.is_numeric_dtype(data["y"]):
            data["y"] = pd.to_numeric(data["y"], errors="coerce")
        else:
            data["y"] = pd.to_numeric(
                data["y"].astype(str).str.replace(
                    r"[^0-9]", "", regex=True
                ),
                errors="coerce"
            )

        data = data.dropna(subset=["ds", "y"])
        data["ds"] = data["ds"].dt.to_period("M").dt.to_timestamp()

        data = (
            data.groupby("ds", as_index=False)["y"]
            .mean()
            .sort_values("ds")
            .reset_index(drop=True)
        )

        if len(data) < 3:
            st.error("Data terlalu sedikit untuk melakukan peramalan.")
            st.stop()

    except Exception as e:
        st.error(f"Terjadi kesalahan saat membaca file: {e}")
        st.stop()


# ==========================================
# JIKA DATA BELUM DIUPLOAD
# ==========================================
if data is None:
    judul_halaman(
        "Selamat Datang di EggPrice Analytics 🥚",
        "Dashboard analisis dan peramalan harga telur ayam menggunakan metode Prophet."
    )

    st.markdown("""
    <div class="info-card">
        <h3 style="color:#C2467A;">Mulai Analisis Data</h3>
        <p style="color:#555555; font-size:14px;">
        Silakan unggah dataset harga telur ayam melalui menu
        Upload Dataset di sebelah kiri untuk mulai menggunakan aplikasi.
        </p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)

    with c1:
        kartu_statistik("01", "Upload Data", "Masukkan dataset Excel")

    with c2:
        kartu_statistik("02", "Analisis", "Lihat grafik historis")

    with c3:
        kartu_statistik("03", "Forecasting", "Prediksi 12 bulan berikutnya")


# ==========================================
# DASHBOARD
# ==========================================
elif menu == "Dashboard":

    judul_halaman(
        "Dashboard Overview",
        "Ringkasan data historis harga telur ayam dan informasi dataset."
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        kartu_statistik(
            "TOTAL OBSERVASI",
            f"{len(data)}",
            "Jumlah data bulanan"
        )

    with c2:
        kartu_statistik(
            "HARGA RATA-RATA",
            format_rupiah(data["y"].mean()),
            "Rata-rata seluruh periode"
        )

    with c3:
        kartu_statistik(
            "HARGA TERTINGGI",
            format_rupiah(data["y"].max()),
            "Nilai maksimum"
        )

    with c4:
        kartu_statistik(
            "HARGA TERENDAH",
            format_rupiah(data["y"].min()),
            "Nilai minimum"
        )

    st.markdown('<div class="section-title">Tren Harga Telur Ayam</div>',
                unsafe_allow_html=True)

    st.plotly_chart(
        buat_grafik_historis(data),
        use_container_width=True
    )

    st.markdown('<div class="section-title">Informasi Dataset</div>',
                unsafe_allow_html=True)

    info1, info2 = st.columns(2)

    with info1:
        st.markdown(f"""
        <div class="info-card">
            <b style="color:#C2467A;">Periode Awal</b>
            <p>{data["ds"].min().strftime("%B %Y")}</p>
            <b style="color:#C2467A;">Periode Akhir</b>
            <p>{data["ds"].max().strftime("%B %Y")}</p>
        </div>
        """, unsafe_allow_html=True)

    with info2:
        st.markdown("""
        <div class="info-card">
            <b style="color:#C2467A;">Komoditas</b>
            <p>Telur Ayam</p>
            <b style="color:#C2467A;">Metode Peramalan</b>
            <p>Facebook Prophet</p>
        </div>
        """, unsafe_allow_html=True)


# ==========================================
# DATA HISTORIS
# ==========================================
elif menu == "Data Historis":

    judul_halaman(
        "Data Historis",
        "Lihat dan periksa data harga telur ayam yang telah diunggah."
    )

    c1, c2 = st.columns(2)

    with c1:
        kartu_statistik(
            "JUMLAH DATA",
            str(len(data)),
            "Observasi yang tersedia"
        )

    with c2:
        kartu_statistik(
            "DATA KOSONG",
            str(data.isna().sum().sum()),
            "Nilai kosong setelah preprocessing"
        )

    st.markdown('<div class="section-title">Tabel Data Historis</div>',
                unsafe_allow_html=True)

    tabel = data.copy()
    tabel["ds"] = tabel["ds"].dt.strftime("%B %Y")
    tabel["y"] = tabel["y"].apply(format_rupiah)
    tabel.columns = ["Tanggal", "Harga Telur Ayam"]

    st.dataframe(
        tabel,
        use_container_width=True,
        hide_index=True,
        height=420
    )

    csv = data.to_csv(index=False).encode("utf-8-sig")

    st.download_button(
        "Download Data Historis CSV",
        data=csv,
        file_name="data_historis_telur_ayam.csv",
        mime="text/csv"
    )


# ==========================================
# PERAMALAN
# ==========================================
elif menu == "Peramalan":

    judul_halaman(
        "Forecasting Harga Telur Ayam",
        "Evaluasi model Prophet dan prediksi harga untuk 12 bulan berikutnya."
    )

    st.markdown("""
    <div class="info-card">
        <b style="color:#C2467A;">Metode yang digunakan: Prophet</b>
        <p style="font-size:13px; color:#555555;">
        Model dievaluasi menggunakan pembagian data latih dan data uji.
        Setelah evaluasi, model dilatih kembali menggunakan seluruh data
        untuk menghasilkan prediksi 12 bulan berikutnya.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">Pengaturan Peramalan</div>',
                unsafe_allow_html=True)

    st.write(
        f"Periode data: **{data['ds'].min().strftime('%B %Y')} "
        f"- {data['ds'].max().strftime('%B %Y')}**"
    )

    if st.button("Mulai Peramalan", use_container_width=True):

        with st.spinner("Sedang melatih model dan menghitung prediksi..."):

            try:
                # TRAIN DAN TEST
                train = data[data["ds"] < "2025-01-01"].copy()
                test = data[data["ds"] >= "2025-01-01"].copy()

                hasil_metrik = None

                if len(train) >= 2 and len(test) > 0:

                    model_uji = Prophet(
                        yearly_seasonality=True,
                        weekly_seasonality=False,
                        daily_seasonality=False
                    )

                    model_uji.fit(train)

                    prediksi_test = model_uji.predict(
                        test[["ds"]]
                    )

                    y_aktual = test["y"].values
                    y_prediksi = prediksi_test["yhat"].values

                    mae = mean_absolute_error(
                        y_aktual, y_prediksi
                    )

                    rmse = np.sqrt(
                        mean_squared_error(y_aktual, y_prediksi)
                    )

                    mape = np.mean(
                        np.abs(
                            (y_aktual - y_prediksi) / y_aktual
                        )
                    ) * 100

                    hasil_metrik = {
                        "MAE": mae,
                        "RMSE": rmse,
                        "MAPE": mape
                    }

                # MODEL FINAL
                model_final = Prophet(
                    yearly_seasonality=True,
                    weekly_seasonality=False,
                    daily_seasonality=False
                )

                model_final.fit(data)

                future = model_final.make_future_dataframe(
                    periods=12,
                    freq="MS",
                    include_history=True
                )

                forecast = model_final.predict(future)

                hasil_prediksi = forecast[
                    forecast["ds"] > data["ds"].max()
                ].copy()

                hasil_prediksi = hasil_prediksi[
                    ["ds", "yhat", "yhat_lower", "yhat_upper"]
                ]

                st.session_state["hasil_prediksi"] = hasil_prediksi
                st.session_state["hasil_metrik"] = hasil_metrik
                st.session_state["forecast_lengkap"] = forecast

            except Exception as e:
                st.error(f"Peramalan gagal: {e}")

    # MENAMPILKAN HASIL
    if "hasil_prediksi" in st.session_state:

        hasil_prediksi = st.session_state["hasil_prediksi"]
        hasil_metrik = st.session_state["hasil_metrik"]
        forecast = st.session_state["forecast_lengkap"]

        st.success("Peramalan berhasil dilakukan!")

        st.markdown('<div class="section-title">Evaluasi Model</div>',
                    unsafe_allow_html=True)

        if hasil_metrik is not None:

            m1, m2, m3 = st.columns(3)

            with m1:
                kartu_statistik(
                    "MAE",
                    format_rupiah(hasil_metrik["MAE"]),
                    "Mean Absolute Error"
                )

            with m2:
                kartu_statistik(
                    "RMSE",
                    format_rupiah(hasil_metrik["RMSE"]),
                    "Root Mean Squared Error"
                )

            with m3:
                kartu_statistik(
                    "MAPE",
                    f"{hasil_metrik['MAPE']:.2f}%",
                    "Mean Absolute Percentage Error"
                )

        else:
            st.info(
                "Data uji tidak tersedia dengan pembagian mulai Januari 2025. "
                "Evaluasi metrik tidak ditampilkan."
            )

        # GRAFIK PREDIKSI
        st.markdown('<div class="section-title">Grafik Hasil Peramalan</div>',
                    unsafe_allow_html=True)

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=data["ds"],
            y=data["y"],
            mode="lines",
            name="Data Aktual",
            line=dict(color="#9A9A9A", width=2.5)
        ))

        fig.add_trace(go.Scatter(
            x=hasil_prediksi["ds"],
            y=hasil_prediksi["yhat_upper"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip"
        ))

        fig.add_trace(go.Scatter(
            x=hasil_prediksi["ds"],
            y=hasil_prediksi["yhat_lower"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(194,70,122,0.18)",
            name="Rentang Prediksi",
            hoverinfo="skip"
        ))

        fig.add_trace(go.Scatter(
            x=hasil_prediksi["ds"],
            y=hasil_prediksi["yhat"],
            mode="lines+markers",
            name="Hasil Prediksi",
            line=dict(color="#C2467A", width=3, dash="dash"),
            marker=dict(size=7)
        ))

        fig.update_layout(
            template="plotly_white",
            height=470,
            hovermode="x unified",
            xaxis_title="Tanggal",
            yaxis_title="Harga (Rupiah)",
            paper_bgcolor="#F5F5F5",
            plot_bgcolor="#F5F5F5",
            font=dict(family="Poppins", color="#1F1F1F"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            margin=dict(l=20, r=20, t=50, b=20),
            xaxis=dict(showgrid=False),
            yaxis=dict(gridcolor="#E8E8E8")
        )

        st.plotly_chart(fig, use_container_width=True)

        # TABEL PREDIKSI
        st.markdown('<div class="section-title">Tabel Prediksi 12 Bulan</div>',
                    unsafe_allow_html=True)

        tabel_prediksi = hasil_prediksi.copy()

        tabel_prediksi["ds"] = tabel_prediksi["ds"].dt.strftime("%B %Y")

        for kolom in ["yhat", "yhat_lower", "yhat_upper"]:
            tabel_prediksi[kolom] = tabel_prediksi[kolom].apply(
                format_rupiah
            )

        tabel_prediksi.columns = [
            "Bulan",
            "Prediksi Harga",
            "Batas Bawah",
            "Batas Atas"
        ]

        st.dataframe(
            tabel_prediksi,
            use_container_width=True,
            hide_index=True
        )

        # DOWNLOAD CSV
        csv_hasil = hasil_prediksi.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            "Download Hasil Prediksi CSV",
            data=csv_hasil,
            file_name="hasil_prediksi_telur_ayam.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.caption(
            "Catatan: hasil prediksi merupakan estimasi model, "
            "bukan harga aktual. Rentang prediksi menunjukkan "
            "batas bawah dan batas atas estimasi Prophet."
        )


# ==========================================
# FOOTER
# ==========================================
st.markdown("""
<div class="footer">
    EggPrice Analytics · Forecasting Harga Telur Ayam
    <br>
    Developed with Streamlit & Prophet
</div>
""", unsafe_allow_html=True)
