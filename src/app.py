import os
import streamlit as st
import pandas as pd
import joblib
import altair as alt
import pydeck as pdk
import numpy as np
from sklearn.metrics import confusion_matrix

st.set_page_config(
    page_title="Dashboard Analisis Kinerja Program Kesehatan Balita", 
    layout="wide", 
    initial_sidebar_state="expanded"
)
st.title("👶 Dashboard Analisis Kinerja Program Kesehatan Balita")
st.markdown("---") 


CURATED_PATH = "data_lake/curated/balita_curated.parquet"
ML_PATH = "data_lake/ml/ml_balita_dataset.parquet"
BPS_CSV_FILE = "data_lake/raw/bps_simdasi_raw.csv"


@st.cache_data
def load_data(path, error_msg):
    try:
        df = pd.read_parquet(path)
        st.sidebar.success(f"{os.path.basename(path)} berhasil dimuat!")
        return df
    except FileNotFoundError:
        st.sidebar.error(error_msg)
        return pd.DataFrame()

df_cur = load_data(CURATED_PATH, f"File {CURATED_PATH} tidak ditemukan. Jalankan ETL terlebih dahulu.")
df_ml = load_data(ML_PATH, f"File {ML_PATH} tidak ditemukan. Jalankan transform_ml.py terlebih dahulu.")

if df_cur.empty:
    st.error("Data utama tidak tersedia. Dashboard tidak dapat ditampilkan.")
    st.stop()

@st.cache_resource
def load_models():
    try:
        model_target = joblib.load("models/model_target_balita.pkl")
        model_kmeans = joblib.load("models/model_kmeans.pkl")
        metrics_target = joblib.load("models/metrics_target_balita.pkl")
        
        correlation = joblib.load("models/feature_correlation.pkl")
        imunisasi_dist_norm = joblib.load("models/imunisasi_target_dist.pkl")
        
        st.sidebar.success("Model ML & metrics berhasil dimuat!")
        return model_target, model_kmeans, metrics_target, correlation, imunisasi_dist_norm
    except:
        st.sidebar.warning("Model ML atau metrics belum ditemukan.")
        return None, None, None, None, None

model_target, model_kmeans, metrics_target, correlation, imunisasi_dist_norm = load_models()


st.sidebar.header("🗄️ Filter Data Curated")


if not df_cur.empty:
    imunisasi_options = ["Semua"] + sorted(df_cur['IMUNISASI'].unique().tolist())
    asuransi_options = ["Semua"] + sorted(df_cur['ASURANSI'].unique().tolist())
    vitamin_options = ["Semua"] + sorted(df_cur['VITAMIN_A'].unique().tolist())

    imunisasi_filter = st.sidebar.selectbox("IMUNISASI:", imunisasi_options)
    asuransi_filter = st.sidebar.selectbox("ASURANSI:", asuransi_options)
    vitamin_filter = st.sidebar.selectbox("VITAMIN_A:", vitamin_options)

    df_filtered = df_cur.copy()

    if imunisasi_filter != "Semua":
        df_filtered = df_filtered[df_filtered['IMUNISASI'] == imunisasi_filter]
    if asuransi_filter != "Semua":
        df_filtered = df_filtered[df_filtered['ASURANSI'] == asuransi_filter]
    if vitamin_filter != "Semua":
        df_filtered = df_filtered[df_filtered['VITAMIN_A'] == vitamin_filter]
else:
    df_filtered = pd.DataFrame() 


tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Ringkasan & Distribusi Data", 
    "📈 Analisis Model Kinerja", 
    "🗺️ Analisis Klaster & Geospasial", 
    "🔍 Preview Data"
])


with tab1:
    st.header("Ringkasan Statistik dan Distribusi Program")
    
    st.subheader("Statistik Antropometri Balita (Data Filtered)")
    
    with st.container(border=True):
        col1, col2, col3, col4 = st.columns(4)
        
        col1.metric("Total Data Balita", f"{len(df_filtered):,}")
        col2.metric("Rerata Berat Badan (kg)", round(df_filtered['PENIMBANGAN BERAT BADAN'].mean(), 2))
        col3.metric("Rerata Tinggi Badan (cm)", round(df_filtered['PENGUKURAN TINGGI BADAN'].mean(), 2))
        col4.metric("Rerata Lingkar Kepala (cm)", round(df_filtered['PENGUKURAN LINGKAR KEPALA'].mean(), 2))
        
    st.markdown("---")

    st.subheader("Distribusi Program Kesehatan Balita")
    
    col_dist1, col_dist2 = st.columns(2)

    with col_dist1:
        st.markdown("**Distribusi Pemantauan Tumbuh Kembang**")
        chart_pemantauan = alt.Chart(df_filtered).mark_bar().encode(
            x=alt.X('PEMANTAUAN:N', title='Status Pemantauan'),
            y=alt.Y('count():Q', title='Jumlah Balita'),
            color=alt.Color('PEMANTAUAN:N', scale=alt.Scale(range=['#77dd77', '#ff6961']))
        ).properties(title="Distribusi Pemantauan").interactive()
        st.altair_chart(chart_pemantauan, use_container_width=True)

        st.markdown("**Distribusi Jaminan Kesehatan (ASURANSI)**")
        chart_asuransi = alt.Chart(df_filtered).mark_bar().encode(
            x=alt.X('ASURANSI:N', title='Jenis Asuransi'),
            y=alt.Y('count():Q', title='Jumlah Balita'),
            color=alt.Color('ASURANSI:N', scale=alt.Scale(scheme='set2'))
        ).properties(title="Distribusi Asuransi").interactive()
        st.altair_chart(chart_asuransi, use_container_width=True)

    with col_dist2:
        st.markdown("**Distribusi Status IMUNISASI**")
        chart_imunisasi = alt.Chart(df_filtered).mark_bar().encode(
            x=alt.X('IMUNISASI:N', title='Status Imunisasi'),
            y=alt.Y('count():Q', title='Jumlah Balita'),
            color=alt.Color('IMUNISASI:N', scale=alt.Scale(scheme='category10'))
        ).properties(title="Distribusi Imunisasi").interactive()
        st.altair_chart(chart_imunisasi, use_container_width=True)
        
        st.markdown("**Distribusi Pemberian Vitamin A**")
        chart_vitamin = alt.Chart(df_filtered).mark_bar().encode(
            x=alt.X('VITAMIN_A:N', title='Status Vitamin A'),
            y=alt.Y('count():Q', title='Jumlah Balita'),
            color=alt.Color('VITAMIN_A:N', scale=alt.Scale(range=['#77dd77', '#ff6961']))
        ).properties(title="Distribusi Vitamin A").interactive()
        st.altair_chart(chart_vitamin, use_container_width=True)


with tab2:
    st.header("Analisis Kinerja Target Capaian Kesehatan Balita")

    if metrics_target:
        st.subheader("Metrik Kinerja Model Klasifikasi")
        
        with st.container(border=True):
            col1, col2, col3 = st.columns(3)
            accuracy = round(metrics_target.get("accuracy", 0), 4)
            f1_score = round(metrics_target.get("f1_score", 0), 4)
            dataset_rows = f"{metrics_target.get('dataset_rows', 0):,}"
            
            col1.metric("Accuracy", accuracy, delta="Target utama")
            col2.metric("F1 Score", f1_score, delta="Keseimbangan Precision/Recall")
            col3.metric("Dataset Rows", dataset_rows, delta="Jumlah data uji")
        
        if "classification_report" in metrics_target:
            report = metrics_target["classification_report"]
            if isinstance(report, str):
                lines = report.split("\n")
                data = []
                precision_1 = None
                recall_0 = None
                
                for line in lines[2:]:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        try:
                            precision, recall, f1 = map(float, parts[-4:-1])
                            support = int(parts[-1])
                            label = " ".join(parts[:-4])
                            
                            if '1' in label and precision_1 is None: 
                                precision_1 = round(precision, 2)
                            if '0' in label and recall_0 is None: 
                                recall_0 = round(recall, 2)
                            
                            data.append([label, precision, recall, f1, support])
                        except ValueError:
                            continue
                if data:
                    df_report = pd.DataFrame(data, columns=["Class","Precision","Recall","F1-Score","Support"])
                    st.subheader("Classification Report Detail")
                    st.dataframe(df_report, use_container_width=True)
        
        st.subheader("Validitas Output & Insight Model")

        validitas_summary_path = "models/validitas_summary.pkl"
        persentase_target_path = "models/persentase_target.pkl"
        

        st.markdown("## 🔑 Insight Program Kunci: Imunisasi dan Dampaknya")
        
        col_prog1, col_prog2 = st.columns(2)
        
        if correlation is not None:
            with col_prog1:
                st.markdown("##### 1. Korelasi Program dengan Target Tercapai")
                st.dataframe(correlation.reset_index().rename(columns={'index': 'Fitur', 'TARGET_TERCAPAI': 'Korelasi'}), use_container_width=True)
                
                st.info(f"""
                **Tingkat Korelasi Terkuat:** Fitur **{correlation.index[0]}** (dengan korelasi **{round(correlation.iloc[0], 4)}**) menunjukkan hubungan terkuat dengan capaian target.
                
                * Nilai korelasi positif menunjukkan bahwa balita yang memiliki data {correlation.index[0]} yang lebih tinggi/baik, cenderung lebih sering muncul (Target Tercapai).
                """)



        if imunisasi_dist_norm is not None:
            
            with col_prog2:
                st.markdown("##### 2. Status Imunisasi vs Target Tercapai")
                st.markdown("Melihat proporsi status Imunisasi (**YA/TIDAK**) dalam setiap kelompok **Target Tercapai**.")

                df_chart = imunisasi_dist_norm.copy()
                
                df_chart = df_chart[df_chart['TARGET_TERCAPAI'] == 1]
                
                if 'TARGET_TERCAPAI' in df_chart.columns:
                    df_chart['TARGET_LABEL'] = df_chart['TARGET_TERCAPAI'].astype(str).replace({
                        '1': 'Tercapai', 
                        '0': 'Belum Tercapai'
                    })
                else:
                    df_chart['TARGET_LABEL'] = 'N/A' 

                chart_imun_target = alt.Chart(df_chart).mark_bar().encode(
                    x=alt.X('TARGET_LABEL:N', title='Status Target Capaian'),
                    y=alt.Y('persentase:Q', title='Proporsi Imunisasi (%)', stack='normalize', axis=alt.Axis(format='%')), 
                    color=alt.Color('IMUNISASI:N', title='Status Imunisasi', scale=alt.Scale(scheme='category10')),
                    tooltip=[
                        alt.Tooltip('TARGET_LABEL:N', title='Target'),
                        alt.Tooltip('IMUNISASI:N', title='Imunisasi'), 
                        alt.Tooltip('count:Q', title='Jumlah Balita'), 
                        alt.Tooltip('persentase:Q', title='Proporsi (%)', format='.2f')
                    ]
                ).properties(title="Proporsi Imunisasi dalam Kelompok Target").interactive()
                
                st.altair_chart(chart_imun_target, use_container_width=True)
                
            if not imunisasi_dist_norm.empty:
                
                def get_perc(df, target, imunisasi):
                    filtered_df = df[(df['TARGET_TERCAPAI'] == target) & (df['IMUNISASI'] == imunisasi)]
                    if not filtered_df.empty:
                        return filtered_df['persentase'].iloc[0]
                    else:
                        return 0.0

                perc_ya_tercapai = get_perc(imunisasi_dist_norm, 1, 'YA')
                perc_tidak_tercapai_tdk = get_perc(imunisasi_dist_norm, 0, 'TIDAK')
                perc_tidak_tercapai_ya = get_perc(imunisasi_dist_norm, 1, 'TIDAK')
                perc_ya_tercapai_tdk = get_perc(imunisasi_dist_norm, 0, 'YA')

                st.markdown("### 🎉 Insight Kunci Program Imunisasi")

                st.info(f"""
                * Sebanyak **{perc_ya_tercapai:.1f}%** dari total balita berada di kategori Target Tercapai.
                * Proporsi balita di kategori Target Tidak Tercapai yang meliputi sudah imunisasi namun gagal target adalah **{perc_tidak_tercapai_ya:.1f}%**. Kelompok ini mungkin membutuhkan intervensi non-imunisasi (gizi/sanitasi).
                """)

            else:
                st.warning("Data distribusi imunisasi (imunisasi_dist_norm) tidak tersedia atau kosong.")

        st.markdown("---")

        st.subheader("🎯 Capaian Target Individu Balita")
        
        nama_balita = st.selectbox("Pilih Nama Balita untuk Analisis Capaian:", df_cur['NAMA BALITA'].unique(), key="select_nama_balita")
        balita_data = df_cur[df_cur['NAMA BALITA'] == nama_balita].iloc[0]

        st.markdown(f"**Detail Antropometri & Program Balita: {nama_balita}**")

        with st.container(border=True):
            col1, col2, col3, col4, col5, col6 = st.columns(6)
            col1.metric("Umur (bulan)", balita_data['umur'])
            col2.metric("Berat Badan (kg)", balita_data['PENIMBANGAN BERAT BADAN'])
            col3.metric("Tinggi Badan (cm)", balita_data['PENGUKURAN TINGGI BADAN'])
            col4.metric("Lingkar Kepala (cm)", balita_data['PENGUKURAN LINGKAR KEPALA'])
            col5.metric("Vitamin A", balita_data['VITAMIN_A'])
            col6.metric("Asuransi", balita_data['ASURANSI'])

            submit = st.button("Lihat Hasil Capaian Target", type="primary")
            
            if submit:

                if model_target:
                    asuransi_map = {v: k for k, v in enumerate(df_cur['ASURANSI'].unique())}
                    vitamin_map = {v: k for k, v in enumerate(df_cur['VITAMIN_A'].unique())}

                    input_data = pd.DataFrame([{
                        "berat_badan": balita_data['PENIMBANGAN BERAT BADAN'],
                        "tinggi_badan": balita_data['PENGUKURAN TINGGI BADAN'],
                        "lingkar_kepala": balita_data['PENGUKURAN LINGKAR KEPALA'],
                        "umur": balita_data['umur'],
                        "ASURANSI_code": asuransi_map.get(balita_data['ASURANSI'], -1), 
                        "VITAMIN_A_code": vitamin_map.get(balita_data['VITAMIN_A'], -1) 
                    }])
                    
                    feature_cols = ['berat_badan', 'tinggi_badan', 'lingkar_kepala', 'umur', 'ASURANSI_code', 'VITAMIN_A_code']
                    
                    try:
                        pred_target = model_target.predict(input_data[feature_cols])[0]
                        hasil_target = "Target Tercapai 👍" if pred_target == 1 else "Target Belum Tercapai 🚨"
                        st.balloons()
                        st.success(f"Hasil Capaian Target untuk **{nama_balita}** diprediksi: **{hasil_target}**", icon="✅")
                    except Exception as e:
                        st.error(f"Gagal melakukan prediksi. Pastikan data input dan fitur model sudah sesuai. Error: {e}")
                else:
                    st.warning("Model prediksi target belum dimuat. Jalankan proses ML terlebih dahulu.")


def summarize_cluster(df_ml, df_cur, cluster_features):
    if df_ml.empty or 'cluster_kmeans' not in df_ml.columns:
        return pd.DataFrame()
    
    summary = df_ml.groupby('cluster_kmeans')[cluster_features].mean().reset_index()
    summary['Jumlah Balita'] = df_ml.groupby('cluster_kmeans').size().values
    
    try:
        df_merged = pd.merge(df_cur[['NAMA BALITA', 'IMUNISASI', 'ASURANSI']], 
                             df_ml[['NAMA BALITA', 'cluster_kmeans']].drop_duplicates(), 
                             on='NAMA BALITA', how='inner')
        
        risk_counts = df_merged[df_merged['IMUNISASI'] == 'Tidak Lengkap'].groupby('cluster_kmeans').size()
        total_counts = df_merged.groupby('cluster_kmeans').size()
        risk_percent = (risk_counts / total_counts * 100).fillna(0).round(2).reset_index(name='Risk_Imunisasi_%')
        
        summary = pd.merge(summary, risk_percent, on='cluster_kmeans', how='left').fillna(0)
        
    except Exception:
        pass 

    return summary.round(2)


with tab3:
    st.header("Analisis Klaster Balita (K-Means)")
    
    if model_kmeans and not df_ml.empty:
        cluster_features = ['berat_badan','tinggi_badan','lingkar_kepala','umur']
        
        if 'cluster_kmeans' not in df_ml.columns:
            try:
                df_ml['cluster_kmeans'] = model_kmeans.predict(df_ml[cluster_features])
            except ValueError as e:
                st.error(f"Gagal melakukan prediksi klaster. Pastikan fitur {cluster_features} tersedia di data ML. Error: {e}")
                df_ml['cluster_kmeans'] = -1

        cluster_options = sorted([c for c in df_ml['cluster_kmeans'].unique() if c != -1])
        
        if cluster_options:
            col_select, col_empty = st.columns([1, 3])
            
            with col_select:
                cluster_filter = st.selectbox(
                    "Pilih Klaster untuk Analisis Mendalam:", 
                    cluster_options, 
                    key="cluster_selector",
                    help="Memilih klaster akan memperbarui visualisasi Scatter Plot dan Peta di bawah."
                )
            
            df_cluster = df_ml[df_ml['cluster_kmeans'] == cluster_filter]
            
            summary_table = summarize_cluster(df_ml, df_cur, cluster_features)
            
            st.subheader("Ringkasan Deskriptif Semua Klaster")
            st.dataframe(summary_table, use_container_width=True)
            
            if not summary_table.empty:
                st.markdown("##### 📝 Insight Klaster dan Intervensi")
                
                if len(summary_table) > 1:
                    low_bb_tb_cluster = summary_table.sort_values(['berat_badan', 'tinggi_badan'], ascending=True).iloc[0]
                    high_bb_tb_cluster = summary_table.sort_values(['berat_badan', 'tinggi_badan'], ascending=False).iloc[0]

                    st.info(f"""
                    * **Kelompok Risiko Tinggi (Klaster {low_bb_tb_cluster['cluster_kmeans']} 🚨):** Klaster ini menunjukkan rerata **Berat Badan terendah ({low_bb_tb_cluster['berat_badan']} kg)** dan **Tinggi Badan terendah ({low_bb_tb_cluster['tinggi_badan']} cm)**. Ini adalah kelompok yang memerlukan **intervensi gizi segera** dan pemantauan intensif (Prioritas Utama).
                    * **Kelompok Optimal (Klaster {high_bb_tb_cluster['cluster_kmeans']} 🟢):** Klaster ini cenderung memiliki pertumbuhan optimal.
                    """)
                     
                
            st.markdown("---")
            st.subheader(f"Klaster {cluster_filter}: Hubungan Tinggi vs Berat Badan")
            chart_cluster = alt.Chart(df_cluster).mark_circle().encode(
                x=alt.X('berat_badan', title='Berat Badan (kg)'),
                y=alt.Y('tinggi_badan', title='Tinggi Badan (cm)'),
                size=alt.Size('lingkar_kepala', title='Lingkar Kepala (cm)', scale=alt.Scale(range=[50, 500])),
                color=alt.Color('umur', scale=alt.Scale(scheme='magma'), title='Umur (bulan)'),
                tooltip=['NAMA BALITA','berat_badan','tinggi_badan','lingkar_kepala','umur', 'cluster_kmeans']
            ).properties(
                title=f'Visualisasi Balita di Klaster {cluster_filter}'
            ).interactive()
            st.altair_chart(chart_cluster, use_container_width=True)
            

with tab4:
    st.header("Preview Data Sumber")

    st.subheader("Data Balita Curated (Preview 1000 Baris Pertama)")
    st.markdown(f"**Jumlah Baris Setelah Filter:** {len(df_filtered):,}")
    st.dataframe(df_filtered.head(1000), use_container_width=True)

    st.markdown("---")

    st.subheader("Data BPS Jumlah Penderita Penyakit (Raw Data)")
    if os.path.exists(BPS_CSV_FILE):
        try:
            df_bps = pd.read_csv(BPS_CSV_FILE)
            st.markdown(f"**Jumlah Baris:** {len(df_bps):,}")
            st.dataframe(df_bps.head(50), use_container_width=True)
        except Exception as e:
            st.error(f"Gagal membaca BPS CSV: {e}")
    else:
        st.info("BPS CSV: belum ada data. Letakkan file CSV di data_lake/raw/ terlebih dahulu.")


st.sidebar.markdown("---")
st.sidebar.info("Dashboard ini menyajikan analisis kesehatan balita menggunakan data program dan model Machine Learning.")