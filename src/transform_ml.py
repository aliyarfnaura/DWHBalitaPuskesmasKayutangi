# transform_ml.py
import pandas as pd
import numpy as np
from sqlalchemy import create_engine
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.cluster import KMeans
from imblearn.over_sampling import RandomOverSampler
import joblib
import os
import json

np.random.seed(42)

DB_URL = "postgresql+psycopg2://user:password@localhost:5432/dw_balita"
engine = create_engine(DB_URL)

RAW_PATH = "data_lake/raw/balita_raw.parquet"
if os.path.exists(RAW_PATH):
    df_raw = pd.read_parquet(RAW_PATH)
    print("RAW dataset (backup) loaded:", df_raw.shape)
else:
    print("RAW dataset tidak ditemukan di data_lake/raw. Abaikan jika ML training saja.")

query = """
SELECT f.berat_badan, f.tinggi_badan, f.lingkar_kepala,
       b.umur, b."NAMA BALITA",
       j."ASURANSI", i."IMUNISASI", p."PEMANTAUAN", p."VITAMIN_A"
FROM fact_pelayanan_balita f
JOIN dim_balita b ON f.nik_balita = b."NIK"
JOIN dim_jaminan_kesehatan j ON f.id_jaminan = j.id
JOIN dim_imunisasi i ON f.id_imunisasi = i.id
JOIN dim_program p ON f.id_program = p.id
"""
df = pd.read_sql(query, engine)
print("ML dataset loaded from Postgres:", df.shape)

categorical_cols = ['ASURANSI', 'IMUNISASI', 'PEMANTAUAN', 'VITAMIN_A']
for col in categorical_cols:
    df[col + '_code'] = LabelEncoder().fit_transform(df[col].astype(str))

balita_counts = df.groupby('NAMA BALITA').size().reset_index(name='row_count')
df = df.merge(balita_counts, on='NAMA BALITA', how='left')
df['TARGET_TERCAPAI'] = df['row_count'].apply(lambda x: 1 if x > 1 else 0).astype(int)
print("TARGET_TERCAPAI dibuat berdasarkan jumlah row per balita")


features = ['berat_badan','tinggi_badan','lingkar_kepala','umur','ASURANSI_code','VITAMIN_A_code']
target = 'TARGET_TERCAPAI'

X = df[features]
y = df[target]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)


ros = RandomOverSampler(random_state=42)
X_train_res, y_train_res = ros.fit_resample(X_train, y_train)
print("Oversampling selesai!")


model_rf = RandomForestClassifier(random_state=42, n_jobs=-1)
model_rf.fit(X_train_res, y_train_res)

y_pred = model_rf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
report = classification_report(y_test, y_pred, zero_division=0)

print("\n=== RANDOM FOREST TARGET_TERCAPAI ===")
print("Accuracy:", accuracy)
print("F1 Score:", f1)
print(report)


os.makedirs("models", exist_ok=True)
joblib.dump(model_rf, "models/model_target_balita.pkl")
print("model_target_balita.pkl saved!")


kmeans_features = ['berat_badan','tinggi_badan','lingkar_kepala','umur']
kmeans = KMeans(n_clusters=3, random_state=42)
df['cluster_kmeans'] = kmeans.fit_predict(df[kmeans_features])
joblib.dump(kmeans, "models/model_kmeans.pkl")
print("model_kmeans.pkl saved!")


os.makedirs("data_lake/ml", exist_ok=True)
df.to_parquet("data_lake/ml/ml_balita_dataset.parquet", index=False)
df.to_csv("data_lake/ml/dataset_ml_ready.csv", index=False)
print("dataset_ml_ready.csv & parquet saved!")


metrics = {
    "accuracy": float(accuracy),
    "f1_score": float(f1),
    "classification_report": report,
    "dataset_rows": len(df),
    "y_true": list(map(int, y_test.tolist())),
    "y_pred": list(map(int, y_pred.tolist()))
}


print("\n=== VALIDITAS OUTPUT & INSIGHT ===")


validitas_df = df.copy()


validitas_df['pred_target'] = model_rf.predict(df[features])


validitas_summary = validitas_df.groupby(['TARGET_TERCAPAI','pred_target']).size().reset_index(name='count')
validitas_summary['persentase'] = validitas_summary['count'] / len(validitas_df) * 100


persentase_target = validitas_df['TARGET_TERCAPAI'].value_counts(normalize=True).reset_index()
persentase_target.columns = ['TARGET_TERCAPAI','persentase_target']
persentase_target['persentase_target'] *= 100


correlation = validitas_df[['TARGET_TERCAPAI', 'berat_badan','tinggi_badan','umur', 'ASURANSI_code','VITAMIN_A_code']].corr()['TARGET_TERCAPAI'].sort_values(ascending=False).drop('TARGET_TERCAPAI')


imunisasi_dist = validitas_df.groupby(['TARGET_TERCAPAI', 'IMUNISASI']).size().reset_index(name='count')

total_per_target = validitas_df.groupby('TARGET_TERCAPAI').size()

imunisasi_dist_norm = imunisasi_dist.merge(
    total_per_target.reset_index(name='total'),
    on='TARGET_TERCAPAI'
)
imunisasi_dist_norm['persentase'] = (imunisasi_dist_norm['count'] / imunisasi_dist_norm['total']) * 100
imunisasi_dist_norm = imunisasi_dist_norm.drop(columns=['total']).round(2)


TARGET_OPTIONS = [0, 1]
IMUNISASI_OPTIONS = ['YA', 'TIDAK'] 


all_combinations = pd.MultiIndex.from_product([TARGET_OPTIONS, IMUNISASI_OPTIONS], names=['TARGET_TERCAPAI', 'IMUNISASI']).to_frame(index=False)


imunisasi_dist_final = all_combinations.merge(
    imunisasi_dist_norm, 
    on=['TARGET_TERCAPAI', 'IMUNISASI'], 
    how='left'
)


imunisasi_dist_final['count'] = imunisasi_dist_final['count'].fillna(0).astype(int)
imunisasi_dist_final['persentase'] = imunisasi_dist_final['persentase'].fillna(0.00).round(2)

imunisasi_dist_norm = imunisasi_dist_final


joblib.dump(validitas_summary, "models/validitas_summary.pkl")
joblib.dump(persentase_target, "models/persentase_target.pkl")
joblib.dump(correlation, "models/feature_correlation.pkl") 
joblib.dump(imunisasi_dist_norm, "models/imunisasi_target_dist.pkl") 

print("Validitas summary, persentase target, korelasi fitur, dan distribusi imunisasi disimpan di models/")
print(validitas_summary)
print("\nPersentase target tercapai vs tidak:\n", persentase_target)
print("\nKorelasi Fitur dengan TARGET_TERCAPAI:\n", correlation)
print("\nDistribusi IMUNISASI vs TARGET_TERCAPAI (Lengkap 4 Kuadran):\n", imunisasi_dist_norm)


joblib.dump(metrics, "models/metrics_target_balita.pkl")
with open("models/metrics_target_balita.json", "w") as f:
    json.dump(metrics, f, indent=2)

print("Metrics saved (including y_true/y_pred) untuk dashboard!")
print("\n===== PIPELINE ML SELESAI =====")