import os
import pandas as pd
from sqlalchemy import create_engine
from datetime import datetime
import json


if os.path.exists("/.dockerenv"):
    DB_HOST = "postgres"
else:
    DB_HOST = "localhost"

DB_PORT = 5432
DB_NAME = "dw_balita"
DB_USER = "user"
DB_PASSWORD = "password"

DB_URL = f"postgresql+psycopg2://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
engine = create_engine(DB_URL, echo=False)


BASE = "/app/data_lake"

RAW_PATH = f"{BASE}/raw"
STAGING_PATH = f"{BASE}/staging"
PROCESSED_PATH = f"{BASE}/processed"
CURATED_PATH = f"{BASE}/curated"
ML_PATH = f"{BASE}/ml"
GOV_PATH = f"{BASE}/governance"
LOG_PATH = f"{BASE}/logs"
ARCHIVE_PATH = f"{BASE}/archive"

REQUIRED_PATHS = [
    RAW_PATH, STAGING_PATH, PROCESSED_PATH, CURATED_PATH,
    ML_PATH, GOV_PATH, LOG_PATH, ARCHIVE_PATH
]


if os.path.exists("/.dockerenv"):
    SOURCE_FILE = "/app/data/TRIWULAN DATASET.xlsx"
else:
    SOURCE_FILE = r"D:\dw_ml_project\data\TRIWULAN DATASET.xlsx"

if not os.path.exists(SOURCE_FILE):
    raise FileNotFoundError(f"File Excel tidak ditemukan: {SOURCE_FILE}")


def run_etl():

    for path in REQUIRED_PATHS:
        os.makedirs(path, exist_ok=True)


    print("[1] Membaca RAW data...")
    df_raw = pd.read_excel(SOURCE_FILE, engine="openpyxl")
    df_raw.to_parquet(f"{RAW_PATH}/balita_raw.parquet", index=False)

    archive_name = f"{ARCHIVE_PATH}/raw_{datetime.now().strftime('%Y%m%d_%H%M')}.parquet"
    df_raw.to_parquet(archive_name, index=False)
    print("RAW → OK")


    print("[2] STAGING...")
    df = df_raw.copy()
    df.columns = df.columns.str.strip().str.upper()
    df = df.drop_duplicates().dropna(how="all")
    df.to_parquet(f"{STAGING_PATH}/balita_staging.parquet", index=False)
    print("STAGING → OK")


    print("[3] PROCESSED...")
    df["IMUNISASI"] = df["IMUNISASI (DASAR/LANJUTAN)"].map({1: "YA", 0: "TIDAK"})
    df["PEMANTAUAN"] = df["PEMANTAUAN PERKEMBANGAN"].map({1: "YA", 0: "TIDAK"})
    df["VITAMIN_A"] = df["KAPSUL VITAMIN A"].map({1: "YA", 0: "TIDAK"})
    df["ASURANSI"] = df["ASURANSI"].map({1: "BPJS", 0: "UMUM"})

    df["umur"] = (
        pd.to_datetime(df["TANGGAL PELAYANAN"]) -
        pd.to_datetime(df["TANGGAL LAHIR"])
    ).dt.days // 30

    df.to_parquet(f"{PROCESSED_PATH}/balita_processed.parquet", index=False)
    print("PROCESSED → OK")


    print("[4] CURATED...")
    curated_df = df[
        [
            "NIK", "NAMA BALITA", "TANGGAL LAHIR", "umur", "ALAMAT",
            "ASURANSI", "IMUNISASI", "PEMANTAUAN", "VITAMIN_A",
            "TANGGAL PELAYANAN", "PENIMBANGAN BERAT BADAN",
            "PENGUKURAN TINGGI BADAN", "PENGUKURAN LINGKAR KEPALA"
        ]
    ]
    curated_df.to_parquet(f"{CURATED_PATH}/balita_curated.parquet", index=False)
    print("CURATED → OK")


    print("[5] LOAD DIMENSI...")

    df["tahun"] = pd.to_datetime(df["TANGGAL PELAYANAN"]).dt.year
    df["bulan"] = pd.to_datetime(df["TANGGAL PELAYANAN"]).dt.month
    df["hari"] = pd.to_datetime(df["TANGGAL PELAYANAN"]).dt.day

    dim_waktu = (
        df[["TANGGAL PELAYANAN", "tahun", "bulan", "hari"]]
        .drop_duplicates()
        .rename(columns={"TANGGAL PELAYANAN": "tanggal"})
    )
    dim_waktu.to_sql("dim_waktu", engine, if_exists="replace", index_label="id")

    df[["ALAMAT"]].drop_duplicates().to_sql(
        "dim_lokasi", engine, if_exists="replace", index_label="id"
    )

    df[["NIK", "NAMA BALITA", "TANGGAL LAHIR", "umur"]].drop_duplicates().to_sql(
        "dim_balita", engine, if_exists="replace", index_label="id"
    )

    df[["ASURANSI"]].drop_duplicates().to_sql(
        "dim_jaminan_kesehatan", engine, if_exists="replace", index_label="id"
    )

    df[["IMUNISASI"]].drop_duplicates().to_sql(
        "dim_imunisasi", engine, if_exists="replace", index_label="id"
    )

    df[["PEMANTAUAN", "VITAMIN_A"]].drop_duplicates().to_sql(
        "dim_program", engine, if_exists="replace", index_label="id"
    )

    print("DIMENSI → OK")


    print("[6] FACT TABLE...")

    dim_waktu_db = pd.read_sql("dim_waktu", engine).rename(columns={"id": "id_waktu"})
    dim_lokasi_db = pd.read_sql("dim_lokasi", engine).rename(columns={"id": "id_lokasi"})
    dim_jaminan_db = pd.read_sql("dim_jaminan_kesehatan", engine).rename(columns={"id": "id_jaminan"})
    dim_imunisasi_db = pd.read_sql("dim_imunisasi", engine).rename(columns={"id": "id_imunisasi"})
    dim_program_db = pd.read_sql("dim_program", engine).rename(columns={"id": "id_program"})

    df = df.merge(dim_waktu_db, left_on="TANGGAL PELAYANAN", right_on="tanggal")
    df = df.merge(dim_lokasi_db, on="ALAMAT")
    df = df.merge(dim_jaminan_db, on="ASURANSI")
    df = df.merge(dim_imunisasi_db, on="IMUNISASI")
    df = df.merge(dim_program_db, on=["PEMANTAUAN", "VITAMIN_A"])

    fact_df = pd.DataFrame({
        "nik_balita": df["NIK"],
        "id_waktu": df["id_waktu"],
        "id_lokasi": df["id_lokasi"],
        "id_jaminan": df["id_jaminan"],
        "id_imunisasi": df["id_imunisasi"],
        "id_program": df["id_program"],
        "berat_badan": df["PENIMBANGAN BERAT BADAN"],
        "tinggi_badan": df["PENGUKURAN TINGGI BADAN"],
        "lingkar_kepala": df["PENGUKURAN LINGKAR KEPALA"],
    })

    fact_df.to_sql("fact_pelayanan_balita", engine, if_exists="replace", index=False)
    print("FACT → OK")


    print("[7] DATASET ML...")
    fact_df.to_parquet(f"{ML_PATH}/ml_balita_dataset.parquet", index=False)

    print("[8] GOVERNANCE...")
    data_dict = pd.DataFrame({
        "column": df_raw.columns,
        "dtype": df_raw.dtypes.astype(str),
        "description": ""
    })
    data_dict.to_csv(f"{GOV_PATH}/data_dictionary.csv", index=False)

    metadata = {
        "rows_raw": len(df_raw),
        "rows_curated": len(curated_df),
        "created_at": datetime.now().isoformat()
    }
    with open(f"{GOV_PATH}/metadata.json", "w") as f:
        json.dump(metadata, f, indent=4)

    print("=== ETL SELESAI ===")


if __name__ == "__main__":
    run_etl()
