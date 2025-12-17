CREATE TABLE IF NOT EXISTS dim_waktu (
    id SERIAL PRIMARY KEY,
    tanggal DATE,
    tahun INT,
    bulan INT,
    hari INT
);

CREATE TABLE IF NOT EXISTS dim_balita (
    nik VARCHAR PRIMARY KEY,
    nama VARCHAR,
    tanggal_lahir DATE,
    umur INT
);

CREATE TABLE IF NOT EXISTS dim_ortu_balita (
    nik_balita VARCHAR PRIMARY KEY,
    nama_ayah VARCHAR,
    nama_ibu VARCHAR,
    FOREIGN KEY (nik_balita) REFERENCES dim_balita(nik)
);

CREATE TABLE IF NOT EXISTS dim_lokasi (
    id SERIAL PRIMARY KEY,
    alamat VARCHAR
);

CREATE TABLE IF NOT EXISTS dim_jaminan_kesehatan (
    id SERIAL PRIMARY KEY,
    asuransi VARCHAR
);

CREATE TABLE IF NOT EXISTS dim_imunisasi (
    id SERIAL PRIMARY KEY,
    jenis_imunisasi VARCHAR
);

CREATE TABLE IF NOT EXISTS dim_program (
    id SERIAL PRIMARY KEY,
    pemantauan VARCHAR,
    kapsul_vitamin VARCHAR
);

CREATE TABLE IF NOT EXISTS fact_pelayanan_balita (
    id SERIAL PRIMARY KEY,
    nik_balita VARCHAR,
    id_waktu INT,
    id_lokasi INT,
    id_jaminan INT,
    id_imunisasi INT,
    id_program INT,
    berat_badan FLOAT,
    tinggi_badan FLOAT,
    lingkar_kepala FLOAT,
    FOREIGN KEY (nik_balita) REFERENCES dim_balita(nik),
    FOREIGN KEY (id_waktu) REFERENCES dim_waktu(id),
    FOREIGN KEY (id_lokasi) REFERENCES dim_lokasi(id),
    FOREIGN KEY (id_jaminan) REFERENCES dim_jaminan_kesehatan(id),
    FOREIGN KEY (id_imunisasi) REFERENCES dim_imunisasi(id),
    FOREIGN KEY (id_program) REFERENCES dim_program(id)
);
