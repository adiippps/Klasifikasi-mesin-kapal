# -*- coding: utf-8 -*-
"""SIAGA MESIN: demo klasifikasi kegagalan mesin kapal nelayan + rekomendasi perawatan.
Jalankan:  streamlit run app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

st.set_page_config(page_title="SIAGA MESIN", page_icon="⚙️", layout="wide")

TARGET = "Kelas Kegagalan"
NORMAL = "Normal"
RANDOM_STATE = 42
FOLDER = Path(__file__).parent
DATA_FILES = ["Dataset_Mesin_Kapal_1000.csv", "Dataset_Mesin_Kapal_1000.xlsx", "Dataset_Mesin_Kapal_1000.xls"]

# 12 sensor minimal yang realistis dipasang di kapal: (nama kolom, satuan, alat ukur)
SENSOR = [
    ("Kecepatan Mesin (rpm)", "rpm", "tachometer"),
    ("Suhu Gas Buang Silinder No1 (C)", "°C", "termokopel/pirometer, saluran buang silinder 1"),
    ("Suhu Gas Buang Silinder No2 (C)", "°C", "termokopel/pirometer, saluran buang silinder 2"),
    ("Suhu Gas Buang Silinder No3 (C)", "°C", "termokopel/pirometer, saluran buang silinder 3"),
    ("Suhu Gas Buang Masuk Turbin (C)", "°C", "termokopel, sebelum turbin turbocharger"),
    ("Suhu Gas Buang Keluar Turbin (C)", "°C", "termokopel, sesudah turbin turbocharger"),
    ("Suhu Air Pendingin Masuk Mesin (C)", "°C", "termometer, pipa air masuk mesin"),
    ("Suhu Air Pendingin Keluar Mesin I (C)", "°C", "termometer, pipa air keluar mesin (titik I)"),
    ("Suhu Minyak Pelumas Masuk Mesin (C)", "°C", "termometer oli, masuk mesin"),
    ("Suhu Minyak Pelumas Keluar Mesin (C)", "°C", "termometer oli, keluar mesin"),
    ("Tekanan Udara Isi (kgf/cm2)", "kgf/cm²", "manometer udara isi (1 kgf/cm² ≈ 0,98 bar)"),
    ("Suhu Udara Keluar Pendingin Udara (C)", "°C", "termometer, saluran udara setelah intercooler"),
]
FITUR = [s[0] for s in SENSOR]

REKOMENDASI = {
    "Filter Udara Tersumbat": "Periksa dan bersihkan atau ganti filter udara masuk; cek penurunan tekanan pada sisi filter.",
    "Pendingin Udara Kotor": "Bersihkan sirip dan sisi air pendingin udara (intercooler); lakukan flushing dan cek aliran air pendingin.",
    "Nosel Injektor Tersumbat": "Periksa, bersihkan, atau kalibrasi nosel injektor; cek kualitas dan filter bahan bakar.",
    "Kavitasi Pompa Air Pendingin": "Periksa sisi hisap pompa (strainer, kebocoran udara, level air) dan kondisi impeller.",
    "Degradasi Turbin": "Jadwalkan inspeksi turbocharger: bersihkan turbin, periksa bantalan dan nozzle ring.",
}


def baca_data(path: Path) -> pd.DataFrame:
    """Membaca CSV/XLSX/XLS dengan mengenali format dari isi file."""
    with open(path, "rb") as f:
        kepala = f.read(8)
    if kepala[:2] == b"PK" or kepala[:4] == b"\xd0\xcf\x11\xe0":
        return pd.read_excel(path)
    for enc in ("utf-8-sig", "utf-16", "cp1252", "latin-1"):
        try:
            d = pd.read_csv(path, encoding=enc)
            return d if d.shape[1] >= 5 else pd.read_csv(path, encoding=enc, sep=None, engine="python")
        except Exception:
            continue
    raise ValueError("File data tidak bisa dibaca.")


@st.cache_resource(show_spinner="Menyiapkan data dan melatih model (sekali saja)...")
def siapkan():
    path = next((FOLDER / n for n in DATA_FILES if (FOLDER / n).exists()), None)
    if path is None:
        st.error("File dataset tidak ditemukan. Taruh Dataset_Mesin_Kapal_1000.csv di folder yang sama dengan app.py.")
        st.stop()
    df = baca_data(path)
    kurang = [c for c in FITUR + [TARGET, "Sumber Berkas", "Waktu (detik)"] if c not in df.columns]
    if kurang:
        st.error(f"Kolom tidak ditemukan di dataset: {kurang}")
        st.stop()

    X = df[FITUR]
    le = LabelEncoder()
    y = le.fit_transform(df[TARGET])
    kelas = list(le.classes_)

    # validasi blok waktu: tiap (berkas, kelas) dibagi 5 segmen waktu; satu segmen ditahan sebagai data uji
    grp = df.groupby(["Sumber Berkas", TARGET])["Waktu (detik)"]
    blok = (((grp.rank(method="first") - 1) * 5) // grp.transform("size")).astype(int).values
    cv = [(np.where(blok != k)[0], np.where(blok == k)[0]) for k in range(5)]

    hgb_cv = HistGradientBoostingClassifier(random_state=RANDOM_STATE)
    ridge_cv = make_pipeline(StandardScaler(), RidgeClassifier(alpha=1.0))
    oof_proba = cross_val_predict(hgb_cv, X, y, cv=cv, method="predict_proba")
    oof_ridge = cross_val_predict(ridge_cv, X, y, cv=cv)

    hgb = HistGradientBoostingClassifier(random_state=RANDOM_STATE).fit(X, y)
    ridge = make_pipeline(StandardScaler(), RidgeClassifier(alpha=1.0)).fit(X, y)

    # gejala kandidat: 3 sensor yang rata-ratanya paling berbeda dari kondisi Normal
    normal = (df[TARGET] == NORMAL).values
    mu_n, sd_n = X[normal].mean(), X[normal].std().replace(0, np.nan)
    gejala = {}
    for k in kelas:
        if k == NORMAL:
            continue
        d = ((X[(df[TARGET] == k).values].mean() - mu_n) / sd_n).dropna()
        top = d.reindex(d.abs().sort_values(ascending=False).index).head(3)
        gejala[k] = [(s, "tinggi" if v > 0 else "rendah", float(v)) for s, v in top.items()]

    return dict(df=df, X=X, y=y, kelas=kelas, hgb=hgb, ridge=ridge, oof_proba=oof_proba, oof_ridge=oof_ridge,
                mu_n=mu_n, sd_n=sd_n, gejala=gejala, med_normal=X[normal].median(),
                lo=X.min(), hi=X.max(), y_oof=oof_proba.argmax(axis=1))


M = siapkan()
KELAS = M["kelas"]

# ------------------------------------------------------------------ Forward chaining + CF
def cf_gabung(cfs):
    hasil = 0.0
    for c in cfs:
        hasil = hasil + c * (1 - hasil)
    return hasil


def tingkat(cf):
    return "Sangat yakin" if cf >= 0.8 else "Yakin" if cf >= 0.6 else "Cukup yakin" if cf >= 0.4 else "Kurang yakin"


def diagnosa(baris, proba, cf_pakar, cf_dasar, ambang):
    hasil = []
    for i, k in enumerate(KELAS):
        if k == NORMAL or proba[i] < 0.05:
            continue
        aktif = []
        for sensor, arah, _ in M["gejala"][k]:
            z = (baris[sensor] - M["mu_n"][sensor]) / M["sd_n"][sensor]
            if (arah == "tinggi" and z >= ambang) or (arah == "rendah" and z <= -ambang):
                aktif.append((sensor, arah, float(z)))
        cfs = [cf_pakar * proba[i] for _ in aktif] if aktif else [cf_dasar * proba[i]]
        hasil.append(dict(kelas=k, aktif=aktif, cf=cf_gabung(cfs)))
    return sorted(hasil, key=lambda r: -r["cf"])


def tampilkan(baris, proba, pred_ridge, aktual=None, peringatan=()):
    pred = KELAS[int(np.argmax(proba))]
    for p in peringatan:
        st.warning(p)
    if aktual is not None:
        st.caption(f"Kondisi sebenarnya (dari data): **{aktual}**")
    c1, c2 = st.columns(2)
    c1.metric("Prediksi HistGradientBoosting", pred, f"probabilitas {proba.max():.2f}", delta_color="off")
    c2.metric("Prediksi Ridge Classifier", pred_ridge)
    st.bar_chart(pd.Series(proba, index=KELAS, name="Probabilitas"), horizontal=True)

    if pred == NORMAL:
        st.success("Kondisi mesin terdeteksi NORMAL. Tidak ada rekomendasi perawatan khusus.")
        return
    for r in diagnosa(baris, proba, cf_pakar, cf_dasar, ambang)[:2]:
        with st.container(border=True):
            st.subheader(r["kelas"])
            st.progress(min(r["cf"], 1.0), text=f"CF = {r['cf']:.2f} ({tingkat(r['cf'])})")
            if r["aktif"]:
                st.write("**Gejala aktif:** " + "; ".join(f"{s} {a} (z = {z:.2f})" for s, a, z in r["aktif"]))
            else:
                st.write("**Gejala aktif:** belum ada sensor yang melewati ambang (rekomendasi berdasarkan prediksi model).")
            st.info("**Saran perawatan:** " + REKOMENDASI[r["kelas"]])


# ------------------------------------------------------------------ Tampilan
st.title("⚙️ SIAGA MESIN")
st.caption("Klasifikasi kegagalan mesin kapal nelayan dengan Ridge Classifier dan HistGradientBoosting, "
           "serta rekomendasi perawatan berbasis Forward Chaining dan Certainty Factor.")
st.warning("**Prototipe riset.** Model dilatih dari data mesin uji laboratorium 3 silinder, bukan dari kapal nelayan Kendari. "
           "Nilai CF pakar masih contoh. Hasil ini pendukung keputusan, bukan pengganti teknisi.")

with st.sidebar:
    st.header("Pengaturan CF")
    cf_pakar = st.slider("CF pakar (per gejala)", 0.1, 1.0, 0.8, 0.05, help="Keyakinan pakar terhadap aturan. Ganti dengan nilai hasil wawancara teknisi.")
    cf_dasar = st.slider("CF dasar (tanpa gejala)", 0.1, 1.0, 0.5, 0.05, help="Dipakai bila kelas terprediksi tetapi belum ada gejala yang melewati ambang.")
    ambang = st.slider("Ambang gejala (simpangan baku)", 0.5, 3.0, 1.5, 0.1, help="Sensor dianggap bergejala bila menyimpang sejauh ini dari rata-rata kondisi Normal.")
    st.divider()
    st.caption("Mahasiswa: Adipati Caesar Ibanez\nTeknik Informatika, Universitas Halu Oleo")

tab1, tab2, tab3 = st.tabs(["Diagnosa (input 12 sensor)", "Contoh dari data", "Tentang model"])

with tab1:
    st.write("Baca 12 alat ukur, isi angkanya, lalu tekan **Diagnosa**. Nilai awal adalah nilai tipikal kondisi Normal.")
    with st.form("form_sensor"):
        kiri, kanan = st.columns(2)
        nilai = {}
        for i, (nama, sat, alat) in enumerate(SENSOR):
            lo, hi, tip = float(M["lo"][nama]), float(M["hi"][nama]), float(M["med_normal"][nama])
            kolom = kiri if i % 2 == 0 else kanan
            nilai[nama] = kolom.number_input(
                f"{nama.rsplit(' (', 1)[0]} ({sat})", value=round(tip, 3), step=max((hi - lo) / 200, 0.001), format="%.3f",
                help=f"Alat: {alat}. Tipikal Normal ≈ {tip:.2f}. Rentang data: {lo:.2f} sampai {hi:.2f}.", key=nama)
        kirim = st.form_submit_button("Diagnosa", type="primary")
    if kirim:
        baris = pd.Series(nilai)
        warn = [f"{n} = {v:g} di luar rentang data latih ({M['lo'][n]:.2f} sampai {M['hi'][n]:.2f}); hasil kurang andal."
                for n, v in nilai.items() if v < M["lo"][n] or v > M["hi"][n]]
        xb = pd.DataFrame([baris[FITUR].values], columns=FITUR)
        tampilkan(baris, M["hgb"].predict_proba(xb)[0], KELAS[int(M["ridge"].predict(xb)[0])], peringatan=warn)

with tab2:
    st.write("Pilih satu baris dari dataset. Prediksi memakai validasi blok waktu (*out-of-fold*), jadi baris ini tidak dipakai melatih model yang memprediksinya.")
    rng = np.random.RandomState(7)
    opsi = {}
    for k in KELAS:
        for i in rng.choice(np.where(M["df"][TARGET].values == k)[0], 3, replace=False):
            opsi[f"Data #{int(i)}  (aktual: {k})"] = int(i)
    pilih = st.selectbox("Contoh data", list(opsi))
    i = opsi[pilih]
    tampilkan(M["X"].iloc[i], M["oof_proba"][i], KELAS[int(M["oof_ridge"][i])], aktual=M["df"][TARGET].iloc[i])

with tab3:
    acc = accuracy_score(M["y"], M["y_oof"])
    f1 = f1_score(M["y"], M["y_oof"], average="macro")
    a, b, c = st.columns(3)
    a.metric("Akurasi model 12 sensor", f"{acc:.3f}")
    b.metric("F1-macro model 12 sensor", f"{f1:.3f}")
    c.metric("Jumlah baris data", f"{len(M['df']):,}".replace(",", "."))
    st.markdown("""
**Hasil utama penelitian (validasi blok waktu, akurasi):**

| Skenario sensor | Variabel | Ridge Classifier | HistGradientBoosting |
|---|---|---|---|
| Semua variabel | 63 | 0,887 | 0,942 |
| Terukur langsung | 29 | 0,845 | 0,932 |
| Kecepatan mesin dan semua suhu | 23 | 0,764 | 0,899 |
| **Minimal kapal** | **12** | **0,621** | **0,876** |
| Kecepatan mesin dan suhu gas buang | 6 | 0,514 | 0,779 |

**Batasan:** validasi per berkas hanya 0,346 sampai 0,524, sehingga generalisasi ke sesi, beban, dan mesin baru belum terbukti.
Data berasal dari mesin uji 3 silinder (Marine Engine Fault Dataset, Zenodo, CC BY 4.0), dan nilai CF pakar belum divalidasi teknisi.

**Cara kerja rekomendasi:** model memprediksi kelas dan probabilitasnya. Gejala dianggap aktif bila sensor menyimpang lebih dari ambang dari rata-rata Normal.
CF aturan = CF pakar × probabilitas; beberapa gejala digabung dengan CF1 + CF2 × (1 − CF1).
""")
