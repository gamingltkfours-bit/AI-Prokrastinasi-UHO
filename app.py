import gradio as gr
import joblib
import pandas as pd

# Memuat model hasil ekspor dari notebook asli.
MODEL_PATH = "model_prokrastinasi (3).joblib"
paket = joblib.load(MODEL_PATH)
model_final = paket["model"]
FITUR = paket["fitur"]

# Pemetaan input mengikuti notebook asli.
peta_tidur = {
    "Kurang dari 5 jam": 1,
    "5-6 jam": 2,
    "7-8 jam": 3,
    "Lebih dari 8 jam": 4,
}
peta_hp = {
    "Kurang dari 2 jam": 1,
    "2-4 jam": 2,
    "4-6 jam": 3,
    "Lebih dari 6 jam": 4,
}

ATURAN = [
    ("R1", ["tidur_kurang"], "pola_tidur_buruk", 0.80),
    ("R2", ["hp_tinggi"], "distraksi_digital", 0.80),
    ("R3", ["pola_tidur_buruk", "prokrastinasi_tinggi"], "REK_TIDUR", 0.80),
    ("R4", ["distraksi_digital", "prokrastinasi_tinggi"], "REK_BATASI_GAWAI", 0.85),
    ("R5", ["distraksi_digital", "prokrastinasi_sedang"], "REK_BATASI_GAWAI", 0.60),
    ("R6", ["waktu_buruk", "prokrastinasi_tinggi"], "REK_JADWAL", 0.85),
    ("R7", ["waktu_buruk", "prokrastinasi_sedang"], "REK_JADWAL", 0.70),
    ("R8", ["motivasi_rendah", "prokrastinasi_tinggi"], "REK_KONSELING", 0.75),
    ("R9", ["prokrastinasi_rendah", "waktu_baik"], "REK_PERTAHANKAN", 0.80),
]

TEKS = {
    "REK_TIDUR": "Perbaiki pola tidur (target 7-8 jam per malam).",
    "REK_BATASI_GAWAI": "Batasi HP/game/medsos saat jam belajar (mis. teknik Pomodoro).",
    "REK_JADWAL": "Susun jadwal belajar mingguan dan pecah tugas besar menjadi target kecil.",
    "REK_KONSELING": "Pertimbangkan konsultasi dengan konselor/dosen PA untuk motivasi belajar.",
    "REK_PERTAHANKAN": "Pertahankan kebiasaan belajar dan manajemen waktu yang sudah baik.",
}

def buat_fakta(baris, level):
    """Aturan fakta yang sama dengan notebook asli."""
    f = {"prokrastinasi_" + level.lower(): 1.0}
    if baris["f_tidur"] <= 2:
        f["tidur_kurang"] = 1.0
    if baris["f_hp"] >= 3:
        f["hp_tinggi"] = 1.0
    if baris["f_waktu"] == 1:
        f["waktu_buruk"] = 1.0
    elif baris["f_waktu"] == 2:
        f["waktu_buruk"] = 0.6
    elif baris["f_waktu"] >= 4:
        f["waktu_baik"] = 1.0 if baris["f_waktu"] == 5 else 0.7
    if baris["f_motivasi"] == 1:
        f["motivasi_rendah"] = 1.0
    elif baris["f_motivasi"] == 2:
        f["motivasi_rendah"] = 0.6
    return f

def forward_chaining(fakta):
    """Forward Chaining + Certainty Factor sesuai notebook asli."""
    memori, terpakai, berubah = dict(fakta), set(), True
    while berubah:
        berubah = False
        for rid, premis, konklusi, cf_pakar in ATURAN:
            if rid not in terpakai and all(p in memori for p in premis):
                cf = cf_pakar * min(memori[p] for p in premis)
                memori[konklusi] = (
                    memori[konklusi] + cf * (1 - memori[konklusi])
                    if konklusi in memori else cf
                )
                terpakai.add(rid)
                berubah = True
    hasil = sorted(
        [(k, v) for k, v in memori.items() if k.startswith("REK_")],
        key=lambda x: x[1],
        reverse=True,
    )
    return hasil

def prediksi(tidur, hp, manajemen_waktu, motivasi, angkatan):
    f = {
        "f_tidur": peta_tidur[tidur],
        "f_hp": peta_hp[hp],
        "f_waktu": int(manajemen_waktu),
        "f_motivasi": int(motivasi),
        "f_angkatan": int(angkatan),
    }
    Xb = pd.DataFrame([f])[FITUR]
    level = model_final.predict(Xb)[0]
    peluang = dict(zip(model_final.classes_, model_final.predict_proba(Xb)[0]))
    rekom = forward_chaining(buat_fakta(f, level))

    warna = {"Rendah": "#2e7d32", "Sedang": "#f9a825", "Tinggi": "#c62828"}
    peluang_md = "\n".join(
        f"- **{kelas}: {nilai * 100:.0f}%**"
        for kelas, nilai in peluang.items()
    )
    rekom_md = "\n".join(
        f"- {TEKS[k]} **(CF {v * 100:.0f}%)**"
        for k, v in rekom[:3]
    ) or "- Tidak ada aturan yang cocok."

    hasil = f"""
### Tingkat prokrastinasi akademik
<span style="font-size:30px;font-weight:bold;color:{warna.get(level, '#333')}">{level}</span>

### Peluang tiap kelas
{peluang_md}

### Rekomendasi
{rekom_md}
"""
    return hasil

with gr.Blocks(title="AI Prokrastinasi Akademik UHO") as demo:
    gr.Markdown("# Sistem Prediksi Prokrastinasi Akademik Mahasiswa UHO")
    gr.Markdown("Isi jawaban di bawah ini, lalu tekan **Prediksi**.")
    with gr.Column():
        tidur = gr.Dropdown(
            choices=list(peta_tidur), value="5-6 jam",
            label="Rata-rata jam tidur per malam"
        )
        hp = gr.Dropdown(
            choices=list(peta_hp), value="2-4 jam",
            label="Pemakaian HP/game/medsos per hari"
        )
        waktu = gr.Slider(
            minimum=1, maximum=5, step=1, value=3,
            label="Kemampuan mengatur waktu (1-5)"
        )
        motivasi = gr.Slider(
            minimum=1, maximum=5, step=1, value=3,
            label="Motivasi kuliah (1-5)"
        )
        angkatan = gr.Dropdown(
            choices=[2021, 2022, 2023, 2024, 2025, 2026],
            value=2025, label="Angkatan"
        )
        tombol = gr.Button("Prediksi", variant="primary")
        keluaran = gr.Markdown()

    tombol.click(
        fn=prediksi,
        inputs=[tidur, hp, waktu, motivasi, angkatan],
        outputs=keluaran,
    )

if __name__ == "__main__":
    demo.launch()
