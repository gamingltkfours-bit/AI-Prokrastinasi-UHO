# AI Prokrastinasi UHO

Sistem untuk memprediksi tingkat prokrastinasi akademik mahasiswa Universitas Halu Oleo (Rendah, Sedang, atau Tinggi) dan memberi saran kebiasaan belajar dari jawaban kuesioner. Prediksinya memakai machine learning, sarannya memakai Forward Chaining dan Certainty Factor.

[![Buka di Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gamingltkfours-bit/AI-Prokrastinasi-UHO/blob/main/AI_Prokrastinasi_UHO_Terbaru.ipynb)

Judul lengkap penelitian: *Klasifikasi Tingkat Prokrastinasi Akademik Mahasiswa UHO Menggunakan Bagging Classifier dan LDA serta Rekomendasi Forward Chaining Certainty Factor*. Proyek ini dikerjakan untuk UAS mata kuliah Kecerdasan Buatan (EEA63032).

## Tentang proyek

Banyak mahasiswa menunda tugas sampai mepet, dan itu ikut menentukan hasil belajar. Saya ingin tahu seberapa parah kebiasaan ini di UHO dan apakah dari kebiasaan sehari-hari (tidur, pemakaian HP, pengaturan waktu, motivasi) tingkatnya bisa ditebak. Kalau bisa, mahasiswa langsung dapat saran yang sesuai dengan kondisinya.

Hasil sistem ini hanya perkiraan awal. Ini bukan alat diagnosis psikologis.

## Data

Datanya saya kumpulkan sendiri lewat Google Form: 12 pertanyaan dalam tiga halaman. Halaman pertama berisi persetujuan dan identitas (fakultas, program studi, angkatan). Halaman kedua berisi empat pernyataan tentang kebiasaan menunda tugas dengan skala 1 sampai 5, disusun dari aspek prokrastinasi menurut Ferrari. Halaman ketiga berisi jam tidur, lama pemakaian HP, kemampuan mengatur waktu, dan motivasi kuliah.

Form tidak meminta nama, NIM, atau email. Sampai sekarang ada 90 responden. Data mentahnya tidak saya unggah ke sini supaya privasi responden terjaga.

Skor dari empat pernyataan dijumlahkan lalu dijadikan label: skor 4 atau kurang berarti Rendah, 5 sampai 8 Sedang, di atas 8 Tinggi. Empat pernyataan itu sengaja tidak dipakai sebagai fitur, karena kalau dipakai model hanya menghitung ulang jawabannya sendiri. Fitur yang dipakai hanya lima: jam tidur, pemakaian HP, kemampuan mengatur waktu, motivasi, dan angkatan.

## Model

Saya membandingkan tiga model dengan cross-validation 5-fold: LDA, Bagging dengan Decision Tree, dan Bagging dengan LDA. Pada data terakhir, LDA yang paling baik dengan akurasi cross-validation 0,70, dan itulah model yang tersimpan di repositori ini.

Akurasi segitu belum tinggi. Fiturnya cuma lima dan datanya baru 90 orang, jadi saya tidak menganggap angkanya final. Perbandingan lengkap tiga model, confusion matrix, kurva ROC, kurva pembelajaran untuk memeriksa overfitting, dan faktor yang paling berpengaruh ada di notebook.

## Rekomendasi

Level hasil prediksi dimasukkan sebagai fakta awal ke sembilan aturan IF-THEN. Forward Chaining menjalankan aturan sampai tidak ada kesimpulan baru, lalu saran diurutkan dengan Certainty Factor. Nilai akhirnya CF pakar dikali CF premis terkecil, dan kalau satu saran muncul dari beberapa aturan, nilainya digabung dengan `CF1 + CF2 x (1 - CF1)`.

| Aturan | Jika | Maka | CF |
|---|---|---|---|
| R1 | tidur kurang | pola tidur buruk | 0,80 |
| R2 | pemakaian HP tinggi | distraksi digital | 0,80 |
| R3 | pola tidur buruk, prokrastinasi tinggi | perbaiki pola tidur | 0,80 |
| R4 | distraksi digital, prokrastinasi tinggi | batasi HP/game/medsos | 0,85 |
| R5 | distraksi digital, prokrastinasi sedang | batasi HP/game/medsos | 0,60 |
| R6 | manajemen waktu buruk, prokrastinasi tinggi | susun jadwal belajar | 0,85 |
| R7 | manajemen waktu buruk, prokrastinasi sedang | susun jadwal belajar | 0,70 |
| R8 | motivasi rendah, prokrastinasi tinggi | konsultasi ke konselor atau dosen PA | 0,75 |
| R9 | prokrastinasi rendah, manajemen waktu baik | pertahankan kebiasaan | 0,80 |

Nilai CF di tabel ini masih nilai awal dari saya, belum divalidasi pakar. Itu pekerjaan yang masih tersisa.

## Isi repositori

- `AI_Prokrastinasi_UHO_Terbaru.ipynb`: notebook Colab untuk membaca data, membuat label, melatih dan membandingkan model, menampilkan grafik evaluasi, dan mencoba prediksi.
- `app.py`: aplikasi web dengan Gradio.
- `model_prokrastinasi (3).joblib`: model terlatih beserta daftar fitur dan batas skor.
- `requirements.txt`: pustaka yang dibutuhkan.
- `AI_Prokrastinasi_Web_Files.zip`: salinan `app.py` dan `requirements.txt` untuk dipasang di layanan hosting.

## Cara menjalankan

Di komputer sendiri:

```bash
git clone https://github.com/gamingltkfours-bit/AI-Prokrastinasi-UHO.git
cd AI-Prokrastinasi-UHO
pip install -r requirements.txt
python app.py
```

Buka alamat yang muncul di terminal (biasanya `http://127.0.0.1:7860`), isi jawabannya, lalu klik Prediksi. Yang tampil adalah tingkat prokrastinasi, peluang tiap kelas, dan tiga saran teratas beserta nilai CF-nya. `app.py` memanggil model dengan nama `model_prokrastinasi (3).joblib`, jadi kalau nama berkasnya diubah, ubah juga `MODEL_PATH` di dalamnya.

Di Google Colab, klik tombol di bagian atas lalu jalankan semua sel. Formulir prediksi ada di sel paling bawah.

Untuk melatih ulang setelah data bertambah, jalankan notebook dari atas sampai bawah. Notebook akan membuat `model_prokrastinasi.joblib` yang baru. Model yang sekarang disimpan dengan scikit-learn 1.6.1, jadi kalau muncul peringatan versi, pasang versi itu atau latih ulang.

## Keterbatasan

Responden awal kebanyakan mahasiswa Teknik angkatan 2025, jadi hasilnya belum mewakili semua fakultas di UHO. Kelas Sedang paling sedikit anggotanya dan paling sering salah ditebak. Jawaban kuesioner berasal dari penilaian responden sendiri, sehingga bisa saja meleset. Karena itu aplikasi hanya menampilkan saran dan peluang tiap kelas, bukan vonis, dan responden dari fakultas lain masih perlu ditambah. Proyek ini terkait dengan SDG 4 (Pendidikan Berkualitas).

## Penggunaan AI

Saya memakai Claude (Anthropic) untuk membantu menyusun kuesioner, kode Google Apps Script pembuat form, notebook, aplikasi Gradio, poster, dan README ini. Cara saya memeriksa hasilnya: [isi sendiri].

## Referensi

- Breiman, L. (1996). Bagging predictors. *Machine Learning*, 24(2), 123-140. https://doi.org/10.1007/BF00058655
- Aliakbarloo, Majidi, & Khodabakhshi-Kolaei (2026). Academic Procrastination in E-Learning Environments. https://ijaer.usb.ac.ir/article_10246.html
- Murti, Muttaqin, & Anggraeny. Evaluasi LightGBM pada Klasifikasi Tingkat Prokrastinasi Akademik Mahasiswa Berbasis Data Psikometrik. *JIP Polinema*. https://jurnal.polinema.ac.id/index.php/jip/article/download/10333/5975/49346
- Shortliffe, E. H., & Buchanan, B. G. (1975). A model of inexact reasoning in medicine. *Mathematical Biosciences*, 23(3-4), 351-379.
- Pedregosa, F., dkk. (2011). Scikit-learn: Machine learning in Python. *JMLR*, 12, 2825-2830.

## Penulis

Muh. Alfaril Anugrah Latorumo, Teknik Informatika, Universitas Halu Oleo. Dosen pengampu: Rizal Adi Saputra, S.T., M.Kom.
