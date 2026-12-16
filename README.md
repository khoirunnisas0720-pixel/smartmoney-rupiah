# SISTEM DETEKSI NOMINAL UANG RUPIAH BERBASIS CNN (SMARTMONEY)

## 1. DESKRIPSI

Aplikasi ini merupakan sistem klasifikasi citra nominal uang kertas Rupiah berbasis Convolutional Neural Network (CNN) yang dirancang untuk membantu penyandang tunanetra dan low vision. Sistem dilengkapi dengan panduan suara (Text-to-Speech), mode terang/gelap, serta antarmuka yang mobile-friendly.

Sistem mampu mengidentifikasi nominal uang kertas beserta informasi warna dan kode tunanetra (blind code), yaitu:
- Rp 1.000  : Uang kertas kuning kehijauan
- Rp 2.000  : Uang kertas abu-abu
- Rp 5.000  : Uang kertas cokelat muda
- Rp 10.000 : Uang kertas ungu
- Rp 20.000 : Uang kertas hijau
- Rp 50.000 : Uang kertas biru
- Rp 100.000: Uang kertas merah

## 2. AKSES APLIKASI ONLINE

Aplikasi telah dideploy ke Streamlit Community Cloud dan dapat diakses langsung melalui browser HP maupun komputer tanpa perlu instalasi lokal pada tautan berikut:

https://smartmoney-saskia.streamlit.app/

## 3. IDENTITAS PENGEMBANG

- Nama Pengembang : Saskia Sabila Khoirunnisa
- NIM             : 2607537
- Mata Kuliah     : Algoritma Pemrograman
- Dosen Pembimbing: Dr. Selly Feranie, M.Si.
- Asdos Pembimbing: Lathifa Nur Ramdhania, M.Sc.
- Universitas     : Universitas Pendidikan Indonesia

## 4. STRUKTUR DIREKTORI

SMARTMONEY-RUPIAH/
|-- README.md          : Dokumentasi petunjuk penggunaan
|-- app.py             : Kode utama antarmuka pengguna Streamlit
|-- requirements.txt   : Daftar library yang dibutuhkan
