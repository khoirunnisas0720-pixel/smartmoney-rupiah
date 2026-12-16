import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from gtts import gTTS
import io
import hashlib
import gdown
import os
import matplotlib.pyplot as plt
from collections import Counter

# =====================================
# 1. KONFIGURASI & SIDEBAR
# =====================================
st.set_page_config(
    page_title="SmartMoney - Deteksi Uang Kertas Rupiah",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================
# 2. SESSION STATE
# =====================================
defaults = {
    "page": "Beranda",
    "riwayat": [],
    "total_uang": 0,
    "hasil": None,
    "conf": 0,
    "probabilitas": None,
    "audio_hasil": None,
    "hash_tercatat": [],
    "audio_instruksi": None,
    "hash_gambar_aktif": None,
    "sumber_terakhir": None
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# =====================================
# 3. TAMPILAN WEBSITE (TEMA HIJAU EMAS)
# =====================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Poppins', sans-serif; }
.stApp { background: linear-gradient(135deg, #ecfdf5 0%, #d1fae5 100%); color: #064e3b; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #065f46 0%, #064e3b 100%); color: white; }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3, [data-testid="stSidebar"] p, [data-testid="stSidebar"] span { color: white !important; }

div[data-testid="stButton"] > button { border-radius: 10px; font-weight: 700; font-size: 16px; transition: 0.3s; border: none; }
button[kind="secondary"]:nth-of-type(1) { background: #059669 !important; color: white !important; }
button[kind="secondary"]:nth-of-type(2) { background: #d97706 !important; color: white !important; }
button[kind="secondary"]:nth-of-type(3) { background: #10b981 !important; color: white !important; }
button[kind="secondary"]:nth-of-type(4) { background: #ca8a04 !important; color: white !important; }
button[kind="secondary"]:nth-of-type(5) { background: #0891b2 !important; color: white !important; }
button[kind="secondary"]:nth-of-type(6) { background: #65a30d !important; color: white !important; }
button[kind="primary"] { background: #059669 !important; color: white !important; }

.hero-card, .metric-card, .result-card { background: rgba(255, 255, 255, 0.95); border-radius: 20px; padding: 30px; box-shadow: 0 10px 25px rgba(6, 95, 70, 0.12); border: 1px solid #a7f3d0; margin-bottom: 20px; }
.result-card { border: 4px solid #059669; text-align: center; }
.nominal-text { font-size: 60px; font-weight: 800; color: #059669; margin: 10px 0; line-height: 1.1; }
.fakta-card { background: linear-gradient(135deg, #f0fdf4 0%, #dcfce7 100%); padding: 25px; border-radius: 15px; border-left: 6px solid #059669; margin-bottom: 15px; }
.fakta-card h3 { color: #065f46; margin-top: 0; }
.stat-card { display: flex; align-items: center; gap: 20px; background: white; padding: 20px; border-radius: 15px; margin-bottom: 20px; box-shadow: 0 4px 10px rgba(0,0,0,0.05); border-left: 5px solid #d97706; }
.stat-icon { font-size: 50px; }
.stat-title { margin: 0; color: #064e3b; font-weight: 700; font-size: 20px; }
.stat-desc { margin: 5px 0 0 0; color: #64748b; font-size: 14px; }
</style>
""", unsafe_allow_html=True)

# =====================================
# 4. DATA NOMINAL & INFO
# =====================================
class_names = ['1000', '10000', '100000', '2000', '20000', '5000', '50000', 'indonesian-rupiah-dataset-main']
suara_nominal = {'1000': 'Seribu rupiah', '2000': 'Dua ribu rupiah', '5000': 'Lima ribu rupiah', '10000': 'Sepuluh ribu rupiah', '20000': 'Dua puluh ribu rupiah', '50000': 'Lima puluh ribu rupiah', '100000': 'Seratus ribu rupiah'}
deskripsi_nominal = {'1000': 'Uang kertas berwarna kuning kehijauan dengan gambar Tjut Meutia.', '2000': 'Uang kertas berwarna abu-abu dengan gambar Mohammad Hoesni Thamrin.', '5000': 'Uang kertas berwarna cokelat muda dengan gambar Dr. K.H. Idham Chalid.', '10000': 'Uang kertas berwarna ungu dengan gambar Frans Kaisiepo.', '20000': 'Uang kertas berwarna hijau dengan gambar Dr. G.S.S.J. Ratulangi.', '50000': 'Uang kertas berwarna biru dengan gambar Ir. H. Djuanda Kartawidjaja.', '100000': 'Uang kertas berwarna merah dengan gambar Soekarno dan Mohammad Hatta.'}
fakta_uang = {'1000': 'Uang Rp1.000 memiliki kode tunanetra berupa satu garis lurus di sisi kiri dan kanan.', '2000': 'Uang Rp2.000 memiliki kode tunanetra berupa dua garis lurus di sisi kiri dan kanan.', '5000': 'Uang Rp5.000 memiliki kode tunanetra berupa satu garis putus-putus.', '10000': 'Uang Rp10.000 memiliki kode tunanetra berupa dua garis putus-putus.', '20000': 'Uang Rp20.000 memiliki kode tunanetra berupa tiga garis putus-putus.', '50000': 'Uang Rp50.000 memiliki kode tunanetra berupa garis miring sejajar.', '100000': 'Uang Rp100.000 memiliki kode tunanetra berupa dua garis lurus yang berhimpit.'}

# =====================================
# 5. FUNGSI & MODEL
# =====================================
def buat_audio(teks):
    try:
        suara = gTTS(text=teks, lang="id")
        audio = io.BytesIO()
        suara.write_to_fp(audio)
        return audio.getvalue()
    except Exception: return None

@st.cache_resource
def load_model():
    file_id = "1Dk5ymbmG-oQSnpVkoBpziM0A0KR3ePWq"
    output = "model_uang.tflite"
    if not os.path.exists(output):
        url = f"https://drive.google.com/uc?id={file_id}"
        gdown.download(url, output, quiet=False)
    interpreter = tf.lite.Interpreter(model_path=output)
    interpreter.allocate_tensors()
    return interpreter

try:
    interpreter = load_model()
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]
except Exception as e:
    st.error(f"Model gagal dimuat: {e}")
    st.stop()

def preprocessing_gambar(image):
    tinggi = int(input_detail["shape"][1])
    lebar = int(input_detail["shape"][2])
    channel = int(input_detail["shape"][3])
    image = image.resize((lebar, tinggi))
    if channel == 1:
        image = image.convert("L")
        array = np.array(image, dtype=np.float32)
        array = np.expand_dims(array, axis=-1)
    else:
        image = image.convert("RGB")
        array = np.array(image, dtype=np.float32)
    array = array / 255.0
    if input_detail["dtype"] in (np.uint8, np.int8):
        scale, zero_point = input_detail["quantization"]
        array = array / scale + zero_point
        batas = np.iinfo(input_detail["dtype"])
        array = np.clip(array, batas.min, batas.max)
    array = array.astype(input_detail["dtype"])
    return np.expand_dims(array, axis=0)

def prediksi_uang(image):
    array = preprocessing_gambar(image)
    interpreter.set_tensor(input_detail["index"], array)
    interpreter.invoke()
    output = interpreter.get_tensor(output_detail["index"])
    if output_detail["dtype"] in (np.uint8, np.int8):
        scale, zero_point = output_detail["quantization"]
        output = (output.astype(np.float32) - zero_point) * scale
    output = output[0]
    index = int(np.argmax(output))
    nominal = class_names[index]
    confidence = float(output[index] * 100)
    return nominal, confidence, output

# =====================================
# 6. SIDEBAR
# =====================================
with st.sidebar:
    st.image("logo-upi.jpg", width=80)
    st.title("SmartMoney")
    st.write("Asisten digital berbasis CNN untuk tunanetra.")
    st.markdown("---")
    st.write("**Navigasi**")
    if st.button("Beranda", use_container_width=True, type="secondary"):
        st.session_state.page = "Beranda"; st.rerun()
    if st.button("Fitur", use_container_width=True, type="secondary"):
        st.session_state.page = "Fitur"; st.rerun()
    if st.button("Edukasi", use_container_width=True, type="secondary"):
        st.session_state.page = "Edukasi"; st.rerun()
    if st.button("Data", use_container_width=True, type="secondary"):
        st.session_state.page = "Data"; st.rerun()
    if st.button("Tentang", use_container_width=True, type="secondary"):
        st.session_state.page = "Tentang"; st.rerun()
    if st.button("Akademik", use_container_width=True, type="secondary"):
        st.session_state.page = "Akademik"; st.rerun()

# =====================================
# 7. KONTEN HALAMAN
# =====================================
st.markdown('<h1 style="color: #065f46; font-size: 32px;">SmartMoney</h1>', unsafe_allow_html=True)
st.markdown("---")

# --- HALAMAN BERANDA ---
if st.session_state.page == "Beranda":
    st.markdown("""
    <div class="hero-card">
        <h1 style="color: #065f46; font-size: 40px;">Kenali Nominal Uang<br><span style="color: #059669;">Tanpa Harus Melihat.</span></h1>
        <p style="font-size: 17px; color: #475569;">SmartMoney adalah aplikasi yang membantu teman tunanetra mengenali nominal uang kertas hanya dengan suara.</p>
    </div>
    """, unsafe_allow_html=True)
    col1, col2, col3 = st.columns([1, 1.5, 1])
    with col2:
        if st.button("MULAI APLIKASI SEKARANG", use_container_width=True, type="primary"):
            st.session_state.page = "Pindai"
            st.rerun()

# --- HALAMAN FITUR ---
elif st.session_state.page == "Fitur":
    st.write("Mengapa SmartMoney?")
    col1, col2, col3 = st.columns(3)
    with col1: st.markdown('<div class="metric-card"><h2 style="font-size: 40px; margin:0;">⚡</h2><h3 style="color: #059669;">Deteksi Cepat</h3><p>Hanya butuh waktu sepersekian detik untuk mengenali nominal uang.</p></div>', unsafe_allow_html=True)
    with col2: st.markdown('<div class="metric-card"><h2 style="font-size: 40px; margin:0;">🔊</h2><h3 style="color: #059669;">Panduan Suara</h3><p>Hasil deteksi langsung dibacakan dengan suara yang jelas.</p></div>', unsafe_allow_html=True)
    with col3: st.markdown('<div class="metric-card"><h2 style="font-size: 40px; margin:0;">♿</h2><h3 style="color: #059669;">Desain Aksesibel</h3><p>Tampilan kontras tinggi dan tombol besar untuk tunanetra.</p></div>', unsafe_allow_html=True)

# --- HALAMAN EDUKASI ---
elif st.session_state.page == "Edukasi":
    st.write("Fakta & Edukasi Uang Rupiah")
    st.write("Pelajari ciri-ciri dan kode tunanetra pada uang kertas.")
    pilihan = st.selectbox("Pilih Nominal untuk melihat info & suara:", list(suara_nominal.values()))
    if st.button("Dengarkan Info Uang Ini", type="primary"):
        key_nominal = [k for k, v in suara_nominal.items() if v == pilihan][0]
        teks = f"{pilihan}. {deskripsi_nominal[key_nominal]}. {fakta_uang[key_nominal]}"
        audio = buat_audio(teks)
        if audio: st.audio(audio, format="audio/mp3", autoplay=True)
    st.markdown("---")
    for k, v in suara_nominal.items():
        st.markdown(f"""
        <div class="fakta-card">
            <h3>{v}</h3>
            <p><b>Deskripsi:</b> {deskripsi_nominal[k]}</p>
            <p><b>Fakta Aksesibilitas:</b> {fakta_uang[k]}</p>
        </div>
        """, unsafe_allow_html=True)

# --- HALAMAN DATA ---
elif st.session_state.page == "Data":
    st.write("Statistik & Data Uang Rupiah")

    st.markdown("""
    <div class="stat-card">
        <div class="stat-icon">📊</div>
        <div>
            <div class="stat-title">1. Distribusi Dataset Training</div>
            <div class="stat-desc">Grafik jumlah gambar untuk tujuh kelas nominal rupiah.</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    nominal_ds = ["Rp 1.000", "Rp 2.000", "Rp 5.000", "Rp 10.000", "Rp 20.000", "Rp 50.000", "Rp 100.000"]
    jumlah_ds = [334, 344, 344, 344, 344, 344, 344]
    fig1, ax1 = plt.subplots(figsize=(8, 4))
    bars1 = ax1.bar(nominal_ds, jumlah_ds, color="#059669")
    ax1.set_ylabel("Jumlah Gambar")
    ax1.set_title("Distribusi Data Latih per Nominal Uang")
    ax1.bar_label(bars1)
    plt.xticks(rotation=30)
    st.pyplot(fig1, use_container_width=True)

    st.markdown("---")

    st.markdown(f"""
    <div class="stat-card">
        <div class="stat-icon">💰</div>
        <div>
            <div class="stat-title">2. Ringkasan Pemindaian</div>
            <div class="stat-desc">Total nominal uang yang berhasil dikenali.</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="metric-card" style="text-align: center;">
        <div style="font-size: 42px; color: #059669; font-weight: 800;">Rp {st.session_state.total_uang:,}</div>
    </div>
    """.replace(",", "."), unsafe_allow_html=True)

    riwayat = st.session_state.riwayat
    if len(riwayat) > 0:
        st.markdown("---")
        st.markdown("""
        <div class="stat-card">
            <div class="stat-icon">📈</div>
            <div>
                <div class="stat-title">3. Nominal Paling Sering Terdeteksi</div>
                <div class="stat-desc">Diagram perbandingan frekuensi setiap nominal.</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        hitung = Counter(riwayat)
        nominal_urut = [str(x) for x in sorted([1000, 2000, 5000, 10000, 20000, 50000, 100000])]
        label_nominal = [f"Rp {int(n):,}".replace(",", ".") for n in nominal_urut if n in hitung]
        jumlah_terdeteksi = [hitung[n] for n in nominal_urut if n in hitung]

        fig2, ax2 = plt.subplots(figsize=(8, 4))
        bars2 = ax2.bar(label_nominal, jumlah_terdeteksi, color="#059669")
        ax2.set_ylabel("Jumlah Terdeteksi")
        ax2.set_title("Frekuensi Kemunculan Tiap Nominal")
        ax2.bar_label(bars2)
        plt.xticks(rotation=30)
        st.pyplot(fig2, use_container_width=True)

        st.markdown("---")
        st.markdown("""
        <div class="stat-card">
            <div class="stat-icon">⏳</div>
            <div>
                <div class="stat-title">4. Riwayat Pemindaian</div>
                <div class="stat-desc">Grafik nominal berdasarkan urutan pemindaian.</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        urutan = list(range(1, len(riwayat) + 1))
        nilai_scan = [int(x) for x in riwayat]
        fig3, ax3 = plt.subplots(figsize=(8, 4))
        ax3.plot(urutan, nilai_scan, marker='o', linestyle='-', color='#059669', linewidth=2)
        ax3.set_xlabel("Scan ke-")
        ax3.set_ylabel("Nominal Uang (Rupiah)")
        ax3.set_title("Riwayat Nominal Uang Tiap Pemindaian")
        ax3.grid(True, linestyle='--', alpha=0.5)
        st.pyplot(fig3, use_container_width=True)
    else:
        st.info("Belum ada riwayat pemindaian. Silakan lakukan pemindaian di halaman 'Pindai Uang' terlebih dahulu untuk melihat grafik.")

# --- HALAMAN TENTANG ---
elif st.session_state.page == "Tentang":
    st.write("SmartMoney adalah proyek Tugas Akhir untuk mata kuliah Algoritma Pemrograman Jurusan Fisika di Universitas Pendidikan Indonesia. Aplikasi ini dikembangkan untuk membantu teman-teman tunanetra dalam mengenali nominal uang kertas menggunakan teknologi Computer Vision (CNN) dan Text-to-Speech.")

# --- HALAMAN AKADEMIK ---
elif st.session_state.page == "Akademik":
    st.markdown("""
    <div class="metric-card">
        <p><b>Nama:</b> Saskia Sabila K.</p>
        <p><b>NIM:</b> 2607537</p>
        <p><b>Mata Kuliah:</b> Algoritma Pemrograman</p>
        <p><b>Kelas:</b> Fisika-1A</p>
        <p><b>Program Studi:</b> Fisika</p>
        <p><b>Dosen Pengampu:</b></p>
        <p>Dr. Selly Feranie, M.Si</p>
        <p>Lathifa Nur Ramdhania, M.Sc</p>
        <p><b>Universitas Pendidikan Indonesia</b></p>
        <p><b>Tahun Akademik:</b> 2026/2027</p>
    </div>
    """, unsafe_allow_html=True)

# --- HALAMAN PINDAI ---
elif st.session_state.page == "Pindai":
    st.write("Pindai Uang")
    
    if st.button("DENGARKAN INSTRUKSI LENGKAP", use_container_width=True, type="secondary"):
        st.session_state.audio_instruksi = buat_audio("Selamat datang. Pilih sumber gambar, lalu tekan Proses Deteksi.")
    
    if st.session_state.audio_instruksi:
        st.audio(st.session_state.audio_instruksi, format="audio/mp3", autoplay=True)

    st.markdown("---")
    sumber = st.radio("Pilih sumber gambar:", ["Kamera Langsung", "Upload dari Galeri"], horizontal=True)

    if st.session_state.get("sumber_terakhir") != sumber:
        st.session_state.hasil = None
        st.session_state.conf = 0
        st.session_state.probabilitas = None
        st.session_state.audio_hasil = None
        st.session_state.hash_gambar_aktif = None
        st.session_state.sumber_terakhir = sumber

    gambar_input = st.camera_input("Arahkan kamera ke uang kertas") if sumber == "Kamera Langsung" else st.file_uploader("Pilih gambar uang...", type=["jpg", "jpeg", "png"])

    if gambar_input is not None:
        image = Image.open(gambar_input).convert("RGB")
        
        img_bytes = gambar_input.getvalue()
        current_hash = hashlib.md5(img_bytes).hexdigest()

        if st.session_state.hash_gambar_aktif != current_hash:
            st.session_state.hasil = None
            st.session_state.conf = 0
            st.session_state.probabilitas = None
            st.session_state.audio_hasil = None
            st.session_state.hash_gambar_aktif = current_hash

        col_img, col_btn = st.columns([1, 1])
        with col_img:
            st.image(image, caption="Gambar yang dipindai", use_container_width=True)
            
        with col_btn:
            if st.button("PROSES DETEKSI", use_container_width=True, type="primary"):
                with st.spinner("Menganalisis gambar..."):
                    nominal, conf, prob = prediksi_uang(image)
                    st.session_state.hasil = nominal
                    st.session_state.conf = conf
                    st.session_state.probabilitas = prob
                    st.session_state.audio_hasil = None
                    
                    if conf >= 70:
                        teks_suara = f"Uang {suara_nominal.get(nominal, nominal)}. {deskripsi_nominal.get(nominal, '')}"
                        st.session_state.audio_hasil = buat_audio(teks_suara)
                        if img_bytes.hex() not in st.session_state.hash_tercatat:
                            st.session_state.riwayat.append(nominal)
                            st.session_state.total_uang += int(nominal)
                            st.session_state.hash_tercatat.append(img_bytes.hex())
                    else:
                        st.warning("Gambar kurang jelas atau prediksi kurang meyakinkan.")
                        audio_peringatan = buat_audio("Maaf, uang belum dapat dikenali dengan yakin. Silakan atur kembali posisi uang dan pindai ulang.")
                        if audio_peringatan: st.audio(audio_peringatan, format="audio/mp3")

        if st.session_state.hasil is not None and st.session_state.conf >= 70:
            st.markdown("---")
            nominal = st.session_state.hasil
            st.markdown(f"""
            <div class="result-card">
                <div style="font-size: 60px; margin-bottom: 10px;">💵</div>
                <h3 style="margin-bottom: 5px; color: #475569;">Nominal Terdeteksi</h3>
                <p class="nominal-text">Rp {int(nominal):,}</p>
                <p style="font-size: 18px; color: #64748b;">Skor Keyakinan: {st.session_state.conf:.2f}%</p>
                <p style="font-size: 18px; color: #0f172a; font-weight: 600;">{deskripsi_nominal.get(nominal, '')}</p>
            </div>
            """.replace(",", "."), unsafe_allow_html=True)
            st.info(f"**Tips Aksesibilitas:** {fakta_uang.get(nominal, '')}")
            
            # --- GRAFIK DISTRIBUSI PROBABILITAS (FILTER KELAS VALID SAJA) ---
            prob = st.session_state.probabilitas
            if prob is not None:
                st.markdown("### Distribusi Probabilitas Prediksi")
                
                valid_indices = [i for i, c in enumerate(class_names[:len(prob)]) if c.isdigit()]
                labels_prob = [f"Rp {int(class_names[i]):,}".replace(",", ".") for i in valid_indices]
                values_prob = [prob[i] * 100 for i in valid_indices]
                
                fig_prob, ax_prob = plt.subplots(figsize=(8, 4))
                bars_prob = ax_prob.bar(labels_prob, values_prob, color="#059669")
                ax_prob.set_ylabel("Probabilitas (%)")
                ax_prob.set_title("Distribusi Probabilitas Tiap Nominal")
                ax_prob.bar_label(bars_prob, fmt="%.1f%%")
                plt.xticks(rotation=30)
                st.pyplot(fig_prob, use_container_width=True)

            if st.session_state.audio_hasil:
                st.audio(st.session_state.audio_hasil, format="audio/mp3", autoplay=True)
                if st.button("PUTAR ULANG SUARA HASIL", type="secondary"):
                    st.audio(st.session_state.audio_hasil, format="audio/mp3", autoplay=True)
        elif st.session_state.hasil is not None and st.session_state.conf < 70:
            st.error(f"Prediksi kurang meyakinkan ({st.session_state.conf:.2f}%). Silakan foto ulang.")

    st.markdown("---")
    st.write("Ringkasan Pemindaian")
    col_metrik1, col_metrik2 = st.columns(2)
    with col_metrik1:
        st.markdown(f"<div class='metric-card'><div class='metric-title'>Total Nominal Dipindai</div><div class='metric-value' style='color: #059669;'>Rp {st.session_state.total_uang:,}</div></div>".replace(",", "."), unsafe_allow_html=True)
    with col_metrik2:
        st.markdown(f"<div class='metric-card'><div class='metric-title'>Jumlah Lembar Uang</div><div class='metric-value' style='color: #059669;'>{len(st.session_state.riwayat)} Lembar</div></div>", unsafe_allow_html=True)
    
    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        if st.button("BACAKAN TOTAL RIWAYAT", use_container_width=True, type="primary"):
            if len(st.session_state.riwayat) > 0:
                teks = f"Total uang yang berhasil Anda pindai adalah {len(st.session_state.riwayat)} lembar. Dengan total nominal Rp {st.session_state.total_uang:,}."
                audio = buat_audio(teks.replace(",", "."))
                if audio: st.audio(audio, format="audio/mp3", autoplay=True)
            else:
                audio = buat_audio("Belum ada uang yang dipindai.")
                if audio: st.audio(audio, format="audio/mp3", autoplay=True)
    with col_btn2:
        if st.button("Hapus Semua Riwayat", use_container_width=True, type="secondary"):
            st.session_state.riwayat = []
            st.session_state.total_uang = 0
            st.session_state.hash_tercatat = []
            st.session_state.hasil = None
            st.session_state.conf = 0
            st.session_state.probabilitas = None
            st.session_state.audio_hasil = None
            st.rerun()

# =====================================
# 8. FOOTER SIMPLE
# =====================================
st.markdown("---")
st.caption("© 2026 SmartMoney. All Rights Reserved.")
