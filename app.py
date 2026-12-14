import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from gtts import gTTS
import io
import hashlib
import gdown
import os

# =====================================
# 1. KONFIGURASI
# =====================================
st.set_page_config(
    page_title="SmartMoney - Deteksi Uang",
    page_icon="💵",
    layout="wide"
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
    "audio_hasil": None,
    "hash_tercatat": [],
    "audio_instruksi": None,
    "cari_nominal": ""
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# =====================================
# 3. TAMPILAN WEBSITE (CSS)
# =====================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Poppins', sans-serif; }
.stApp { background-color: #f8fafc; }
.block-container { max-width: 1150px; padding-top: 2rem; }
h1, h2, h3 { color: #0f172a; }
p { color: #475569; line-height: 1.7; }
.logo { color: #0284c7; font-size: 27px; font-weight: 800; }

/* Tombol */
.stButton > button {
    background: #0284c7;
    color: white;
    border: none;
    border-radius: 10px;
    min-height: 50px;
    font-weight: 600;
    font-size: 16px;
}
.stButton > button:hover { background: #0369a1; color: white; }

/* Kartu Ringkasan Metrik */
.metric-card {
    background: white;
    padding: 20px;
    border: 2px solid #e2e8f0;
    border-radius: 15px;
    text-align: center;
    box-shadow: 0 4px 10px rgba(0,0,0,0.03);
}
.metric-title { font-size: 16px; color: #64748b; font-weight: 600; }
.metric-value { font-size: 32px; color: #0284c7; font-weight: 800; margin-top: 5px; }

/* Kartu Hasil Deteksi */
.result-card {
    background: white;
    border: 4px solid #0284c7;
    border-radius: 25px;
    padding: 40px 20px;
    text-align: center;
    box-shadow: 0 15px 30px rgba(2, 132, 199, 0.15);
    margin-top: 20px;
}
.nominal-text { font-size: 72px; font-weight: 800; color: #0284c7; margin: 10px 0; line-height: 1.1; }

/* Fakta Card */
.fakta-card {
    background: linear-gradient(135deg, #e0f2fe 0%, #bae6fd 100%);
    padding: 30px;
    border-radius: 20px;
    border-left: 6px solid #0284c7;
    margin-bottom: 20px;
}

/* Footer Style */
.footer-container {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 30px;
    padding: 40px 20px;
    border-top: 2px solid #e2e8f0;
    margin-top: 50px;
    background: white;
    border-radius: 20px;
}
.footer-col { flex: 1; min-width: 250px; }
</style>
""", unsafe_allow_html=True)

# =====================================
# 4. DATA NOMINAL & INFO
# =====================================
class_names = [
    '1000', '10000', '100000', '2000', '20000', '5000', '50000', 'indonesian-rupiah-dataset-main'
]

suara_nominal = {
    '1000': 'Seribu rupiah', '2000': 'Dua ribu rupiah', '5000': 'Lima ribu rupiah',
    '10000': 'Sepuluh ribu rupiah', '20000': 'Dua puluh ribu rupiah', 
    '50000': 'Lima puluh ribu rupiah', '100000': 'Seratus ribu rupiah'
}
deskripsi_nominal = {
    '1000': 'Uang kertas berwarna kuning kehijauan dengan gambar Tjut Meutia.',
    '2000': 'Uang kertas berwarna abu-abu dengan gambar Mohammad Hoesni Thamrin.',
    '5000': 'Uang kertas berwarna cokelat muda dengan gambar Dr. K.H. Idham Chalid.',
    '10000': 'Uang kertas berwarna ungu dengan gambar Frans Kaisiepo.',
    '20000': 'Uang kertas berwarna hijau dengan gambar Dr. G.S.S.J. Ratulangi.',
    '50000': 'Uang kertas berwarna biru dengan gambar Ir. H. Djuanda Kartawidjaja.',
    '100000': 'Uang kertas berwarna merah dengan gambar Soekarno dan Mohammad Hatta.'
}
fakta_uang = {
    '1000': 'Uang Rp1.000 memiliki kode tunanetra berupa satu garis lurus di sisi kiri dan kanan.',
    '2000': 'Uang Rp2.000 memiliki kode tunanetra berupa dua garis lurus di sisi kiri dan kanan.',
    '5000': 'Uang Rp5.000 memiliki kode tunanetra berupa satu garis putus-putus.',
    '10000': 'Uang Rp10.000 memiliki kode tunanetra berupa dua garis putus-putus.',
    '20000': 'Uang Rp20.000 memiliki kode tunanetra berupa tiga garis putus-putus.',
    '50000': 'Uang Rp50.000 memiliki kode tunanetra berupa garis miring sejajar.',
    '100000': 'Uang Rp100.000 memiliki kode tunanetra berupa dua garis lurus yang berhimpit.'
}

# =====================================
# 5. FUNGSI AUDIO
# =====================================
def buat_audio(teks):
    try:
        suara = gTTS(text=teks, lang="id")
        audio = io.BytesIO()
        suara.write_to_fp(audio)
        return audio.getvalue()
    except Exception:
        return None

# =====================================
# 6. LOAD MODEL
# =====================================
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

# =====================================
# 7. FUNGSI PREDIKSI
# =====================================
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
    return nominal, confidence

# =====================================
# 8. HALAMAN NAVIGASI
# =====================================
st.markdown('<div class="logo">💵 SmartMoney</div>', unsafe_allow_html=True)
st.markdown("---")

# --- HALAMAN BERANDA ---
if st.session_state.page == "Beranda":
    st.markdown("""
    <div style="background: white; border-radius: 25px; padding: 50px 35px; border: 1px solid #e2e8f0;">
        <h1 style="font-size: 45px;">Kenali Nominal Uang<br><span style="color: #0284c7;">Tanpa Harus Melihat.</span></h1>
        <p style="font-size: 17px; color: #64748b;">SmartMoney adalah asisten digital cerdas yang membantu teman tunanetra mengenali nominal uang kertas hanya dengan suara.</p>
    </div>
    """, unsafe_allow_html=True)
    col1, col2, col3 = st.columns([1, 1.5, 1])
    with col2:
        if st.button("🚀 MULAI APLIKASI SEKARANG", use_container_width=True):
            st.session_state.page = "Pindai"
            st.rerun()

# --- HALAMAN FITUR ---
elif st.session_state.page == "Fitur":
    st.title("Mengapa SmartMoney?")
    st.write("")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown('<div class="metric-card"><h2 style="font-size: 40px; margin:0;">⚡</h2><h3 style="color: #0284c7;">Deteksi Cepat</h3><p>Hanya butuh waktu sepersekian detik untuk mengenali nominal uang.</p></div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="metric-card"><h2 style="font-size: 40px; margin:0;">🔊</h2><h3 style="color: #0284c7;">Panduan Suara</h3><p>Hasil deteksi langsung dibacakan dengan suara yang jelas.</p></div>', unsafe_allow_html=True)
    with col3:
        st.markdown('<div class="metric-card"><h2 style="font-size: 40px; margin:0;">♿</h2><h3 style="color: #0284c7;">Desain Aksesibel</h3><p>Tampilan kontras tinggi dan tombol besar untuk tunanetra.</p></div>', unsafe_allow_html=True)

# --- HALAMAN EDUKASI & PENCARIAN (Fakta Uang) ---
elif st.session_state.page == "Edukasi":
    st.title("💡 Fakta & Edukasi Uang Rupiah")
    st.write("Pelajari ciri-ciri dan kode tunanetra pada uang kertas.")
    st.write("")
    
    pilihan = st.selectbox("Pilih Nominal untuk melihat info & suara:", list(suara_nominal.values()))
    if st.button("🔊 Dengarkan Info Uang Ini"):
        key_nominal = [k for k, v in suara_nominal.items() if v == pilihan][0]
        teks = f"{pilihan}. {deskripsi_nominal[key_nominal]}. {fakta_uang[key_nominal]}"
        audio = buat_audio(teks)
        if audio: st.audio(audio, format="audio/mp3", autoplay=True)
    
    st.markdown("---")
    
    for k, v in suara_nominal.items():
        st.markdown(f"""
        <div class="fakta-card">
            <h3 style="margin-top: 0; color: #0284c7;">{v}</h3>
            <p><b>Deskripsi:</b> {deskripsi_nominal[k]}</p>
            <p><b>Fakta Aksesibilitas:</b> {fakta_uang[k]}</p>
        </div>
        """, unsafe_allow_html=True)

# --- HALAMAN TENTANG ---
elif st.session_state.page == "Tentang":
    st.title("Tentang SmartMoney")
    st.write("""
    SmartMoney adalah proyek Tugas Akhir untuk mata kuliah Fisika A. 
    Aplikasi ini dikembangkan untuk membantu teman-teman tunanetra dalam mengenali nominal uang kertas menggunakan teknologi Computer Vision (CNN) dan Text-to-Speech.
    """)

# --- HALAMAN APLIKASI PINDAI ---
elif st.session_state.page == "Pindai":
    st.title("🔍 Pindai Uang")
    
    if st.button("🔊 DENGARKAN INSTRUKSI LENGKAP", use_container_width=True):
        teks_instruksi = (
            "Selamat datang di halaman pemindaian. "
            "Langkah pertama, silakan pilih sumber gambar. Anda bisa menggunakan kamera langsung atau mengunggah foto uang dari galeri. "
            "Langkah kedua, arahkan kamera atau pilih foto uang kertas dengan pencahayaan yang cukup. "
            "Langkah ketiga, tekan tombol Proses Deteksi. "
            "Aplikasi akan menganalisis gambar dan membacakan nominal uang secara otomatis. "
        )
        st.session_state.audio_instruksi = buat_audio(teks_instruksi)
    
    if st.session_state.audio_instruksi:
        st.audio(st.session_state.audio_instruksi, format="audio/mp3", autoplay=True)

    st.markdown("---")
    
    sumber = st.radio("Pilih sumber gambar:", ["📸 Kamera Langsung", "📁 Upload dari Galeri"], horizontal=True)
    gambar_input = st.camera_input("Arahkan kamera ke uang kertas") if sumber == "📸 Kamera Langsung" else st.file_uploader("Pilih gambar uang...", type=["jpg", "jpeg", "png"])

    if gambar_input is not None:
        image = Image.open(gambar_input).convert("RGB")
        col_img, col_btn = st.columns([1, 1])
        with col_img:
            st.image(image, caption="Gambar yang dipindai", use_container_width=True)
            
        with col_btn:
            if st.button("🚀 PROSES DETEKSI", use_container_width=True, type="primary"):
                with st.spinner("Menganalisis gambar..."):
                    nominal, conf = prediksi_uang(image)
                    st.session_state.hasil = nominal
                    st.session_state.conf = conf
                    st.session_state.audio_hasil = None
                    
                    if conf >= 70:
                        teks_suara = f"Uang {suara_nominal.get(nominal, nominal)}. {deskripsi_nominal.get(nominal, '')}"
                        st.session_state.audio_hasil = buat_audio(teks_suara)
                        
                        if gambar_input.getvalue().hex() not in st.session_state.hash_tercatat:
                            st.session_state.riwayat.append(nominal)
                            st.session_state.total_uang += int(nominal)
                            st.session_state.hash_tercatat.append(gambar_input.getvalue().hex())
                    else:
                        st.session_state.audio_hasil = buat_audio("Gambar kurang jelas. Silakan coba foto ulang.")

        if st.session_state.hasil is not None:
            st.markdown("---")
            st.subheader("📊 Hasil Deteksi")
            
            if st.session_state.conf >= 70:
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
                
                st.info(f"💡 **Tips Aksesibilitas:** {fakta_uang.get(nominal, '')}")

                if st.session_state.audio_hasil:
                    st.audio(st.session_state.audio_hasil, format="audio/mp3", autoplay=True)
                    if st.button("🔊 PUTAR ULANG SUARA HASIL"):
                        st.audio(st.session_state.audio_hasil, format="audio/mp3", autoplay=True)
            else:
                st.error(f"Prediksi kurang meyakinkan ({st.session_state.conf:.2f}%). Silakan foto ulang.")
                if st.session_state.audio_hasil:
                    st.audio(st.session_state.audio_hasil, format="audio/mp3", autoplay=True)

    st.markdown("---")
    st.subheader("💰 Ringkasan Pemindaian")
    col_metrik1, col_metrik2 = st.columns(2)
    
    with col_metrik1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Total Nominal Dipindai</div>
            <div class="metric-value">Rp {st.session_state.total_uang:,}</div>
        </div>
        """.replace(",", "."), unsafe_allow_html=True)
        
    with col_metrik2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Jumlah Lembar Uang</div>
            <div class="metric-value">{len(st.session_state.riwayat)} Lembar</div>
        </div>
        """, unsafe_allow_html=True)
    
    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        if st.button("🔊 BACAKAN TOTAL RIWAYAT", use_container_width=True):
            if len(st.session_state.riwayat) > 0:
                teks = f"Total uang yang berhasil Anda pindai adalah {len(st.session_state.riwayat)} lembar. Dengan total nominal Rp {st.session_state.total_uang:,}."
                audio = buat_audio(teks.replace(",", "."))
                if audio: st.audio(audio, format="audio/mp3", autoplay=True)
            else:
                audio = buat_audio("Belum ada uang yang dipindai.")
                if audio: st.audio(audio, format="audio/mp3", autoplay=True)
                
    with col_btn2:
        if st.button("🗑️ Hapus Semua Riwayat", use_container_width=True):
            st.session_state.riwayat = []
            st.session_state.total_uang = 0
            st.session_state.hash_tercatat = []
            st.session_state.hasil = None
            st.session_state.audio_hasil = None
            st.rerun()

# --- NAVIGASI BAWAH ---
if st.session_state.page != "Pindai":
    st.markdown("---")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        if st.button("🏠 Beranda", use_container_width=True):
            st.session_state.page = "Beranda"
            st.rerun()
    with col2:
        if st.button("✨ Fitur", use_container_width=True):
            st.session_state.page = "Fitur"
            st.rerun()
    with col3:
        if st.button("💡 Edukasi", use_container_width=True):
            st.session_state.page = "Edukasi"
            st.rerun()
    with col4:
        if st.button("ℹ️ Tentang", use_container_width=True):
            st.session_state.page = "Tentang"
            st.rerun()

# =====================================
# 9. FOOTER LENGKAP (Nama Dosen & Logo UPI)
# =====================================
st.markdown("""
<div class="footer-container">
    <div class="footer-col">
        <h2 style="color: #0284c7; margin-bottom: 10px;">💵 SmartMoney</h2>
        <p style="font-size: 14px;">Asisten digital berbasis CNN yang membantu penyandang tunanetra mengenali nominal uang kertas.</p>
        <p style="font-size: 12px; color: #94a3b8; margin-top: 20px;">© 2026 SmartMoney. Hak Cipta Dilindungi.</p>
    </div>
    
    <div class="footer-col" style="text-align: right;">
        <h4 style="color: #0f172a; margin-bottom: 10px;">Tugas Akhir Fisika A</h4>
        <p style="font-size: 14px; margin-bottom: 5px;"><b>Dibuat oleh:</b><br>Saskia Sabila Khoirunnisa</p>
        <p style="font-size: 14px; margin-bottom: 5px;"><b>Dosen Pengampu:</b><br>Dr. Selly Feranie, M.Si<br>Lathifa Nur Ramdhania, M.Sc</p>
        <div style="margin-top: 15px; display: flex; justify-content: flex-end; align-items: center; gap: 10px;">
            <span style="font-size: 14px; font-weight: 600; color: #64748b;">Universitas Pendidikan Indonesia</span>
            <img src="https://upload.wikimedia.org/wikipedia/commons/thumb/3/3b/Logo_Universitas_Pendidikan_Indonesia.png/240px-Logo_Universitas_Pendidikan_Indonesia.png" width="45" alt="Logo UPI">
        </div>
    </div>
</div>
""", unsafe_allow_html=True)
