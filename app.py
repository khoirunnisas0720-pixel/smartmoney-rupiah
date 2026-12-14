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
    page_title="SmartMoney",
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
    "audio_hasil": None,
    "hash_tercatat": []
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# =====================================
# 3. TAMPILAN WEBSITE
# =====================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif;
}

.stApp {
    background-color: #f8fafc;
}

.block-container {
    max-width: 1150px;
    padding-top: 2rem;
}

h1, h2, h3 {
    color: #0f172a;
}

p {
    color: #475569;
    line-height: 1.7;
}

.logo {
    color: #0284c7;
    font-size: 27px;
    font-weight: 800;
}

.hero {
    background: white;
    border-radius: 25px;
    padding: 50px 35px;
    border: 1px solid #e2e8f0;
    margin: 25px 0;
}

.hero-title {
    font-size: 45px;
    font-weight: 800;
    line-height: 1.2;
    color: #0f172a;
}

.highlight {
    color: #0284c7;
}

.hero-desc {
    font-size: 17px;
    color: #64748b;
}

.feature {
    background: white;
    border: 1px solid #e2e8f0;
    border-radius: 18px;
    padding: 25px;
    min-height: 190px;
}

.feature-icon {
    font-size: 38px;
}

.feature-title {
    font-size: 19px;
    font-weight: 700;
    color: #0284c7;
}

.result {
    background: white;
    border: 2px solid #0284c7;
    border-radius: 20px;
    padding: 30px;
    text-align: center;
}

.nominal {
    font-size: 55px;
    font-weight: 800;
    color: #0284c7;
}

.metric {
    background: white;
    padding: 20px;
    border: 1px solid #e2e8f0;
    border-radius: 15px;
    text-align: center;
}

.metric-value {
    font-size: 28px;
    font-weight: 800;
    color: #0284c7;
}

.stButton > button {
    background: #0284c7;
    color: white;
    border: none;
    border-radius: 10px;
    min-height: 45px;
    font-weight: 600;
}

.stButton > button:hover {
    background: #0369a1;
    color: white;
}

.footer {
    text-align: center;
    color: #64748b;
    border-top: 1px solid #e2e8f0;
    margin-top: 60px;
    padding: 25px;
}

@media(max-width: 600px) {
    .hero {
        padding: 25px 18px;
    }
    .hero-title {
        font-size: 32px;
    }
}
</style>
""", unsafe_allow_html=True)

# =====================================
# 4. DATA NOMINAL
# =====================================
# PASTIKAN URUTAN INI SESUAI DENGAN TRAINING CNN (8 KELAS)
class_names = [
    '1000', '10000', '100000',
    '2000', '20000', '5000', '50000',
    'indonesian-rupiah-dataset-main'
]

suara_nominal = {
    '1000': 'Seribu rupiah',
    '2000': 'Dua ribu rupiah',
    '5000': 'Lima ribu rupiah',
    '10000': 'Sepuluh ribu rupiah',
    '20000': 'Dua puluh ribu rupiah',
    '50000': 'Lima puluh ribu rupiah',
    '100000': 'Seratus ribu rupiah'
}

# =====================================
# 5. AUDIO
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
# 6. LOAD MODEL CNN
# =====================================
@st.cache_resource
def load_model():
    file_id = "1Dk5ymbmG-oQSnpVkoBpziM0A0KR3ePWq"
    output = "model_uang.tflite"

    if not os.path.exists(output):
        url = f"https://drive.google.com/uc?id={file_id}"
        hasil = gdown.download(url, output, quiet=False)

        if not hasil:
            raise RuntimeError("Model gagal diunduh.")

    interpreter = tf.lite.Interpreter(
        model_path=output
    )
    interpreter.allocate_tensors()

    return interpreter

try:
    interpreter = load_model()
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]

    if len(class_names) != output_detail["shape"][-1]:
        st.error("Jumlah kelas tidak sesuai dengan model CNN.")
        st.stop()

except Exception as e:
    st.error(f"Model gagal dimuat: {e}")
    st.stop()

# =====================================
# 7. PREPROCESSING GAMBAR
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

        if scale == 0:
            raise ValueError("Kuantisasi input tidak valid.")

        array = array / scale + zero_point
        batas = np.iinfo(input_detail["dtype"])
        array = np.clip(array, batas.min, batas.max)

    array = array.astype(input_detail["dtype"])
    return np.expand_dims(array, axis=0)

# =====================================
# 8. PREDIKSI CNN
# =====================================
def prediksi_uang(image):
    array = preprocessing_gambar(image)

    interpreter.set_tensor(
        input_detail["index"], array
    )
    interpreter.invoke()

    output = interpreter.get_tensor(
        output_detail["index"]
    )

    if output_detail["dtype"] in (np.uint8, np.int8):
        scale, zero_point = output_detail["quantization"]
        output = (output.astype(np.float32) - zero_point) * scale

    output = output[0]

    index = int(np.argmax(output))
    nominal = class_names[index]
    confidence = float(output[index] * 100)

    return nominal, confidence

# =====================================
# 9. LOGIKA HALAMAN (SIMPEL)
# =====================================
# Navbar
st.markdown('<div class="logo">💵 SmartMoney</div>', unsafe_allow_html=True)
st.markdown("---")

# --- HALAMAN BERANDA ---
if st.session_state.page == "Beranda":
    st.markdown("""
    <div class="hero">
        <div class="hero-title">Kenali Nominal Uang<br><span class="highlight">Tanpa Harus Melihat.</span></div>
        <p class="hero-desc">SmartMoney adalah asisten digital cerdas yang membantu teman tunanetra mengenali nominal uang kertas hanya dengan suara.</p>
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
        st.markdown('<div class="feature"><div class="feature-icon">⚡</div><div class="feature-title">Deteksi Cepat</div><p style="font-size: 14px;">Hanya butuh waktu sepersekian detik untuk mengenali nominal uang.</p></div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="feature"><div class="feature-icon">🔊</div><div class="feature-title">Panduan Suara</div><p style="font-size: 14px;">Hasil deteksi langsung dibacakan dengan suara yang jelas.</p></div>', unsafe_allow_html=True)
    with col3:
        st.markdown('<div class="feature"><div class="feature-icon">♿</div><div class="feature-title">Desain Aksesibel</div><p style="font-size: 14px;">Tampilan kontras tinggi dan tombol besar untuk tunanetra.</p></div>', unsafe_allow_html=True)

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
    
    if st.button("🔊 DENGARKAN INSTRUKSI"):
        audio = buat_audio("Silakan unggah atau foto uang kertas. Tekan proses deteksi.")
        if audio: st.audio(audio, format="audio/mp3", autoplay=True)

    sumber = st.radio("Pilih sumber gambar:", ["📸 Kamera", "📁 Upload"], horizontal=True)
    gambar_input = st.camera_input("Arahkan kamera") if sumber == "📸 Kamera" else st.file_uploader("Pilih gambar", type=["jpg", "png"])

    if gambar_input is not None:
        image = Image.open(gambar_input).convert("RGB")
        st.image(image, width=300)
        
        if st.button("🚀 PROSES DETEKSI"):
            with st.spinner("Menganalisis..."):
                nominal, conf = prediksi_uang(image)
                st.markdown(f"""
                <div class="result">
                    <h3>Nominal Terdeteksi</h3>
                    <div class="nominal">Rp {int(nominal):,}</div>
                    <p>Keyakinan: {conf:.2f}%</p>
                </div>
                """.replace(",", "."), unsafe_allow_html=True)
                
                if conf >= 70:
                    teks = f"Uang {suara_nominal.get(nominal, nominal)}"
                    audio = buat_audio(teks)
                    if audio: st.audio(audio, format="audio/mp3", autoplay=True)
                    
                    if gambar_input.getvalue().hex() not in st.session_state.hash_tercatat:
                        st.session_state.riwayat.append(nominal)
                        st.session_state.total_uang += int(nominal)
                        st.session_state.hash_tercatat.append(gambar_input.getvalue().hex())

# --- NAVIGASI BAWAH (Hanya muncul kalau bukan di halaman pindai) ---
if st.session_state.page != "Pindai":
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("🏠 Beranda", use_container_width=True):
            st.session_state.page = "Beranda"
            st.rerun()
    with col2:
        if st.button("✨ Fitur", use_container_width=True):
            st.session_state.page = "Fitur"
            st.rerun()
    with col3:
        if st.button("ℹ️ Tentang", use_container_width=True):
            st.session_state.page = "Tentang"
            st.rerun()

# =====================================
# 10. FOOTER PROFESIONAL (3 KOLOM)
# =====================================
st.markdown("""
<div class="footer" style="
    text-align: left;
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 30px;
    padding: 35px 10px;
">
    <div style="flex: 1; min-width: 250px;">
        <h3 style="color: #0284c7;">💵 SmartMoney</h3>
        <p style="font-size: 14px;">
            Asisten digital berbasis CNN yang membantu
            penyandang tunanetra dan low vision mengenali
            nominal uang kertas melalui panduan suara.
        </p>
    </div>

    <div style="flex: 1; min-width: 150px;">
        <h4 style="color: #0f172a;">Tautan Cepat</h4>
        <p style="font-size: 14px;">Beranda</p>
        <p style="font-size: 14px;">Fitur</p>
        <p style="font-size: 14px;">Tentang</p>
        <p style="font-size: 14px;">Deteksi</p>
    </div>

    <div style="flex: 1; min-width: 200px;">
        <h4 style="color: #0f172a;">Informasi</h4>
        <p style="font-size: 14px;">Tugas Akhir Fisika A</p>
        <p style="font-size: 14px;">Dibuat oleh: Saskia Sabila K.</p>
        <p style="font-size: 14px;">© 2026 SmartMoney</p>
    </div>
</div>
""", unsafe_allow_html=True)
