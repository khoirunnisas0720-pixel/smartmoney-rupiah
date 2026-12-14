import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from gtts import gTTS
import io
import hashlib
import gdown

# ==========================================
# 1. KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(
    page_title="SmartMoney - Deteksi Uang",
    page_icon="💵",
    layout="wide",
    initial_sidebar_state="collapsed" # Sidebar otomatis tertutup
)

# ==========================================
# 2. DESAIN CSS (MENGHILANGKAN ELEMEN STREAMLIT)
# ==========================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Poppins', sans-serif; }
.stApp { background-color: #ffffff; color: #1e293b; }

/* --- MANTRA MENGHILANGKAN ELEMEN STREAMLIT --- */
#MainMenu {visibility: hidden;} /* Hilangkan menu titik tiga */
footer {visibility: hidden;} /* Hilangkan tulisan Made with Streamlit */
header {visibility: hidden;} /* Hilangkan header bawaan */
[data-testid="collapsedControl"] {display: none;} /* Hilangkan tombol panah sidebar */

/* Padding layar */
.block-container { padding-top: 2rem; padding-bottom: 2rem; max-width: 1200px; }

/* Teks */
h1, h2, h3 { color: #0f172a !important; font-weight: 700; }

/* TOMBOL UTAMA */
.stButton > button {
    background: #0ea5e9; color: white; border-radius: 50px; border: none;
    min-height: 60px; font-size: 20px; font-weight: 700; 
    box-shadow: 0 10px 20px rgba(14, 165, 233, 0.3); transition: all 0.3s ease;
    width: 100%;
}
.stButton > button:hover { background: #0284c7; transform: translateY(-3px); box-shadow: 0 15px 30px rgba(14, 165, 233, 0.5); color: white; }

/* TOMBOL SEKUNDER (Putar Audio) */
button[kind="secondary"] { 
    min-height: 50px !important; font-size: 16px !important; 
    background: #e0f2fe !important; color: #0284c7 !important; 
    border: 2px solid #0ea5e9 !important; box-shadow: none !important; 
}

/* KARTU HASIL DETEKSI */
.result-card { background: #ffffff; padding: 40px 20px; border-radius: 25px; border: 4px solid #0ea5e9; text-align: center; box-shadow: 0 15px 40px rgba(14, 165, 233, 0.2); margin-top: 30px; }
.nominal-text { font-size: 72px; font-weight: 800; color: #0284c7; margin: 10px 0; line-height: 1.1; text-align: center; }
.icon-uang { font-size: 60px; margin-bottom: 10px; text-align: center; }

/* KARTU METRIK */
.metric-card { background: #ffffff; padding: 25px; border-radius: 15px; border: 2px solid #e2e8f0; text-align: center; box-shadow: 0 4px 15px rgba(0,0,0,0.03); }
.metric-label { font-size: 16px; color: #64748b; font-weight: 600; margin-bottom: 10px; text-align: center; }
.metric-value { font-size: 32px; color: #0ea5e9; font-weight: 700; text-align: center; }

/* DESAIN LANDING PAGE */
.navbar { display: flex; justify-content: space-between; align-items: center; padding: 20px 0; border-bottom: 1px solid #e2e8f0; margin-bottom: 30px; }
.nav-logo { font-size: 26px; font-weight: 800; color: #0ea5e9; }
.nav-links { display: flex; gap: 20px; font-weight: 600; color: #475569; }

.hero-section { display: flex; align-items: center; padding: 60px 40px; background: linear-gradient(135deg, #f0f9ff 0%, #e0f2fe 100%); border-radius: 30px; margin-bottom: 50px; }
.hero-text { flex: 1; padding-right: 40px; }
.hero-title { font-size: 56px; font-weight: 800; line-height: 1.1; margin-bottom: 20px; }
.hero-title span { color: #0ea5e9; }
.hero-subtitle { font-size: 20px; color: #475569; margin-bottom: 30px; line-height: 1.6; }
.hero-image { flex: 1; text-align: center; }
.hero-image img { width: 100%; max-width: 450px; border-radius: 20px; box-shadow: 0 20px 40px rgba(0,0,0,0.1); }

.section-title { text-align: center; font-size: 36px; font-weight: 700; margin: 60px 0 40px 0; color: #0f172a; }
.feature-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 30px; padding: 0 20px; margin-bottom: 60px; }
.feature-card { background: #ffffff; padding: 40px 30px; border-radius: 20px; text-align: center; border: 1px solid #e2e8f0; box-shadow: 0 10px 30px rgba(0,0,0,0.03); transition: 0.3s; }
.feature-card:hover { transform: translateY(-5px); box-shadow: 0 20px 40px rgba(0,0,0,0.08); }
.feature-icon { font-size: 50px; margin-bottom: 20px; }
.feature-title { font-size: 22px; font-weight: 700; color: #0f172a; margin-bottom: 15px; }
.feature-desc { font-size: 16px; color: #64748b; line-height: 1.6; }

.footer { text-align: center; padding: 40px; color: #94a3b8; border-top: 1px solid #e2e8f0; margin-top: 50px; }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 3. SESSION STATE & DATA
# ==========================================
defaults = {
    "mulai": False, "riwayat": [], "total_uang": 0, "audio_hasil": None,
    "hasil_terakhir": None, "audio_pembuka": None, "hash_gambar_aktif": None, "hash_tercatat": []
}
for key, value in defaults.items():
    if key not in st.session_state: st.session_state[key] = value

class_names = ['1000', '10000', '100000', '2000', '20000', '5000', '50000', 'indonesian-rupiah-dataset-main']
suara_nominal = {'1000': 'Seribu rupiah', '2000': 'Dua ribu rupiah', '5000': 'Lima ribu rupiah', '10000': 'Sepuluh ribu rupiah', '20000': 'Dua puluh ribu rupiah', '50000': 'Lima puluh ribu rupiah', '100000': 'Seratus ribu rupiah'}

# ==========================================
# 4. FUNGSI & MODEL
# ==========================================
@st.cache_data(show_spinner=False)
def buat_audio(teks):
    try:
        suara = gTTS(text=teks, lang='id')
        audio = io.BytesIO()
        suara.write_to_fp(audio)
        return audio.getvalue()
    except Exception: return None

@st.cache_resource(show_spinner="Menyiapkan sistem...")
def load_model():
    file_id = "1Dk5ymbmG-oQSnpVkoBpziM0A0KR3ePWq"
    url = f'https://drive.google.com/uc?id={file_id}'
    output = 'model_uang.tflite'
    gdown.download(url, output, quiet=False)
    interpreter = tf.lite.Interpreter(model_path=output)
    interpreter.allocate_tensors()
    return interpreter

try:
    interpreter = load_model()
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]
    input_shape = input_details['shape']
    input_dtype = input_details['dtype']
    output_dtype = output_details['dtype']
    input_scale, input_zero_point = input_details['quantization']
    output_scale, output_zero_point = output_details['quantization']
except Exception as e:
    st.error(f"Gagal memuat sistem: {e}")
    st.stop()

def preprocessing_gambar(image):
    tinggi, lebar, channel = int(input_shape[1]), int(input_shape[2]), int(input_shape[3])
    image = image.resize((lebar, tinggi))
    if channel == 1:
        image = image.convert("L")
        img_array = np.array(image, dtype=np.float32)
        img_array = np.expand_dims(img_array, axis=-1)
    else:
        image = image.convert("RGB")
        img_array = np.array(image, dtype=np.float32)
    img_array = img_array / 255.0
    if input_dtype in (np.uint8, np.int8):
        img_array = (img_array / input_scale + input_zero_point)
        batas = np.iinfo(input_dtype)
        img_array = np.clip(img_array, batas.min, batas.max).astype(input_dtype)
    else:
        img_array = img_array.astype(input_dtype)
    return np.expand_dims(img_array, axis=0)

def prediksi_uang(image):
    img_array = preprocessing_gambar(image)
    interpreter.set_tensor(input_details['index'], img_array)
    interpreter.invoke()
    predictions = interpreter.get_tensor(output_details['index'])
    if output_dtype in (np.uint8, np.int8):
        predictions = (predictions.astype(np.float32) - output_zero_point) * output_scale
    predictions = predictions[0]
    indeks = int(np.argmax(predictions))
    nominal = class_names[indeks]
    confidence = float(predictions[indeks] * 100)
    return nominal, confidence

# ==========================================
# 5. LANDING PAGE (HALAMAN DEPAN)
# ==========================================
if not st.session_state.mulai:
    
    # Navbar
    st.markdown("""
    <div class="navbar">
        <div class="nav-logo">💵 SmartMoney</div>
        <div class="nav-links">
            <span>Beranda</span>
            <span>Fitur</span>
            <span>Tentang</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Hero Section
    st.markdown("""
    <div class="hero-section">
        <div class="hero-text">
            <div class="hero-title">Kenali Nominal Uang<br><span>Tanpa Harus Melihat.</span></div>
            <div class="hero-subtitle">SmartMoney adalah asisten digital cerdas yang membantu teman tunanetra mengenali nominal uang kertas hanya dengan suara.</div>
        </div>
        <div class="hero-image">
            <img src="https://cdn-icons-png.flaticon.com/512/2489/2489756.png" alt="Ilustrasi Uang">
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Tombol Mulai
    col1, col2, col3 = st.columns([1, 1.5, 1])
    with col2:
        if st.button("🚀 MULAI APLIKASI SEKARANG", use_container_width=True):
            st.session_state.mulai = True
            st.rerun()
            
    # Fitur Section
    st.markdown("""
    <div class="section-title">Mengapa SmartMoney?</div>
    <div class="feature-grid">
        <div class="feature-card">
            <div class="feature-icon">⚡</div>
            <div class="feature-title">Deteksi Cepat</div>
            <div class="feature-desc">Hanya butuh waktu sepersekian detik untuk mengenali nominal uang kertas Anda.</div>
        </div>
        <div class="feature-card">
            <div class="feature-icon">🔊</div>
            <div class="feature-title">Panduan Suara</div>
            <div class="feature-desc">Hasil deteksi akan langsung dibacakan melalui suara yang jelas dan ramah.</div>
        </div>
        <div class="feature-card">
            <div class="feature-icon">♿</div>
            <div class="feature-title">Desain Aksesibel</div>
            <div class="feature-desc">Tampilan kontras tinggi dan tombol besar, dirancang khusus untuk tunanetra.</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Footer Landing Page
    st.markdown("""
    <div class="footer">
        <p>© 2026 SmartMoney. Dibuat oleh Saskia Sabila Khoirunnisa.</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.stop()

# ==========================================
# 6. APLIKASI UTAMA (SETELAH KLIK MULAI)
# ==========================================

# Navbar Aplikasi (Ada tombol kembali)
col_nav1, col_nav2 = st.columns([4, 1])
with col_nav1:
    st.markdown("<h2 style='color: #0ea5e9; margin:0;'>💵 SmartMoney</h2>", unsafe_allow_html=True)
with col_nav2:
    if st.button("⬅️ Kembali"):
        st.session_state.mulai = False
        st.rerun()
st.markdown("---")

# Tombol Instruksi
if st.button("🔊 DENGARKAN INSTRUKSI PENGGUNAAN", use_container_width=True, type="secondary"):
    st.session_state.audio_pembuka = buat_audio("Selamat datang di SmartMoney. Silakan pilih metode foto atau unggah gambar uang. Tekan tombol proses deteksi, dan aplikasi akan membacakan hasilnya untuk Anda.")
    st.rerun()

if st.session_state.audio_pembuka:
    st.audio(st.session_state.audio_pembuka, format="audio/mp3", autoplay=True)

st.markdown("---")

# Area Kamera / Upload
sumber = st.radio("Pilih sumber gambar:", ["📸 Kamera Langsung", "📁 Upload dari Galeri"], horizontal=True)

gambar_input = None
if sumber == "📸 Kamera Langsung":
    gambar_input = st.camera_input("Arahkan kamera tepat ke uang kertas")
else:
    gambar_input = st.file_uploader("Seret & letakkan gambar uang di sini", type=["jpg", "jpeg", "png"])

if gambar_input is not None:
    try:
        image = Image.open(gambar_input).convert("RGB")
        img_bytes = gambar_input.getvalue()
        current_hash = hashlib.md5(img_bytes).hexdigest()

        if st.session_state.hash_gambar_aktif != current_hash:
            st.session_state.hasil_terakhir = None
            st.session_state.audio_hasil = None
            st.session_state.hash_gambar_aktif = current_hash

        col1, col2 = st.columns([1, 1])
        with col1:
            st.image(image, caption="Gambar yang dipindai", use_container_width=True)

        with col2:
            if st.button("🚀 PROSES DETEKSI", use_container_width=True, type="primary"):
                with st.spinner("Sedang menganalisis..."):
                    nominal, confidence = prediksi_uang(image)
                    st.session_state.hasil_terakhir = {"nominal": nominal, "confidence": confidence, "hash": current_hash}
                    st.session_state.audio_hasil = None

                    if confidence >= 70:
                        if current_hash not in st.session_state.hash_tercatat:
                            st.session_state.riwayat.append(nominal)
                            st.session_state.total_uang += int(nominal)
                            st.session_state.hash_tercatat.append(current_hash)
                        teks = f"Perkiraan nominal uang adalah {suara_nominal[nominal]}."
                        st.session_state.audio_hasil = buat_audio(teks)
                    else:
                        st.session_state.audio_hasil = buat_audio("Gambar tidak dikenali dengan jelas. Silakan coba foto kembali.")

        # TAMPILAN HASIL
        hasil = st.session_state.hasil_terakhir
        if hasil is not None and hasil["hash"] == current_hash:
            if hasil["confidence"] >= 70:
                nominal = hasil["nominal"]
                st.markdown(f"""
                <div class="result-card">
                    <div class="icon-uang">💵</div>
                    <h3 style="color:#475569; margin-bottom:0;">Nominal Terdeteksi</h3>
                    <p class="nominal-text">Rp {int(nominal):,}</p>
                    <p style="color:#64748b; font-size: 18px;">Skor Keyakinan: {hasil['confidence']:.2f}%</p>
                </div>
                """.replace(",", "."), unsafe_allow_html=True)

                if st.session_state.audio_hasil:
                    st.audio(st.session_state.audio_hasil, format="audio/mp3", autoplay=True)
                    if st.button("🔊 PUTAR ULANG SUARA", use_container_width=True):
                        st.audio(st.session_state.audio_hasil, format="audio/mp3", autoplay=True)
                else:
                    st.warning("Audio tidak dapat dibuat. Periksa koneksi internet.")
            else:
                st.error(f"Prediksi kurang meyakinkan ({hasil['confidence']:.2f}%). Silakan coba foto kembali.")

    except Exception as e:
        st.error(f"Gambar gagal diproses: {e}")

# RINGKASAN
st.markdown("---")
st.subheader("💰 Ringkasan")
col_m1, col_m2, col_btn = st.columns([2, 2, 1])
with col_m1:
    st.markdown(f"<div class='metric-card'><div class='metric-label'>Total Nominal</div><div class='metric-value'>Rp {st.session_state.total_uang:,}</div></div>".replace(",", "."), unsafe_allow_html=True)
with col_m2:
    st.markdown(f"<div class='metric-card'><div class='metric-label'>Jumlah Uang</div><div class='metric-value'>{len(st.session_state.riwayat)} Lembar</div></div>", unsafe_allow_html=True)
with col_btn:
    st.write("")
    st.write("")
    if st.button("🗑️ Hapus"):
        st.session_state.riwayat = []
        st.session_state.total_uang = 0
        st.session_state.audio_hasil = None
        st.session_state.hasil_terakhir = None
        st.session_state.hash_gambar_aktif = None
        st.session_state.hash_tercatat = []
        st.rerun()

if st.session_state.riwayat:
    cols = st.columns(4)
    for i, item in enumerate(st.session_state.riwayat):
        with cols[i % 4]:
            st.info(f"Scan ke-{i+1}: Rp {int(item):,}".replace(",", "."))

# Footer Aplikasi
st.markdown("""
<div class="footer">
    <p>© 2026 SmartMoney. Dibuat oleh Saskia Sabila Khoirunnisa.</p>
</div>
""", unsafe_allow_html=True)
