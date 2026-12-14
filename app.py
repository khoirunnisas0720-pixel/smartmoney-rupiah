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
    initial_sidebar_state="collapsed"
)

# ==========================================
# 2. STATE UNTUK TEMA (TERANG/GELAP) & HALAMAN
# ==========================================
if "tema_gelap" not in st.session_state:
    st.session_state.tema_gelap = False
if "halaman_aktif" not in st.session_state:
    st.session_state.halaman_aktif = "Beranda" # Beranda, Fitur, Tentang
if "mulai" not in st.session_state:
    st.session_state.mulai = False

# Warna Tema
if st.session_state.tema_gelap:
    bg_color = "#0f172a"
    text_color = "#f8fafc"
    card_bg = "#1e293b"
    border_color = "#334155"
    nav_bg = "#1e293b"
else:
    bg_color = "#ffffff"
    text_color = "#1e293b"
    card_bg = "#ffffff"
    border_color = "#e2e8f0"
    nav_bg = "#f8fafc"

# ==========================================
# 3. DESAIN CSS DINAMIS
# ==========================================
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700;800&display=swap');
html, body, [class*="css"] {{ font-family: 'Poppins', sans-serif; }}
.stApp {{ background-color: {bg_color}; color: {text_color}; }}

/* Hilangkan elemen Streamlit */
#MainMenu {{visibility: hidden;}}
footer {{visibility: hidden;}}
header {{visibility: hidden;}}
[data-testid="collapsedControl"] {{display: none;}}
.block-container {{ padding-top: 1rem; padding-bottom: 1rem; max-width: 1200px; }}

/* Warna Teks */
h1, h2, h3, p, span {{ color: {text_color} !important; }}

/* NAVBAR */
.navbar {{
    display: flex; justify-content: space-between; align-items: center;
    padding: 15px 30px; background: {nav_bg}; border-radius: 15px;
    border: 1px solid {border_color}; margin-bottom: 30px;
}}
.nav-logo {{ font-size: 24px; font-weight: 800; color: #0ea5e9 !important; }}
.nav-menu {{ display: flex; gap: 20px; font-weight: 600; }}

/* TOMBOL NAVIGASI ATAS (Pura-pura jadi link teks) */
.nav-btn button {{
    background: transparent !important; color: {text_color} !important;
    border: none !important; box-shadow: none !important;
    font-size: 16px !important; min-height: 30px !important; padding: 0 !important;
}}
.nav-btn button:hover {{ color: #0ea5e9 !important; }}

/* TOMBOL UTAMA BESAR */
.btn-utama button {{
    background: #0ea5e9 !important; color: white !important; border-radius: 50px !important; border: none !important;
    min-height: 60px !important; font-size: 20px !important; font-weight: 700 !important; 
    box-shadow: 0 10px 20px rgba(14, 165, 233, 0.3) !important; transition: all 0.3s ease !important;
    width: 100% !important;
}}
.btn-utama button:hover {{ background: #0284c7 !important; transform: translateY(-3px); }}

/* TOMBOL TEMA */
.btn-tema button {{
    background: {card_bg} !important; color: {text_color} !important;
    border: 2px solid {border_color} !important; border-radius: 50px !important;
    min-height: 40px !important; font-size: 14px !important; width: 100% !important;
}}

/* KARTU FITUR */
.feature-card {{
    background: {card_bg}; padding: 40px 30px; border-radius: 20px; text-align: center;
    border: 1px solid {border_color}; box-shadow: 0 10px 30px rgba(0,0,0,0.05); height: 100%;
}}
.feature-icon {{ font-size: 50px; margin-bottom: 20px; }}
.feature-title {{ font-size: 22px; font-weight: 700; color: #0ea5e9 !important; margin-bottom: 15px; }}

/* KARTU HASIL DETEKSI */
.result-card {{ background: {card_bg}; padding: 40px 20px; border-radius: 25px; border: 4px solid #0ea5e9; text-align: center; box-shadow: 0 15px 40px rgba(14, 165, 233, 0.2); margin-top: 30px; }}
.nominal-text {{ font-size: 72px; font-weight: 800; color: #0ea5e9 !important; margin: 10px 0; line-height: 1.1; }}
.icon-uang {{ font-size: 60px; margin-bottom: 10px; }}

/* KARTU METRIK */
.metric-card {{ background: {card_bg}; padding: 25px; border-radius: 15px; border: 2px solid {border_color}; text-align: center; }}
.metric-label {{ font-size: 16px; color: {text_color} !important; font-weight: 600; margin-bottom: 10px; }}
.metric-value {{ font-size: 32px; color: #0ea5e9 !important; font-weight: 700; }}

/* DESAIN LANDING PAGE */
.hero-section {{ display: flex; align-items: center; padding: 60px 40px; background: linear-gradient(135deg, {nav_bg} 0%, {card_bg} 100%); border-radius: 30px; margin-bottom: 50px; border: 1px solid {border_color}; }}
.hero-title {{ font-size: 56px; font-weight: 800; line-height: 1.1; margin-bottom: 20px; }}
.hero-title span {{ color: #0ea5e9 !important; }}
.hero-image img {{ width: 100%; max-width: 450px; border-radius: 20px; }}

.footer {{ text-align: center; padding: 40px; color: {text_color} !important; border-top: 1px solid {border_color}; margin-top: 50px; }}
</style>
""", unsafe_allow_html=True)

# ==========================================
# 4. DATA & MODEL
# ==========================================
defaults = {"riwayat": [], "total_uang": 0, "audio_hasil": None, "hasil_terakhir": None, "audio_pembuka": None, "hash_gambar_aktif": None, "hash_tercatat": []}
for key, value in defaults.items():
    if key not in st.session_state: st.session_state[key] = value

class_names = ['1000', '10000', '100000', '2000', '20000', '5000', '50000', 'indonesian-rupiah-dataset-main']
suara_nominal = {'1000': 'Seribu rupiah', '2000': 'Dua ribu rupiah', '5000': 'Lima ribu rupiah', '10000': 'Sepuluh ribu rupiah', '20000': 'Dua puluh ribu rupiah', '50000': 'Lima puluh ribu rupiah', '100000': 'Seratus ribu rupiah'}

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
# 5. TAMPILAN UTAMA (LANDING PAGE ATAU APLIKASI)
# ==========================================
if not st.session_state.mulai:
    
    # --- NAVBAR DENGAN MENU YANG BISA DIKLIK ---
    col_logo, col_beranda, col_fitur, col_tentang, col_tema = st.columns([3, 1, 1, 1, 1.5])
    with col_logo:
        st.markdown("<h2 style='color: #0ea5e9; margin:0;'>💵 SmartMoney</h2>", unsafe_allow_html=True)
    with col_beranda:
        st.markdown('<div class="nav-btn">', unsafe_allow_html=True)
        if st.button("Beranda"): st.session_state.halaman_aktif = "Beranda"; st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)
    with col_fitur:
        st.markdown('<div class="nav-btn">', unsafe_allow_html=True)
        if st.button("Fitur"): st.session_state.halaman_aktif = "Fitur"; st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)
    with col_tentang:
        st.markdown('<div class="nav-btn">', unsafe_allow_html=True)
        if st.button("Tentang"): st.session_state.halaman_aktif = "Tentang"; st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)
    with col_tema:
        st.markdown('<div class="btn-tema">', unsafe_allow_html=True)
        label_tema = "☀️ Mode Terang" if st.session_state.tema_gelap else "🌙 Mode Gelap"
        if st.button(label_tema):
            st.session_state.tema_gelap = not st.session_state.tema_gelap
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)
        
    st.markdown(f"<hr style='border: 1px solid {border_color}; margin-top: 0;'>", unsafe_allow_html=True)

    # --- KONTEN BERDASARKAN MENU YANG DIKLIK ---
    if st.session_state.halaman_aktif == "Beranda":
        st.markdown(f"""
        <div class="hero-section">
            <div style="flex: 1; padding-right: 40px;">
                <div class="hero-title">Kenali Nominal Uang<br><span>Tanpa Harus Melihat.</span></div>
                <p style="font-size: 20px; margin-bottom: 30px;">SmartMoney adalah asisten digital cerdas yang membantu teman tunanetra mengenali nominal uang kertas hanya dengan suara.</p>
            </div>
            <div class="hero-image" style="flex: 1; text-align: center;">
                <img src="https://cdn-icons-png.flaticon.com/512/2489/2489756.png" alt="Ilustrasi Uang">
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns([1, 1.5, 1])
        with col2:
            st.markdown('<div class="btn-utama">', unsafe_allow_html=True)
            if st.button("🚀 MULAI APLIKASI SEKARANG"):
                st.session_state.mulai = True
                st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)

    elif st.session_state.halaman_aktif == "Fitur":
        st.markdown("<h2 style='text-align: center; margin-bottom: 40px;'>Mengapa SmartMoney?</h2>", unsafe_allow_html=True)
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown('<div class="feature-card"><div class="feature-icon">⚡</div><div class="feature-title">Deteksi Cepat</div><p>Hanya butuh waktu sepersekian detik untuk mengenali nominal uang kertas Anda.</p></div>', unsafe_allow_html=True)
        with col2:
            st.markdown('<div class="feature-card"><div class="feature-icon">🔊</div><div class="feature-title">Panduan Suara</div><p>Hasil deteksi akan langsung dibacakan melalui suara yang jelas dan ramah.</p></div>', unsafe_allow_html=True)
        with col3:
            st.markdown('<div class="feature-card"><div class="feature-icon">♿</div><div class="feature-title">Desain Aksesibel</div><p>Tampilan kontras tinggi dan tombol besar, dirancang khusus untuk tunanetra.</p></div>', unsafe_allow_html=True)

    elif st.session_state.halaman_aktif == "Tentang":
        st.markdown("""
        <div style="text-align: center; padding: 50px 20px;">
            <h2>Tentang SmartMoney</h2>
            <p style="font-size: 18px; max-width: 800px; margin: 20px auto;">
                SmartMoney adalah proyek Tugas Akhir untuk mata kuliah Fisika A. 
                Aplikasi ini dikembangkan untuk membantu teman-teman tunanetra dalam mengenali nominal uang kertas menggunakan teknologi Computer Vision (CNN) dan Text-to-Speech.
            </p>
            <p style="font-size: 18px;"><b>Pengembang:</b> Saskia Sabila Khoirunnisa</p>
        </div>
        """, unsafe_allow_html=True)
        
    st.stop() # Berhenti di sini jika belum klik mulai

# ==========================================
# 6. HALAMAN APLIKASI PINDAI
# ==========================================
col_nav1, col_nav2 = st.columns([4, 1])
with col_nav1:
    st.markdown("<h2 style='color: #0ea5e9; margin:0;'>💵 SmartMoney - Pindai</h2>", unsafe_allow_html=True)
with col_nav2:
    st.markdown('<div class="btn-tema">', unsafe_allow_html=True)
    if st.button("⬅️ Kembali ke Beranda"):
        st.session_state.mulai = False
        st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)
st.markdown("---")

if st.button("🔊 DENGARKAN INSTRUKSI PENGGUNAAN", use_container_width=True):
    st.session_state.audio_pembuka = buat_audio("Selamat datang di SmartMoney. Silakan pilih metode foto atau unggah gambar uang. Tekan tombol proses deteksi, dan aplikasi akan membacakan hasilnya untuk Anda.")
    st.rerun()

if st.session_state.audio_pembuka:
    st.audio(st.session_state.audio_pembuka, format="audio/mp3", autoplay=True)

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
            st.markdown('<div class="btn-utama" style="margin-top: 50px;">', unsafe_allow_html=True)
            if st.button("🚀 PROSES DETEKSI"):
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
            st.markdown('</div>', unsafe_allow_html=True)

        # TAMPILAN HASIL
        hasil = st.session_state.hasil_terakhir
        if hasil is not None and hasil["hash"] == current_hash:
            if hasil["confidence"] >= 70:
                nominal = hasil["nominal"]
                st.markdown(f"""
                <div class="result-card">
                    <div class="icon-uang">💵</div>
                    <h3 style="margin-bottom:0;">Nominal Terdeteksi</h3>
                    <p class="nominal-text">Rp {int(nominal):,}</p>
                    <p style="font-size: 18px;">Skor Keyakinan: {hasil['confidence']:.2f}%</p>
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

# Footer
st.markdown("<div class='footer'>© 2026 SmartMoney. Dibuat oleh Saskia Sabila Khoirunnisa.</div>", unsafe_allow_html=True)
