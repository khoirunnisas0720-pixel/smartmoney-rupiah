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
    layout="wide"
)

# ==========================================
# 2. DESAIN CSS (ALa Website Startup)
# ==========================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Poppins', sans-serif; }
.stApp { background-color: #ffffff; color: #1e293b; }
h1, h2, h3 { color: #0f172a !important; font-weight: 700; }

/* Tombol Besar */
.stButton > button {
    background: linear-gradient(90deg, #0ea5e9 0%, #0284c7 100%); 
    color: white; border-radius: 50px; border: none;
    min-height: 60px; font-size: 20px; font-weight: 700; 
    box-shadow: 0 10px 20px rgba(14, 165, 233, 0.3); transition: all 0.3s ease;
    width: 100%;
}
.stButton > button:hover { transform: translateY(-3px); box-shadow: 0 15px 30px rgba(14, 165, 233, 0.5); color: white; }

/* Tombol Sekunder (Lebih Kecil) */
button[kind="secondary"] { min-height: 50px !important; font-size: 16px !important; box-shadow: none !important; background: #f1f5f9 !important; color: #0f172a !important; }
button[kind="secondary"]:hover { background: #e2e8f0 !important; }

/* Kartu Hasil Deteksi */
.result-card { background: #ffffff; padding: 40px 20px; border-radius: 25px; border: 4px solid #0ea5e9; text-align: center; box-shadow: 0 15px 40px rgba(14, 165, 233, 0.2); margin-top: 30px; }
.nominal-text { font-size: 72px; font-weight: 800; color: #0284c7; margin: 10px 0; line-height: 1.1; }
.icon-uang { font-size: 60px; margin-bottom: 10px; }

/* Kartu Metrik */
.metric-card { background: #f8fafc; padding: 25px; border-radius: 15px; border: 2px solid #e2e8f0; text-align: center; }
.metric-label { font-size: 16px; color: #64748b; font-weight: 600; margin-bottom: 10px; }
.metric-value { font-size: 32px; color: #0ea5e9; font-weight: 700; }

/* Desain Halaman Depan */
.hero-title { font-size: 56px; font-weight: 800; color: #0f172a; line-height: 1.1; margin-bottom: 20px; }
.hero-title span { color: #0ea5e9; }
.hero-subtitle { font-size: 20px; color: #475569; margin-bottom: 30px; line-height: 1.6; }
.feature-card { background: #ffffff; padding: 30px; border-radius: 20px; border: 1px solid #e2e8f0; box-shadow: 0 4px 15px rgba(0,0,0,0.03); text-align: center; height: 100%; }
.footer { text-align: center; padding: 40px; color: #94a3b8; border-top: 1px solid #e2e8f0; margin-top: 50px; }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 3. SESSION STATE & DATA
# ==========================================
defaults = {
    "riwayat": [], "total_uang": 0, "audio_hasil": None,
    "hasil_terakhir": None, "hash_gambar_aktif": None, "hash_tercatat": []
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
# 5. NAVIGASI MENU (Sidebar)
# ==========================================
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2489/2489756.png", width=80)
    st.title("SmartMoney")
    menu = st.radio("Navigasi:", ["Beranda", "Fitur", "Mulai Pindai", "Tentang"])
    st.markdown("---")
    st.caption("© 2026 Saskia Sabila")

# ==========================================
# 6. KONTEN HALAMAN
# ==========================================

# --- HALAMAN BERANDA ---
if menu == "Beranda":
    st.markdown("""
    <div style="padding: 40px 20px; background: linear-gradient(135deg, #f0f9ff 0%, #e0f2fe 100%); border-radius: 30px; text-align: center; margin-bottom: 30px;">
        <h1 style="font-size: 50px; margin-bottom: 20px;">Kenali Nominal Uang<br><span style="color: #0ea5e9;">Tanpa Harus Melihat.</span></h1>
        <p style="font-size: 20px; color: #475569; max-width: 800px; margin: 0 auto 30px auto;">
            SmartMoney adalah asisten digital cerdas yang membantu teman tunanetra mengenali nominal uang kertas hanya dengan suara.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        if st.button("🚀 MULAI PINDAI SEKARANG", use_container_width=True):
            st.info("Silakan klik menu **'Mulai Pindai'** di sebelah kiri untuk mulai menggunakan aplikasi.")

# --- HALAMAN FITUR ---
elif menu == "Fitur":
    st.title("Mengapa SmartMoney?")
    st.write("")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("<div class='feature-card'><div style='font-size: 50px;'>⚡</div><h3>Deteksi Cepat</h3><p>Hanya butuh waktu sepersekian detik untuk mengenali nominal uang kertas Anda.</p></div>", unsafe_allow_html=True)
    with col2:
        st.markdown("<div class='feature-card'><div style='font-size: 50px;'>🔊</div><h3>Panduan Suara</h3><p>Hasil deteksi akan langsung dibacakan melalui suara yang jelas dan ramah.</p></div>", unsafe_allow_html=True)
    with col3:
        st.markdown("<div class='feature-card'><div style='font-size: 50px;'>♿</div><h3>Desain Aksesibel</h3><p>Tampilan kontras tinggi dan tombol besar, dirancang khusus untuk tunanetra.</p></div>", unsafe_allow_html=True)

# --- HALAMAN UTAMA (APLIKASI) ---
elif menu == "Mulai Pindai":
    st.title("🔍 Pindai Uang")
    
    # Tombol Instruksi
    if st.button("🔊 Dengarkan Instruksi Penggunaan"):
        audio = buat_audio("Pilih kamera atau unggah gambar uang. Tekan tombol proses deteksi.")
        if audio: st.audio(audio, format="audio/mp3", autoplay=True)
        else: st.warning("Suara gagal dibuat.")

    st.markdown("---")
    sumber = st.radio("Pilih sumber gambar:", ["Kamera Langsung", "Upload dari Galeri"], horizontal=True)

    gambar_input = None
    if sumber == "Kamera Langsung":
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

                    # Audio Autoplay dan Tombol Putar Ulang
                    if st.session_state.audio_hasil:
                        st.audio(st.session_state.audio_hasil, format="audio/mp3", autoplay=True)
                        if st.button("🔊 Putar Ulang Suara"):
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

# --- HALAMAN TENTANG ---
elif menu == "Tentang":
    st.title("Tentang SmartMoney")
    st.write("""
    SmartMoney adalah proyek Tugas Akhir untuk mata kuliah Fisika A. 
    Aplikasi ini dikembangkan untuk membantu teman-teman tunanetra dalam mengenali nominal uang kertas menggunakan teknologi Computer Vision (CNN) dan Text-to-Speech.
    
    **Pengembang:** Saskia Sabila Khoirunnisa
    **Teknologi:** TensorFlow Lite, Streamlit, gTTS
    """)

# Footer
st.markdown("<div class='footer'>© 2026 SmartMoney. Dibuat oleh Saskia Sabila Khoirunnisa (Fisika A).</div>", unsafe_allow_html=True)
