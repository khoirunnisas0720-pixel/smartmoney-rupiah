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
# 2. DESAIN TAMPILAN
# ==========================================
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
    color: #f8fafc;
    font-size: 18px;
}
h1, h2, h3 {
    color: #38bdf8 !important;
}
[data-testid="stSidebar"] {
    background-color: #1e293b !important;
}
.stAlert {
    border-radius: 15px;
    font-size: 18px;
}
.stButton > button {
    background-color: #3b82f6;
    color: white;
    border-radius: 10px;
    border: none;
    min-height: 60px;
    font-size: 20px;
    font-weight: bold;
}
.stButton > button:hover {
    background-color: #2563eb;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# 3. SESSION STATE
# ==========================================
defaults = {
    "mulai": False,
    "riwayat": [],
    "total_uang": 0,
    "audio_hasil": None,
    "hasil_terakhir": None,
    "audio_pembuka": None,
    "hash_gambar_aktif": None,
    "hash_tercatat": []
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# ==========================================
# 4. DATA NOMINAL
# ==========================================
# URUTAN HARUS SAMA DENGAN CLASS INDEX SAAT TRAINING
class_names = [
    '1000', '10000', '100000', '2000', '20000', '5000', '50000', 'indonesian-rupiah-dataset-main'
]

suara_nominal = {
    '1000': 'Seribu rupiah', '2000': 'Dua ribu rupiah', '5000': 'Lima ribu rupiah',
    '10000': 'Sepuluh ribu rupiah', '20000': 'Dua puluh ribu rupiah', 
    '50000': 'Lima puluh ribu rupiah', '100000': 'Seratus ribu rupiah'
}

deskripsi_nominal = {
    '1000': 'Uang kertas pecahan seribu rupiah.', '2000': 'Uang kertas pecahan dua ribu rupiah.',
    '5000': 'Uang kertas pecahan lima ribu rupiah.', '10000': 'Uang kertas pecahan sepuluh ribu rupiah.',
    '20000': 'Uang kertas pecahan dua puluh ribu rupiah.', '50000': 'Uang kertas pecahan lima puluh ribu rupiah.',
    '100000': 'Uang kertas pecahan seratus ribu rupiah.'
}

# ==========================================
# 5. FUNGSI AUDIO
# ==========================================
@st.cache_data(show_spinner=False)
def buat_audio(teks):
    try:
        suara = gTTS(text=teks, lang='id')
        audio = io.BytesIO()
        suara.write_to_fp(audio)
        return audio.getvalue()
    except Exception:
        return None

# ==========================================
# 6. LOAD MODEL TFLITE (DARI GOOGLE DRIVE)
# ==========================================
@st.cache_resource(show_spinner="Sedang mengunduh model AI dari Google Drive...")
def load_model():
    # ID file Google Drive kamu
    file_id = "1Dk5ymbmG-oQSnpVkoBpziM0A0KR3ePWq" 
    
    url = f'https://drive.google.com/uc?id={file_id}'
    output = 'model_uang.tflite'
    
    # Download dari Drive ke server Streamlit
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

    # Pemeriksaan bentuk input
    if len(input_shape) != 4 or input_shape[0] != 1:
        raise ValueError(f"Bentuk input model tidak sesuai: {input_shape}")

    # Pemeriksaan jumlah kelas
    output_shape = output_details['shape']
    if output_shape[-1] != len(class_names):
        raise ValueError("Jumlah output model tidak sama dengan jumlah kelas.")

except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.stop()

# ==========================================
# 7. FUNGSI PREPROCESSING
# ==========================================
def preprocessing_gambar(image):
    tinggi = int(input_shape[1])
    lebar = int(input_shape[2])
    channel = int(input_shape[3])

    if channel not in (1, 3):
        raise ValueError("Model harus menggunakan 1 atau 3 channel.")

    image = image.resize((lebar, tinggi))

    if channel == 1:
        image = image.convert("L")
        img_array = np.array(image, dtype=np.float32)
        img_array = np.expand_dims(img_array, axis=-1)
    else:
        image = image.convert("RGB")
        img_array = np.array(image, dtype=np.float32)

    # Asumsi: model dilatih dengan normalisasi /255
    img_array = img_array / 255.0

    # Penyesuaian tipe data input (Kuantisasi)
    if input_dtype in (np.uint8, np.int8):
        if input_scale <= 0:
            raise ValueError("Skala kuantisasi input tidak valid.")
        img_array = (img_array / input_scale + input_zero_point)
        batas = np.iinfo(input_dtype)
        img_array = np.clip(img_array, batas.min, batas.max).astype(input_dtype)
    else:
        img_array = img_array.astype(input_dtype)

    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# ==========================================
# 8. FUNGSI PREDIKSI
# ==========================================
def prediksi_uang(image):
    img_array = preprocessing_gambar(image)

    interpreter.set_tensor(input_details['index'], img_array)
    interpreter.invoke()
    predictions = interpreter.get_tensor(output_details['index'])

    # Dequantisasi output jika diperlukan
    if output_dtype in (np.uint8, np.int8):
        if output_scale <= 0:
            raise ValueError("Skala kuantisasi output tidak valid.")
        predictions = (predictions.astype(np.float32) - output_zero_point) * output_scale

    predictions = predictions[0]
    indeks = int(np.argmax(predictions))
    nominal = class_names[indeks]
    confidence = float(predictions[indeks] * 100)

    return nominal, confidence

# ==========================================
# 9. HALAMAN PEMBUKA
# ==========================================
if not st.session_state.mulai:
    st.markdown("<h1 style='text-align:center; margin-top:50px;'>♿ Selamat Datang di SmartMoney</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align:center; font-size:20px;'>Aplikasi pendeteksi nominal uang kertas.</p>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button("🔊 MULAI & DENGARKAN INSTRUKSI", use_container_width=True):
            teks = "Selamat datang di SmartMoney. Pilih kamera atau unggah gambar uang. Tekan tombol proses deteksi. Aplikasi akan membacakan perkiraan nominal."
            st.session_state.audio_pembuka = buat_audio(teks)
            st.session_state.mulai = True
            st.rerun()
    st.stop()

# ==========================================
# 10. SIDEBAR
# ==========================================
with st.sidebar:
    st.title("♿ Menu Bantuan")
    if st.button("🔊 Putar Ulang Instruksi", use_container_width=True):
        audio = buat_audio("Pilih kamera atau unggah gambar uang. Tekan tombol proses deteksi.")
        if audio:
            st.audio(audio, format="audio/mp3")
        else:
            st.warning("Suara gagal dibuat. Periksa internet.")

    st.markdown("---")
    st.warning("Disclaimer: Aplikasi ini hanya mengenali perkiraan nominal uang, bukan keaslian uang.")

# ==========================================
# 11. AUDIO PEMBUKA
# ==========================================
if st.session_state.audio_pembuka:
    st.info("Instruksi penggunaan SmartMoney")
    st.audio(st.session_state.audio_pembuka, format="audio/mp3")

# ==========================================
# 12. TAMPILAN UTAMA
# ==========================================
st.title("💵 SmartMoney")
st.write("Kenali nominal uang kertas dengan bantuan AI dan pembacaan suara.")

sumber = st.radio(
    "Pilih sumber gambar:",
    ["Kamera Langsung", "Upload dari Galeri"],
    horizontal=True
)

gambar_input = None
if sumber == "Kamera Langsung":
    gambar_input = st.camera_input("Arahkan kamera ke uang kertas")
else:
    gambar_input = st.file_uploader("Pilih gambar uang kertas", type=["jpg", "jpeg", "png"])

# ==========================================
# 13. PROSES DETEKSI
# ==========================================
if gambar_input is not None:
    try:
        image = Image.open(gambar_input).convert("RGB")
        
        img_bytes = gambar_input.getvalue()
        current_hash = hashlib.md5(img_bytes).hexdigest()

        if st.session_state.hash_gambar_aktif != current_hash:
            st.session_state.hasil_terakhir = None
            st.session_state.audio_hasil = None
            st.session_state.hash_gambar_aktif = current_hash

        col1, col2 = st.columns(2)
        with col1:
            st.image(image, caption="Gambar yang dipindai", use_container_width=True)

        with col2:
            if st.button("🔍 PROSES DETEKSI", use_container_width=True, type="primary"):
                with st.spinner("AI sedang mengenali nominal uang..."):
                    
                    nominal, confidence = prediksi_uang(image)
                    
                    hasil = {
                        "nominal": nominal,
                        "confidence": confidence,
                        "hash": current_hash
                    }
                    st.session_state.hasil_terakhir = hasil
                    st.session_state.audio_hasil = None

                    # Riwayat hanya bertambah sekali untuk setiap gambar yang sama
                    if confidence >= 70:
                        if current_hash not in st.session_state.hash_tercatat:
                            st.session_state.riwayat.append(nominal)
                            st.session_state.total_uang += int(nominal)
                            st.session_state.hash_tercatat.append(current_hash)

                        teks = f"Perkiraan nominal uang adalah {suara_nominal[nominal]}."
                        st.session_state.audio_hasil = buat_audio(teks)
                    else:
                        st.session_state.audio_hasil = buat_audio("Gambar tidak dikenali dengan jelas. Silakan coba foto kembali.")

        # ==================================
        # 14. TAMPILKAN HASIL
        # ==================================
        hasil = st.session_state.hasil_terakhir
        if hasil is not None and hasil["hash"] == current_hash:
            st.markdown("---")
            st.subheader("📊 Hasil Deteksi")
            
            if hasil["confidence"] >= 70:
                nominal = hasil["nominal"]
                st.success(f"✅ Perkiraan nominal: Rp {int(nominal):,}".replace(",", "."))
                st.progress(min(100, max(0, int(hasil["confidence"]))))
                st.caption(f"Skor keyakinan model: {hasil['confidence']:.2f}%")
                st.info(deskripsi_nominal[nominal])
            else:
                st.error(f"Prediksi kurang meyakinkan ({hasil['confidence']:.2f}%). Silakan coba foto kembali.")

            if st.session_state.audio_hasil:
                st.audio(st.session_state.audio_hasil, format="audio/mp3", autoplay=True)
            else:
                st.warning("Audio tidak dapat dibuat. Periksa koneksi internet.")

    except Exception as e:
        st.error(f"Gambar gagal diproses: {e}")

# ==========================================
# 15. RIWAYAT DAN TOTAL UANG
# ==========================================
st.markdown("---")
st.subheader("💰 Ringkasan Pemindaian")

col_total, col_reset = st.columns([3, 1])
with col_total:
    st.metric(label="Total Nominal Dipindai", value=f"Rp {st.session_state.total_uang:,}".replace(",", "."))

with col_reset:
    if st.button("🗑️ Hapus Semua", use_container_width=True):
        st.session_state.riwayat = []
        st.session_state.total_uang = 0
        st.session_state.audio_hasil = None
        st.session_state.hasil_terakhir = None
        st.session_state.hash_gambar_aktif = None
        st.session_state.hash_tercatat = []
        st.rerun()

if st.session_state.riwayat:
    st.write("**Riwayat Pemindaian:**")
    cols = st.columns(4)
    for i, item in enumerate(st.session_state.riwayat):
        with cols[i % 4]:
            st.info(f"Scan ke-{i+1}: Rp {int(item):,}".replace(",", "."))
else:
    st.caption("Belum ada uang yang berhasil dipindai.")
