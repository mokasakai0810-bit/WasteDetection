"""
Flask REST API untuk Klasifikasi Jenis Sampah
Model: MobileNetV2 Transfer Learning
Endpoints:
  - GET /        : Informasi API
  - GET /health  : Health check status model & server
  - POST /predict: Prediksi jenis sampah dari file gambar
"""

import os
import sys
import io
import json
import numpy as np
from PIL import Image

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from gatekeeper import NonWasteGatekeeper

app = Flask(__name__)
# Enable CORS dengan origin fleksibel
CORS(app, resources={r"/*": {"origins": "*"}})

# ─── Konfigurasi ─────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.join(BASE_DIR, 'static')
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
FEEDBACK_FOLDER = os.environ.get('FEEDBACK_DIR', os.path.join(BASE_DIR, 'feedback_data'))
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp', 'bmp'}
MAX_FILE_SIZE = 5 * 1024 * 1024  # 5 MB
IMG_SIZE = 224

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(FEEDBACK_FOLDER, exist_ok=True)

# Urutan prioritas path model
NEW_MODEL_PATH = os.path.join(BASE_DIR, 'models', 'waste_classifier.keras')
NEW_LABELS_PATH = os.path.join(BASE_DIR, 'models', 'class_names.json')
LEGACY_MODEL_PATH = os.path.join(BASE_DIR, 'model', 'waste_detection_model.h5')
LEGACY_LABELS_PATH = os.path.join(BASE_DIR, 'model', 'class_labels.json')

model = None
model_type = "none"  # "mobilenetv2_keras" atau "teachable_machine_h5"
class_labels = {
    "0": "cardboard",
    "1": "glass",
    "2": "metal",
    "3": "organic",
    "4": "paper",
    "5": "plastic"
}

def load_system_model():
    """Memuat model terbaik yang tersedia (prioritas MobileNetV2 .keras)."""
    global model, model_type, class_labels

    # 1. Coba muat model MobileNetV2 hasil training
    if os.path.exists(NEW_MODEL_PATH):
        try:
            print(f"🔄 Memuat model MobileNetV2: {NEW_MODEL_PATH}...")
            model = keras.models.load_model(NEW_MODEL_PATH)
            model_type = "mobilenetv2_keras"
            print("✅ Model MobileNetV2 .keras berhasil dimuat!")

            if os.path.exists(NEW_LABELS_PATH):
                with open(NEW_LABELS_PATH, 'r', encoding='utf-8') as f:
                    raw_labels = json.load(f)
                    if isinstance(raw_labels, list):
                        class_labels = {str(i): name for i, name in enumerate(raw_labels)}
                    elif isinstance(raw_labels, dict):
                        class_labels = raw_labels
            print(f"✅ Label kelas terdaftar: {list(class_labels.values())}")
            return
        except Exception as e:
            print(f"⚠️  Gagal memuat MobileNetV2 .keras: {e}")

    # 2. Fallback ke legacy model jika ada
    if os.path.exists(LEGACY_MODEL_PATH):
        try:
            print(f"🔄 Memuat legacy model: {LEGACY_MODEL_PATH}...")
            model = keras.models.load_model(LEGACY_MODEL_PATH, compile=False)
            model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
            model_type = "teachable_machine_h5"
            print("✅ Legacy model berhasil dimuat!")

            if os.path.exists(LEGACY_LABELS_PATH):
                with open(LEGACY_LABELS_PATH, 'r', encoding='utf-8') as f:
                    class_labels = json.load(f)
            return
        except Exception as e:
            print(f"⚠️  Gagal memuat legacy model: {e}")

    print("⚠️  Peringatan: Belum ada file model yang berhasil dimuat.")
    model = None
    model_type = "none"

# Load model saat inisialisasi modul
load_system_model()

# Load Two-Stage Non-Waste & Living Being Gatekeeper (Stage 1 + OOD Entropy Guard)
gatekeeper = NonWasteGatekeeper()

def allowed_file(filename):
    """Validasi ekstensi file yang diizinkan."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(image_bytes):
    """
    Standardisasi & preprocessing citra.
    - Cek apakah model memiliki internal Rescaling layer (misal dari Colab notebook).
    - Jika model sudah memiliki layer Rescaling(2.0, -1.0), input harus [0, 1] agar tidak ter-double-scaling ke [-3, 1].
    - Jika tidak ada internal Rescaling layer, gunakan preprocess_input bawaan MobileNetV2 [-1, 1].
    """
    img = Image.open(io.BytesIO(image_bytes))
    if img.mode != 'RGB':
        img = img.convert('RGB')
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img, dtype=np.float32)

    has_internal_rescaling = False
    if model is not None:
        try:
            if hasattr(model, 'layers') and len(model.layers) > 0:
                first_layer = model.layers[0]
                if isinstance(first_layer, keras.layers.Rescaling):
                    has_internal_rescaling = True
        except Exception:
            pass

    if has_internal_rescaling:
        # Model dari Colab memiliki Rescaling(2.0, -1.0) di layer 1, sehingga membutuhkan input [0, 1]
        img_array = img_array / 255.0
    elif model_type == "mobilenetv2_keras":
        # Model tanpa internal Rescaling membutuhkan [-1, 1]
        img_array = preprocess_input(img_array)
    else:
        # Preprocessing standard 0-1
        img_array = img_array / 255.0

    img_batch = np.expand_dims(img_array, axis=0)
    return img_batch

@app.route('/')
@app.route('/app')
def home():
    """Sajikan antarmuka web utama (live-hosted agar Android & Web selalu otomatis update)."""
    if os.path.exists(os.path.join(FRONTEND_DIR, 'index.html')):
        resp = send_from_directory(FRONTEND_DIR, 'index.html')
        resp.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
        return resp
    return api_info()

@app.route('/style_dark.css')
@app.route('/script.js')
def serve_frontend_assets():
    """Sajikan file CSS & JS frontend."""
    filename = request.path.lstrip('/')
    resp = send_from_directory(FRONTEND_DIR, filename)
    resp.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    return resp

@app.route('/api')
def api_info():
    """Informasi endpoint API."""
    return jsonify({
        'status': 'success',
        'success': True,
        'message': 'Waste Detection MobileNetV2 API is active!',
        'version': '2.1.0',
        'model_loaded': model is not None,
        'model_type': model_type,
        'classes': list(class_labels.values()),
        'endpoints': {
            '/': 'GET - Web App UI',
            '/api': 'GET - API info',
            '/health': 'GET - Health check',
            '/predict': 'POST - Classify waste image',
            '/feedback': 'POST - Save user feedback & manual correction'
        }
    })

@app.route('/health')
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'success': True,
        'model_status': 'loaded' if model is not None else 'not loaded',
        'model_type': model_type,
        'gatekeeper_active': bool(gatekeeper and gatekeeper.ready),
        'num_classes': len(class_labels),
        'classes': list(class_labels.values())
    })

@app.route('/predict', methods=['POST'])
def predict():
    """
    Endpoint utama prediksi jenis sampah.
    Menerima multipart/form-data dengan field 'image'.
    """
    # Jika model belum dimuat, coba muat ulang sekali lagi (misal baru selesai training)
    global model
    if model is None:
        load_system_model()

    if model is None:
        return jsonify({
            'status': 'error',
            'success': False,
            'message': 'Model klasifikasi belum tersedia. Jalankan proses training terlebih dahulu.'
        }), 503

    if 'image' not in request.files:
        return jsonify({
            'status': 'error',
            'success': False,
            'message': 'Field gambar (image) tidak ditemukan dalam request.'
        }), 400

    file = request.files['image']

    if file.filename == '':
        return jsonify({
            'status': 'error',
            'success': False,
            'message': 'Tidak ada file yang dipilih.'
        }), 400

    if not allowed_file(file.filename):
        return jsonify({
            'status': 'error',
            'success': False,
            'message': f'Format file tidak valid. Format yang didukung: {", ".join(sorted(ALLOWED_EXTENSIONS))}'
        }), 400

    try:
        image_bytes = file.read()

        if len(image_bytes) == 0:
            return jsonify({
                'status': 'error',
                'success': False,
                'message': 'File gambar kosong (0 bytes).'
            }), 400

        if len(image_bytes) > MAX_FILE_SIZE:
            return jsonify({
                'status': 'error',
                'success': False,
                'message': 'Ukuran file melebihi batas maksimal 5 MB.'
            }), 400

        # Cek apakah pengguna memaksa analisis sampah (tombol Override di UI)
        force_waste = request.form.get('force_waste', 'false').strip().lower() == 'true'

        # ── STAGE 1: Two-Stage Non-Waste & Makhluk Hidup Gatekeeper ──────────
        if not force_waste and gatekeeper and gatekeeper.ready:
            gk_stage1 = gatekeeper.check_stage1(image_bytes)
            if not gk_stage1.get('is_waste', True):
                return jsonify({
                    'success': True,
                    'status': 'success',
                    'is_waste': False,
                    'forced': False,
                    'gatekeeper': gk_stage1,
                    'predicted_class': 'non_waste',
                    'confidence': round(gk_stage1.get('confidence', 0.0) / 100.0, 4),
                    'prediction': {
                        'class': 'non_waste',
                        'confidence': gk_stage1.get('confidence', 0.0)
                    },
                    'all_predictions': {},
                    'model_info': {
                        'architecture': 'Two-Stage Gatekeeper + MobileNetV2',
                        'type': model_type
                    }
                }), 200

        # ── STAGE 2: Klasifikasi 6 Kategori Sampah (MobileNetV2) ─────────────
        # Preprocessing citra
        processed_batch = preprocess_image(image_bytes)

        # Inferensi model
        preds = model.predict(processed_batch, verbose=0)[0]

        # Temukan probabilitas tertinggi
        top_idx = int(np.argmax(preds))
        confidence = float(preds[top_idx])
        predicted_class = class_labels.get(str(top_idx), f"class_{top_idx}")

        # Format probabilitas seluruh kelas (skala 0.0 - 1.0)
        probabilities_0_1 = {}
        # Format probabilitas persen (0 - 100%) untuk frontend UI
        probabilities_percent = {}

        for i, p in enumerate(preds):
            c_name = class_labels.get(str(i), f"class_{i}")
            p_val = float(p)
            probabilities_0_1[c_name] = round(p_val, 4)
            probabilities_percent[c_name] = round(p_val * 100, 2)

        # Urutkan probabilitas persen dari tertinggi ke terendah
        sorted_percent = dict(sorted(probabilities_percent.items(), key=lambda x: x[1], reverse=True))

        # ── STAGE 2 OOD Guard: Confidence & Shannon Entropy Thresholding ─────
        ood_check = gatekeeper.check_stage2_ood(preds) if gatekeeper else {'is_waste': True, 'entropy': 0.0}
        if not force_waste and not ood_check.get('is_waste', True):
            return jsonify({
                'success': True,
                'status': 'success',
                'is_waste': False,
                'forced': False,
                'gatekeeper': ood_check,
                'predicted_class': 'non_waste',
                'confidence': round(confidence, 4),
                'prediction': {
                    'class': 'non_waste',
                    'confidence': round(confidence * 100, 2)
                },
                'all_predictions': sorted_percent,
                'model_info': {
                    'architecture': 'Two-Stage Gatekeeper + MobileNetV2',
                    'type': model_type
                }
            }), 200

        # ── Fitur 1: Analisis Ambiguitas & Top-2 Prediction ──────────────────
        sorted_items = list(sorted_percent.items())
        rank1_class, rank1_conf = sorted_items[0]
        rank2_class, rank2_conf = sorted_items[1] if len(sorted_items) > 1 else (None, 0.0)
        margin = round(rank1_conf - rank2_conf, 2)

        # Ambigu jika rank 1 < 70% atau selisih rank1 vs rank2 < 30%
        is_ambiguous = bool((rank1_conf < 70.0) or (margin < 30.0))

        ambiguity_info = {
            'is_ambiguous': is_ambiguous,
            'margin': margin,
            'primary_class': rank1_class,
            'primary_confidence': rank1_conf,
            'secondary_class': rank2_class,
            'secondary_confidence': rank2_conf,
            'reason': (
                f"Model mendeteksi kemiripan kuat antara '{rank1_class}' ({rank1_conf}%) dan '{rank2_class}' ({rank2_conf}%)."
                if is_ambiguous else "Prediksi dominan dan meyakinkan."
            )
        }

        # Response gabungan: memenuhi format spesifikasi Bagian 14 + kompatibilitas UI frontend
        response_payload = {
            'success': True,
            'status': 'success',
            'is_waste': True,
            'forced': force_waste,
            'gatekeeper': {
                'is_waste': True,
                'entropy': ood_check.get('entropy', 0.0),
                'stage': 'forced_override' if force_waste else 'passed'
            },
            'predicted_class': predicted_class,
            'confidence': round(confidence, 4),
            'probabilities': probabilities_0_1,
            # Struktur kompatibilitas frontend:
            'prediction': {
                'class': predicted_class,
                'confidence': round(confidence * 100, 2)
            },
            'all_predictions': sorted_percent,
            'ambiguity': ambiguity_info,
            'model_info': {
                'architecture': 'Two-Stage Gatekeeper + MobileNetV2',
                'type': model_type
            }
        }

        return jsonify(response_payload), 200

    except Exception as e:
        return jsonify({
            'status': 'error',
            'success': False,
            'message': f'Gagal memproses gambar: {str(e)}'
        }), 500

@app.route('/feedback', methods=['POST'])
def save_feedback():
    """
    Fitur 2: Human-in-the-Loop Active Learning Feedback.
    Menyimpan koreksi pengguna untuk continuous retraining.
    """
    try:
        if 'image' not in request.files:
            return jsonify({'success': False, 'message': 'Field gambar (image) tidak ditemukan.'}), 400

        file = request.files['image']
        if file.filename == '':
            return jsonify({'success': False, 'message': 'Nama file kosong.'}), 400

        corrected_class = request.form.get('corrected_class', '').strip().lower()
        predicted_class = request.form.get('predicted_class', '').strip().lower()
        confidence = request.form.get('confidence', '0')

        if not corrected_class:
            return jsonify({'success': False, 'message': 'Kategori koreksi (corrected_class) harus disertakan.'}), 400

        # Buat folder per kategori koreksi di dalam feedback_data/
        target_dir = os.path.join(FEEDBACK_FOLDER, corrected_class)
        os.makedirs(target_dir, exist_ok=True)

        # Generate filename unik dengan timestamp
        import time, uuid, csv
        timestamp = time.strftime('%Y%m%d_%H%M%S')
        orig_ext = os.path.splitext(secure_filename(file.filename))[1].lower()
        if orig_ext not in ALLOWED_EXTENSIONS:
            orig_ext = '.jpg'
        saved_filename = f"{corrected_class}_{timestamp}_{uuid.uuid4().hex[:6]}{orig_ext}"
        saved_path = os.path.join(target_dir, saved_filename)

        file.save(saved_path)

        # Catat ke feedback_log.csv
        log_csv = os.path.join(FEEDBACK_FOLDER, 'feedback_log.csv')
        log_exists = os.path.exists(log_csv)
        with open(log_csv, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            if not log_exists:
                writer.writerow(['timestamp', 'filename', 'predicted_class', 'confidence', 'corrected_class', 'saved_path'])
            writer.writerow([timestamp, saved_filename, predicted_class, confidence, corrected_class, saved_path])

        print(f"📥 Feedback dicatat: {predicted_class} ➔ {corrected_class} ({saved_filename})")

        return jsonify({
            'success': True,
            'status': 'success',
            'message': f"Koreksi berhasil disimpan ke kategori '{corrected_class}'. Terima kasih!",
            'saved_filename': saved_filename,
            'corrected_class': corrected_class
        }), 200

    except Exception as e:
        return jsonify({
            'success': False,
            'status': 'error',
            'message': f'Gagal menyimpan feedback: {str(e)}'
        }), 500

@app.errorhandler(413)
def request_entity_too_large(error):
    return jsonify({
        'status': 'error',
        'success': False,
        'message': 'Ukuran payload terlalu besar (maksimal 5 MB).'
    }), 413

@app.errorhandler(404)
def not_found(error):
    return jsonify({
        'status': 'error',
        'success': False,
        'message': 'Endpoint tidak ditemukan.'
    }), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({
        'status': 'error',
        'success': False,
        'message': 'Terjadi kesalahan internal server.'
    }), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print(f"🚀 Menjalankan Waste Classification API di port {port}...")
    app.run(host='0.0.0.0', port=port, debug=False)
