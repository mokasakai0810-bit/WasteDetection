"""
gatekeeper.py
─────────────
Modul Out-of-Distribution (OOD) & Non-Waste Gatekeeper (Two-Stage Pipeline).

Berfungsi sebagai "Penjaga Gerbang" (Stage 1) sebelum citra diklasifikasikan
oleh model MobileNetV2 6-kategori sampah (Stage 2), sehingga gambar berupa:
  1. Manusia / Wajah (OpenCV Haar Cascade + ImageNet Human Classes)
  2. Hewan / Makhluk Hidup (398 kelas hewan ImageNet: kucing, anjing, burung, dll.)
  3. Kendaraan, Elektronik, Furnitur, Bangunan & Pemandangan Alam
  4. Gambar tidak dikenali / blur / kosong (Stage 2 Confidence & Shannon Entropy Guard)

dapat ditolak secara cerdas tanpa perlu melatih ulang model klasifikasi sampah.
"""

import os
import io
import json
import math
import numpy as np
from PIL import Image

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

try:
    import mediapipe as mp
    HAS_MEDIAPIPE = True
except ImportError:
    HAS_MEDIAPIPE = False

from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
GATEKEEPER_DIR = os.path.join(BASE_DIR, 'models', 'gatekeeper')
WEIGHTS_PATH = os.path.join(GATEKEEPER_DIR, 'mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_224.h5')
CLASS_INDEX_PATH = os.path.join(GATEKEEPER_DIR, 'imagenet_class_index.json')

# ─── Daftar Eksak Indeks Kelas ImageNet (ILSVRC2012, 0..999) ─────────────────
# Kelas hewan darat, peliharaan & burung yang umum ditemui (menghindari hewan laut/kamuflase seperti
# electric_ray, conch, grey_whale, fiddler_crab, walking_stick yang secara visual mirip daun kering/botol)
ANIMAL_IDS = (
    set(range(7, 25))      # Unggas & burung (ayam, elang, burung hantu, dll.)
    | set(range(80, 101))  # Burung peliharaan & liar (beo, merak, bebek, angsa, penguin, dll.)
    | set(range(127, 147)) # Burung air & bangau (flamingo, bangau, pelikan, albatros)
    | set(range(151, 298)) # Seluruh ras anjing (151-268), rubah/serigala, kucing & kucing besar (281-293), beruang/panda
    | set(range(330, 389)) # Kelinci, hamster, tupai, kuda, sapi, kambing, babi, monyet/primata, gajah, panda
)

# Kelas manusia langsung (ballplayer, groom, scuba_diver)
HUMAN_DIRECT_IDS = {981, 982, 983}

# Kelas potret / pakaian yang sangat identik dengan foto manusia/selfie
HUMAN_ATTIRE_IDS = {
    399,  # abaya
    400,  # academic_gown
    423,  # barber_chair
    433,  # bathing_cap
    445,  # bikini
    457,  # bow_tie
    474,  # cardigan
    515,  # cowboy_hat
    518,  # crash_helmet
    560,  # football_helmet
    568,  # fur_coat
    578,  # gown
    608,  # jean
    610,  # jersey
    614,  # kimono
    617,  # lab_coat
    638,  # maillot
    639,  # maillot (tank suit)
    652,  # military_uniform
    655,  # miniskirt
    697,  # pajama
    775,  # sarong
    793,  # shower_cap
    796,  # ski_mask
    823,  # stethoscope
    834,  # suit
    836,  # sunglass
    837,  # sunglasses
    841,  # sweatshirt
    869,  # trench_coat
    903,  # wig
}

# Kendaraan & transportasi
VEHICLE_IDS = {
    403, 404, 405, 407, 436, 444, 466, 468, 475, 479,
    510, 511, 554, 555, 561, 565, 569, 573, 575, 581,
    586, 603, 609, 625, 627, 654, 656, 661, 665, 670,
    671, 675, 705, 717, 734, 751, 757, 779, 803, 814,
    817, 829, 847, 864, 866, 867, 871, 874, 895, 914
}

# Perangkat elektronik & gadget
ELECTRONICS_IDS = {
    482,  # cassette_player
    485,  # CD_player
    487,  # cellular_telephone
    508,  # computer_keyboard
    527,  # desktop_computer
    528,  # dial_telephone
    530,  # digital_clock
    531,  # digital_watch
    590,  # hand-held_computer
    605,  # iPod
    620,  # laptop
    650,  # microphone
    664,  # monitor
    673,  # mouse
    681,  # notebook (laptop)
    707,  # pay-phone
    732,  # Polaroid_camera
    742,  # printer
    759,  # reflex_camera
    761,  # remote_control
    782,  # screen
    848,  # tape_player
    851,  # television
    878,  # typewriter_keyboard
    892,  # wall_clock
}

# Furnitur besar, bangunan & pemandangan alam
FURNITURE_BUILDING_LANDSCAPE_IDS = {
    425, 453, 483, 495, 497, 526, 532, 559, 564, 663,
    668, 698, 727, 736, 765, 821, 831, 839, 894, 900,
    970, 972, 973, 974, 975, 976, 977, 978, 979, 980
}

# Media cetak / kemasan yang kadang bergambar wajah (misal cover majalah / koran)
PRINTED_MEDIA_IDS = {
    446,  # binder
    478,  # carton
    517,  # crate
    549,  # envelope
    692,  # packet
    700,  # paper_towel
    917,  # comic_book
    921,  # book_jacket
    922,  # menu
    999,  # toilet_tissue
}

# Label ImageNet yang memang merupakan objek sampah/organik (TIDAK BOLEH ditolak)
WASTE_SAFE_IDS = (
    set(range(924, 970))   # Buah, sayur, makanan (organic)
    | set(range(984, 1000))  # Bunga, jamur, tanaman, tisu (organic/paper)
    | PRINTED_MEDIA_IDS
    | {
        412,  # ashcan / trash bin
        427,  # barrel
        438,  # beaker
        440,  # beer_bottle
        441,  # beer_glass
        455,  # bottlecap
        463,  # bucket
        504,  # coffee_mug
        572,  # goblet
        647,  # measuring_cup
        653,  # milk_can
        720,  # pill_bottle
        725,  # pitcher
        728,  # plastic_bag
        737,  # pop_bottle
        738,  # pot
        790,  # shopping_basket
        804,  # soap_dispenser
        838,  # sunscreen
        849,  # teapot
        883,  # vase
        898,  # water_bottle
        899,  # water_jug
        907,  # wine_bottle
        968,  # cup
    }
)

# Terjemahan label ramah untuk tampilan UI
FRIENDLY_LABELS_ID = {
    'tabby': 'Kucing', 'tiger_cat': 'Kucing', 'persian_cat': 'Kucing Persia',
    'siamese_cat': 'Kucing Siam', 'egyptian_cat': 'Kucing',
    'golden_retriever': 'Anjing', 'labrador_retriever': 'Anjing', 'beagle': 'Anjing',
    'german_shepherd': 'Anjing', 'pomeranian': 'Anjing', 'chihuahua': 'Anjing',
    'pug': 'Anjing', 'siberian_husky': 'Anjing Husky', 'french_bulldog': 'Anjing',
    'groom': 'Manusia', 'ballplayer': 'Manusia', 'scuba_diver': 'Manusia',
    'suit': 'Manusia (Jas/Pakaian)', 'jersey': 'Manusia (Pakaian)', 'sweatshirt': 'Manusia (Pakaian)',
    'sunglasses': 'Manusia (Kacamata)', 'sunglass': 'Manusia (Kacamata)', 'wig': 'Manusia',
    'laptop': 'Laptop', 'notebook': 'Laptop', 'desktop_computer': 'Komputer Desktop',
    'cellular_telephone': 'Handphone / Smartphone', 'monitor': 'Monitor', 'screen': 'Layar Elektronik',
    'computer_keyboard': 'Keyboard', 'mouse': 'Mouse Komputer', 'television': 'Televisi',
    'sports_car': 'Mobil', 'convertible': 'Mobil', 'minivan': 'Mobil', 'jeep': 'Mobil',
    'cab': 'Mobil / Taksi', 'pickup': 'Mobil Pickup', 'passenger_car': 'Kendaraan',
    'motor_scooter': 'Sepeda Motor', 'moped': 'Sepeda Motor', 'mountain_bike': 'Sepeda',
    'school_bus': 'Bus', 'airliner': 'Pesawat', 'studio_couch': 'Sofa / Furnitur',
    'desk': 'Meja', 'dining_table': 'Meja Makan', 'church': 'Bangunan', 'mosque': 'Bangunan',
    'castle': 'Bangunan', 'palace': 'Bangunan', 'seashore': 'Pantai / Pemandangan',
    'lakeside': 'Danau / Pemandangan', 'alp': 'Pegunungan / Pemandangan', 'valley': 'Pemandangan Alam',
}


class NonWasteGatekeeper:
    """Two-Stage Pre-Filter & Out-of-Distribution (OOD) Guard."""

    def __init__(self):
        self.imagenet_model = None
        self.class_index = {}
        self.face_cascades = []
        self.mp_face = None
        self.mp_hands = None
        self.ready = False
        self._load_resources()

    def _load_resources(self):
        # 1. Muat MediaPipe Face & Hands (sangat akurat untuk wajah & tangan/jari, termasuk siluet)
        if HAS_MEDIAPIPE:
            try:
                self.mp_face = mp.solutions.face_detection.FaceDetection(
                    model_selection=1,
                    min_detection_confidence=0.60
                )
                self.mp_hands = mp.solutions.hands.Hands(
                    static_image_mode=True,
                    max_num_hands=2,
                    min_detection_confidence=0.55
                )
                print("✅ Gatekeeper MediaPipe Face & Hand Detector aktif!")
            except Exception as e:
                print(f"⚠️  MediaPipe gagal dimuat: {e}")

        # 2. Muat OpenCV Haar Cascades sebagai backup detektor wajah
        if HAS_CV2:
            cascade_dir = cv2.data.haarcascades
            for fname in ['haarcascade_frontalface_default.xml', 'haarcascade_frontalface_alt2.xml']:
                cpath = os.path.join(cascade_dir, fname)
                if os.path.exists(cpath):
                    clf = cv2.CascadeClassifier(cpath)
                    if not clf.empty():
                        self.face_cascades.append(clf)
            print(f"✅ Gatekeeper OpenCV Face Detector aktif ({len(self.face_cascades)} Haar Cascade).")
        else:
            print("⚠️  OpenCV tidak ditemukan; deteksi wajah mengandalkan MediaPipe/ImageNet.")

        # 3. Muat kamus 1.000 kelas ImageNet (offline dari folder proyek)
        if os.path.exists(CLASS_INDEX_PATH):
            with open(CLASS_INDEX_PATH, 'r', encoding='utf-8') as f:
                self.class_index = json.load(f)

        # 4. Muat MobileNetV2 ImageNet (include_top=True) secara offline
        try:
            if os.path.exists(WEIGHTS_PATH):
                self.imagenet_model = MobileNetV2(weights=WEIGHTS_PATH, include_top=True)
            else:
                self.imagenet_model = MobileNetV2(weights='imagenet', include_top=True)
            self.ready = True
            print("✅ Gatekeeper ImageNet MobileNetV2 (1.000 kelas) berhasil dimuat!")
        except Exception as e:
            print(f"⚠️  Gatekeeper ImageNet gagal dimuat: {e}")
            self.imagenet_model = None
            self.ready = (self.mp_face is not None) or (self.mp_hands is not None) or (len(self.face_cascades) > 0)

    def _format_label(self, raw_label: str, category: str) -> str:
        low = raw_label.lower()
        if low in FRIENDLY_LABELS_ID:
            return FRIENDLY_LABELS_ID[low]
        pretty = raw_label.replace('_', ' ').title()
        if category == 'animal':
            return f"Hewan ({pretty})"
        return pretty

    def _detect_human_face(self, pil_img: Image.Image):
        """Deteksi wajah manusia menggunakan MediaPipe BlazeFace + fallback OpenCV Haar Cascade."""
        # Prioritas 1: MediaPipe Face Detection (akurat di berbagai sudut & pencahayaan)
        if self.mp_face is not None:
            w, h = pil_img.size
            scale = min(640.0 / max(w, h, 1), 1.0)
            resized = pil_img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.BILINEAR)
            res = self.mp_face.process(np.array(resized))
            if res.detections:
                best_area = 0.0
                best_score = 0.0
                for det in res.detections:
                    score = float(det.score[0]) if det.score else 0.0
                    bb = det.location_data.relative_bounding_box
                    area = max(0.0, float(bb.width) * float(bb.height))
                    if score >= 0.65 and area >= 0.025:
                        best_area = max(best_area, area)
                        best_score = max(best_score, score)
                if best_score > 0:
                    return True, round(best_area * 100, 2), len(res.detections), round(best_score * 100, 2)

        # Fallback: OpenCV Haar Cascade
        if not HAS_CV2 or not self.face_cascades:
            return False, 0.0, 0, 0.0

        w, h = pil_img.size
        scale = min(600.0 / max(w, h, 1), 1.0)
        new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
        resized = pil_img.resize((new_w, new_h), Image.Resampling.BILINEAR)

        gray = cv2.cvtColor(np.array(resized), cv2.COLOR_RGB2GRAY)
        gray = cv2.equalizeHist(gray)

        img_area = float(new_w * new_h)
        min_dim = max(36, int(min(new_w, new_h) * 0.10))

        best_area_ratio = 0.0
        max_faces = 0
        hits = 0

        for clf in self.face_cascades:
            faces = clf.detectMultiScale(
                gray,
                scaleFactor=1.12,
                minNeighbors=6,
                minSize=(min_dim, min_dim)
            )
            if len(faces) > 0:
                hits += 1
                max_faces = max(max_faces, len(faces))
                for (_, _, fw, fh) in faces:
                    ratio = (fw * fh) / img_area
                    if ratio > best_area_ratio:
                        best_area_ratio = ratio

        is_face = (hits >= 2 and best_area_ratio >= 0.025) or (hits >= 1 and best_area_ratio >= 0.06)
        conf = min(99.0, round(max(78.0, 70.0 + best_area_ratio * 120.0), 2)) if is_face else 0.0
        return is_face, round(best_area_ratio * 100, 2), max_faces, conf

    def _detect_human_hand(self, pil_img: Image.Image):
        """Deteksi tangan / jari manusia menggunakan Google MediaPipe Hands (21 landmarks)."""
        if self.mp_hands is None:
            return False, 0.0, 0, 0.0

        w, h = pil_img.size
        scale = min(640.0 / max(w, h, 1), 1.0)
        resized = pil_img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.BILINEAR)
        res = self.mp_hands.process(np.array(resized))

        if not res.multi_hand_landmarks:
            return False, 0.0, 0, 0.0

        best_area = 0.0
        best_score = 0.0
        count = len(res.multi_hand_landmarks)

        for i, lm in enumerate(res.multi_hand_landmarks):
            xs = [p.x for p in lm.landmark]
            ys = [p.y for p in lm.landmark]
            area = max(0.0, (max(xs) - min(xs)) * (max(ys) - min(ys)))
            score = 0.80
            if res.multi_handedness and i < len(res.multi_handedness):
                score = float(res.multi_handedness[i].classification[0].score)
            if area > best_area:
                best_area = area
                best_score = score

        # Tangan dianggap dominan jika skor >= 0.60 dan luas bounding box >= 8% dari gambar
        is_hand = (best_score >= 0.60 and best_area >= 0.08)
        return is_hand, round(best_area * 100, 2), count, round(best_score * 100, 2)

    def _predict_imagenet(self, pil_img: Image.Image):
        """Inferensi MobileNetV2 ImageNet 1.000 kelas."""
        if self.imagenet_model is None or not self.class_index:
            return []

        img_224 = pil_img.resize((224, 224), Image.Resampling.BILINEAR)
        arr = np.array(img_224, dtype=np.float32)
        arr = preprocess_input(arr)
        batch = np.expand_dims(arr, axis=0)

        preds = self.imagenet_model.predict(batch, verbose=0)[0]
        top_indices = np.argsort(preds)[::-1][:5]
        results = []
        for idx in top_indices:
            idx_int = int(idx)
            entry = self.class_index.get(str(idx_int), ["unknown", f"class_{idx_int}"])
            results.append({
                'idx': idx_int,
                'label': entry[1],
                'prob': float(preds[idx_int])
            })
        return results

    def check_stage1(self, image_bytes: bytes) -> dict:
        """
        Stage 1 Pre-Filter: Memeriksa apakah gambar adalah manusia, hewan/makhluk hidup,
        atau benda besar non-sampah sebelum masuk ke model 6-kelas sampah.
        """
        img = Image.open(io.BytesIO(image_bytes)).convert('RGB')

        # Cek gambar kosong / polos / lensa kamera tertutup (standar deviasi piksel sangat rendah)
        if float(np.asarray(img, dtype=np.float32).std()) < 10.0:
            return {
                'is_waste': False,
                'category': 'unknown',
                'icon': '❓',
                'title': 'GAMBAR KOSONG / TIDAK TERDETEKSI',
                'detected_object': 'Latar Polos / Kamera Tertutup',
                'confidence': 95.0,
                'reason': (
                    'Gambar terlihat polos atau tidak memiliki objek yang jelas (kontras sangat rendah). '
                    'Pastikan lensa kamera tidak tertutup dan objek sampah terlihat dengan pencahayaan yang cukup.'
                ),
                'tip': 'Arahkan kamera langsung ke objek sampah dengan jarak dan pencahayaan yang baik.',
                'stage': 'stage1_blank_check'
            }

        top5 = self._predict_imagenet(img)
        has_face, face_area_pct, face_count, face_conf = self._detect_human_face(img)
        has_hand, hand_area_pct, hand_count, hand_conf = self._detect_human_hand(img)

        top1 = top5[0] if top5 else None

        # Cek apakah ImageNet mendeteksi media cetak (majalah/koran) yang kebetulan ada foto wajah kecil
        is_printed_media = (
            top1 is not None
            and top1['idx'] in PRINTED_MEDIA_IDS
            and top1['prob'] >= 0.25
        )
        # Cek apakah ImageNet jelas mendeteksi objek sampah/organik (misal tangan sedang memegang botol/wortel/kresek)
        is_holding_waste = (
            top1 is not None
            and top1['idx'] in WASTE_SAFE_IDS
            and top1['prob'] >= 0.30
        )

        # ── 1. Cek Hewan / Makhluk Hidup Lebih Dulu (Agar wajah kucing/anjing tidak dikira wajah manusia!) ──
        if top5:
            animal_sum = sum(x['prob'] for x in top5 if x['idx'] in ANIMAL_IDS)
            if (top1['idx'] in ANIMAL_IDS and top1['prob'] >= 0.30) or animal_sum >= 0.50:
                best_animal = next((x for x in top5 if x['idx'] in ANIMAL_IDS), top1)
                obj_name = self._format_label(best_animal['label'], 'animal')
                conf_pct = round(max(best_animal['prob'], animal_sum) * 100, 2)
                return {
                    'is_waste': False,
                    'category': 'animal',
                    'icon': '🐾',
                    'title': 'BUKAN SAMPAH (MAKHLUK HIDUP)',
                    'detected_object': obj_name,
                    'confidence': min(99.9, conf_pct),
                    'reason': (
                        f'Gatekeeper AI mendeteksi objek berupa makhluk hidup/hewan ({obj_name}). '
                        'Objek makhluk hidup tidak termasuk dalam kategori sampah.'
                    ),
                    'tip': 'Mohon unggah atau potret objek sampah (kardus, kaca, logam, organik/daun/sisa makanan, kertas, atau plastik).',
                    'stage': 'stage1_imagenet_animal'
                }

        # ── 2. Cek Manusia / Wajah (MediaPipe BlazeFace + OpenCV) ────────────
        if has_face and not (is_printed_media and face_area_pct < 20.0):
            return {
                'is_waste': False,
                'category': 'human',
                'icon': '🧑',
                'title': 'BUKAN SAMPAH (MANUSIA)',
                'detected_object': f'Wajah / Manusia ({face_count} wajah terdeteksi)',
                'confidence': face_conf,
                'reason': (
                    'Sistem mendeteksi wajah manusia pada gambar. '
                    'Aplikasi ini dirancang khusus untuk mengklasifikasikan 6 jenis sampah '
                    '(Cardboard, Glass, Metal, Organic, Paper, Plastic), bukan manusia atau makhluk hidup.'
                ),
                'tip': 'Arahkan kamera atau unggah foto objek sampah secara langsung. Jika Anda memegang sampah dan wajah ikut terlihat, klik tombol "Tetap Analisis Sebagai Sampah" di bawah.',
                'stage': 'stage1_face_detector'
            }

        # ── 2B. Cek Tangan / Jari Manusia (MediaPipe Hands) ──────────────────
        # Hanya tolak jika tangan dominan dan BUKAN sedang memegang objek sampah yang jelas dikenali
        if has_hand and not is_holding_waste:
            return {
                'is_waste': False,
                'category': 'human',
                'icon': '🤚',
                'title': 'BUKAN SAMPAH (TANGAN MANUSIA)',
                'detected_object': f'Tangan / Jari Manusia ({hand_count} tangan terdeteksi)',
                'confidence': hand_conf,
                'reason': (
                    'Sistem MediaPipe Hands mendeteksi bagian tubuh berupa tangan/jari manusia tanpa objek sampah yang dominan. '
                    'Sistem ini hanya untuk klasifikasi 6 jenis sampah.'
                ),
                'tip': 'Letakkan objek sampah di permukaan datar atau arahkan lebih dekat ke sampahnya. Jika Anda sedang memegang sampah, klik tombol "Tetap Analisis Sebagai Sampah" di bawah.',
                'stage': 'stage1_hand_detector'
            }

        if not top5:
            return {'is_waste': True, 'stage': 'stage1_passed'}

        # Jika top-1 sendiri adalah objek sampah/organik yang aman, langsung lolos ke Stage 2!
        if top1['idx'] in WASTE_SAFE_IDS and top1['prob'] >= 0.20:
            return {'is_waste': True, 'stage': 'stage1_waste_safe', 'imagenet_top1': top1}

        # ── 3. Cek Manusia lewat ImageNet (Tubuh / Potret / Pakaian) ─────────
        human_direct_sum = sum(x['prob'] for x in top5 if x['idx'] in HUMAN_DIRECT_IDS)
        human_attire_sum = sum(x['prob'] for x in top5 if x['idx'] in HUMAN_ATTIRE_IDS)
        if (
            (top1['idx'] in HUMAN_DIRECT_IDS and top1['prob'] >= 0.25)
            or (top1['idx'] in HUMAN_ATTIRE_IDS and top1['prob'] >= 0.40)
            or (human_direct_sum + human_attire_sum >= 0.58)
        ):
            best_h = next((x for x in top5 if x['idx'] in (HUMAN_DIRECT_IDS | HUMAN_ATTIRE_IDS)), top1)
            obj_name = self._format_label(best_h['label'], 'human')
            conf_pct = round(max(best_h['prob'], human_direct_sum + human_attire_sum) * 100, 2)
            return {
                'is_waste': False,
                'category': 'human',
                'icon': '🧑',
                'title': 'BUKAN SAMPAH (MANUSIA)',
                'detected_object': obj_name,
                'confidence': min(99.9, conf_pct),
                'reason': (
                    f'Gatekeeper AI mendeteksi figur manusia atau pakaian yang sedang dikenakan ({obj_name}). '
                    'Sistem ini hanya mengklasifikasikan 6 kategori sampah.'
                ),
                'tip': 'Pastikan fokus foto adalah objek sampah. Gunakan tombol "Tetap Analisis Sebagai Sampah" jika ada sampah yang sedang dipegang.',
                'stage': 'stage1_imagenet_human'
            }

        # ── 4. Cek Kendaraan ─────────────────────────────────────────────────
        vehicle_sum = sum(x['prob'] for x in top5 if x['idx'] in VEHICLE_IDS)
        if (top1['idx'] in VEHICLE_IDS and top1['prob'] >= 0.35) or vehicle_sum >= 0.55:
            best_v = next((x for x in top5 if x['idx'] in VEHICLE_IDS), top1)
            obj_name = self._format_label(best_v['label'], 'vehicle')
            conf_pct = round(max(best_v['prob'], vehicle_sum) * 100, 2)
            return {
                'is_waste': False,
                'category': 'non_waste',
                'icon': '🚗',
                'title': 'BUKAN SAMPAH (KENDARAAN)',
                'detected_object': obj_name,
                'confidence': min(99.9, conf_pct),
                'reason': f'Gatekeeper AI mendeteksi objek kendaraan ({obj_name}), bukan kategori sampah rumah tangga.',
                'tip': 'Unggah foto objek sampah (Kardus, Kaca, Logam, Organik, Kertas, atau Plastik).',
                'stage': 'stage1_imagenet_vehicle'
            }

        # ── 5. Cek Perangkat Elektronik ──────────────────────────────────────
        elec_sum = sum(x['prob'] for x in top5 if x['idx'] in ELECTRONICS_IDS)
        if (top1['idx'] in ELECTRONICS_IDS and top1['prob'] >= 0.38) or elec_sum >= 0.58:
            best_e = next((x for x in top5 if x['idx'] in ELECTRONICS_IDS), top1)
            obj_name = self._format_label(best_e['label'], 'electronics')
            conf_pct = round(max(best_e['prob'], elec_sum) * 100, 2)
            return {
                'is_waste': False,
                'category': 'non_waste',
                'icon': '💻',
                'title': 'BUKAN SAMPAH (ELEKTRONIK)',
                'detected_object': obj_name,
                'confidence': min(99.9, conf_pct),
                'reason': (
                    f'Gatekeeper AI mendeteksi perangkat elektronik ({obj_name}). '
                    'Perangkat elektronik aktif atau limbah elektronik (e-waste) berada di luar 6 kategori sistem ini.'
                ),
                'tip': 'Jika ini adalah limbah elektronik (e-waste), pisahkan khusus ke dropbox e-waste agar aman bagi lingkungan.',
                'stage': 'stage1_imagenet_electronics'
            }

        # ── 6. Cek Furnitur Besar, Bangunan & Pemandangan Alam ───────────────
        fbl_sum = sum(x['prob'] for x in top5 if x['idx'] in FURNITURE_BUILDING_LANDSCAPE_IDS)
        if (top1['idx'] in FURNITURE_BUILDING_LANDSCAPE_IDS and top1['prob'] >= 0.42) or fbl_sum >= 0.62:
            best_f = next((x for x in top5 if x['idx'] in FURNITURE_BUILDING_LANDSCAPE_IDS), top1)
            obj_name = self._format_label(best_f['label'], 'non_waste')
            conf_pct = round(max(best_f['prob'], fbl_sum) * 100, 2)
            return {
                'is_waste': False,
                'category': 'non_waste',
                'icon': '🏠',
                'title': 'OBJEK BUKAN SAMPAH',
                'detected_object': obj_name,
                'confidence': min(99.9, conf_pct),
                'reason': f'Gatekeeper AI mendeteksi objek non-sampah berupa furnitur, bangunan, atau pemandangan ({obj_name}).',
                'tip': 'Fokuskan kamera lebih dekat ke objek sampah yang ingin dideteksi.',
                'stage': 'stage1_imagenet_scene'
            }

        return {'is_waste': True, 'stage': 'stage1_passed', 'imagenet_top1': top1}

    def check_stage2_ood(self, preds: np.ndarray) -> dict:
        """
        Stage 2 OOD Guard: Menghitung Confidence maksimum dan Normalized Shannon Entropy
        dari distribusi Softmax 6 kelas untuk mendeteksi gambar kosong/buram/tidak dikenali.
        """
        probs = np.clip(np.asarray(preds, dtype=np.float64), 1e-12, 1.0)
        max_conf_pct = float(np.max(probs)) * 100.0
        entropy = -float(np.sum(probs * np.log2(probs)))
        max_entropy = math.log2(len(probs)) if len(probs) > 1 else 1.0
        norm_entropy = entropy / max_entropy

        # Tolak hanya jika model benar-benar tidak yakin (<48%) atau ragu berat (<58% + entropy tinggi)
        is_ood = (max_conf_pct < 48.0) or (max_conf_pct < 58.0 and norm_entropy > 0.72)

        if is_ood:
            return {
                'is_waste': False,
                'category': 'unknown',
                'icon': '❓',
                'title': 'OBJEK TIDAK DIKENALI / BUKAN SAMPAH',
                'detected_object': 'Gambar Buram / Tidak Termasuk 6 Kategori',
                'confidence': round(max_conf_pct, 2),
                'entropy': round(norm_entropy, 3),
                'reason': (
                    f'Tingkat keyakinan model terlalu rendah ({max_conf_pct:.1f}%) dengan tingkat '
                    f'ketidakpastian (Entropy) tinggi ({norm_entropy:.2f}). Gambar kemungkinan kosong, '
                    'terlalu buram, atau bukan bagian dari 6 jenis sampah.'
                ),
                'tip': 'Coba foto ulang lebih dekat dengan pencahayaan cukup, atau klik "Tetap Analisis Sebagai Sampah" untuk melihat prediksi mentah model.',
                'stage': 'stage2_ood_entropy'
            }

        return {
            'is_waste': True,
            'entropy': round(norm_entropy, 3),
            'stage': 'stage2_passed'
        }
