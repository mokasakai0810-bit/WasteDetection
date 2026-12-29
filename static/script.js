// API Configuration (Otomatis pakai origin server jika dibuka lewat Railway/HTTPS)
const API_URL = (window.location.protocol === 'http:' || window.location.protocol === 'https:')
    ? window.location.origin
    : 'https://waste-backend-production-5fe7bbe6.up.railway.app';

// Elements
const fileInput = document.getElementById('fileInput');
const cameraBtn = document.getElementById('cameraBtn');
const uploadArea = document.getElementById('uploadArea');
const previewSection = document.getElementById('previewSection');
const previewImage = document.getElementById('previewImage');
const closePreview = document.getElementById('closePreview');
const analyzeBtn = document.getElementById('analyzeBtn');
const loading = document.getElementById('loading');
const resultSection = document.getElementById('resultSection');
const newAnalysisBtn = document.getElementById('newAnalysisBtn');

// Camera elements
const cameraSection = document.getElementById('cameraSection');
const cameraStream = document.getElementById('cameraStream');
const captureBtn = document.getElementById('captureBtn');
const closeCameraBtn = document.getElementById('closeCameraBtn');

let selectedFile = null;
let stream = null;
let selectedImageUrl = null;  // Store image URL for result display

// Waste type info (Nama dalam Bahasa Inggris sesuai prediksi, Deskripsi dalam Bahasa Indonesia)
const wasteInfo = {
    cardboard: {
        name: 'Cardboard',
        icon: '📦',
        description: 'Kardus/Karton - Kotak kardus bergelombang, kemasan karton, dan kertas tebal. Dapat didaur ulang kembali menjadi bubur kertas dan produk kardus baru.'
    },
    glass: {
        name: 'Glass',
        icon: '🍾',
        description: 'Kaca - Botol, toples, dan pecahan kaca bening atau berwarna. 100% dapat didaur ulang tanpa batas waktu tanpa penurunan kualitas.'
    },
    metal: {
        name: 'Metal',
        icon: '🥫',
        description: 'Logam - Kaleng minuman aluminium, kaleng makanan, tutup botol logam, dan seng. Dapat dilebur berulang kali menjadi produk logam baru.'
    },
    organic: {
        name: 'Organic',
        icon: '🍎',
        description: 'Organik - Sampah basah/sisa makanan seperti dedaunan, sayuran, kulit buah, sisa dapur. Dapat dijadikan pupuk kompos atau pakan ternak (maggot).'
    },
    paper: {
        name: 'Paper',
        icon: '📄',
        description: 'Kertas - Kertas HVS, dokumen kantor, koran, majalah, dan kantong kertas. Dapat didaur ulang menjadi kertas daur ulang atau tisu.'
    },
    plastic: {
        name: 'Plastic',
        icon: '♻️',
        description: 'Plastik - Botol PET, jerigen, kantong kresek, dan wadah plastik. Harus dipilah sesuai kode polimer untuk didaur ulang secara optimal.'
    },
    trash: {
        name: 'Trash',
        icon: '🗑️',
        description: 'Residu/Sampah Campuran - Sampah anorganik yang tidak dapat didaur ulang dan harus dibuang ke tempat pembuangan akhir.'
    }
};

// Event Listeners
fileInput.addEventListener('change', handleFileSelect);
closePreview.addEventListener('click', resetUpload);
analyzeBtn.addEventListener('click', () => analyzeImage(false));
newAnalysisBtn.addEventListener('click', resetAll);
const forceAnalyzeBtn = document.getElementById('forceAnalyzeBtn');
if (forceAnalyzeBtn) {
    forceAnalyzeBtn.addEventListener('click', () => analyzeImage(true));
}
cameraBtn.addEventListener('click', openCamera);
closeCameraBtn.addEventListener('click', closeCamera);
captureBtn.addEventListener('click', capturePhoto);

// Drag and drop
uploadArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadArea.style.borderColor = '#667eea';
    uploadArea.style.background = '#f0f0ff';
});

uploadArea.addEventListener('dragleave', () => {
    uploadArea.style.borderColor = '#ddd';
    uploadArea.style.background = '#f9f9f9';
});

uploadArea.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadArea.style.borderColor = '#ddd';
    uploadArea.style.background = '#f9f9f9';
    
    const files = e.dataTransfer.files;
    if (files.length > 0) {
        handleFile(files[0]);
    }
});

// Handle file selection
function handleFileSelect(e) {
    const file = e.target.files[0];
    if (file) {
        handleFile(file);
    }
}

function handleFile(file) {
    // Validate file type
    const validTypes = ['image/jpeg', 'image/jpg', 'image/png'];
    if (!validTypes.includes(file.type)) {
        alert('Format file tidak didukung! Gunakan JPG, JPEG, atau PNG.');
        return;
    }

    // Validate file size (5MB)
    if (file.size > 5 * 1024 * 1024) {
        alert('Ukuran file terlalu besar! Maksimal 5MB.');
        return;
    }

    selectedFile = file;
    displayPreview(file);
}

function displayPreview(file) {
    const reader = new FileReader();
    reader.onload = (e) => {
        selectedImageUrl = e.target.result;  // Store image URL
        previewImage.src = selectedImageUrl;
        
        // Hide other sections
        uploadArea.style.display = 'none';
        resultSection.style.display = 'none';
        loading.style.display = 'none';
        cameraSection.style.display = 'none';
        
        // Show preview
        previewSection.style.display = 'block';
    };
    reader.readAsDataURL(file);
}

function resetUpload() {
    selectedFile = null;
    fileInput.value = '';
    
    // Hide all sections
    previewSection.style.display = 'none';
    resultSection.style.display = 'none';
    loading.style.display = 'none';
    cameraSection.style.display = 'none';
    
    // Show upload area
    uploadArea.style.display = 'block';
    
    // Clear preview
    previewImage.src = '';
}

function resetAll() {
    // Reset file input
    selectedFile = null;
    selectedImageUrl = null;
    fileInput.value = '';
    
    // Hide all sections with display none (important!)
    if (previewSection) previewSection.style.display = 'none';
    if (resultSection) resultSection.style.display = 'none';
    if (loading) loading.style.display = 'none';
    if (cameraSection) cameraSection.style.display = 'none';
    
    // Show upload area
    if (uploadArea) uploadArea.style.display = 'block';
    
    // Clear preview image
    if (previewImage) previewImage.src = '';
    
    // Clear result content
    const probabilityList = document.getElementById('probabilityList');
    if (probabilityList) probabilityList.innerHTML = '';
    
    // Clear result image
    const resultImage = document.getElementById('resultImage');
    if (resultImage) resultImage.src = '';
    
    // Remove ALL development notes
    const devNotes = document.querySelectorAll('.dev-mode-note');
    devNotes.forEach(note => note.remove());
    
    // Stop camera if running
    if (stream) {
        stream.getTracks().forEach(track => track.stop());
        stream = null;
    }
    
    // Force scroll to top
    window.scrollTo(0, 0);
}

// Camera functions
async function openCamera() {
    try {
        stream = await navigator.mediaDevices.getUserMedia({ 
            video: { facingMode: 'environment' } 
        });
        cameraStream.srcObject = stream;
        uploadArea.style.display = 'none';
        cameraSection.style.display = 'block';
    } catch (error) {
        alert('Tidak dapat mengakses kamera. Pastikan izin kamera sudah diberikan.');
        console.error('Camera error:', error);
    }
}

function closeCamera() {
    if (stream) {
        stream.getTracks().forEach(track => track.stop());
        stream = null;
    }
    cameraSection.style.display = 'none';
    uploadArea.style.display = 'block';
}

function capturePhoto() {
    const canvas = document.createElement('canvas');
    canvas.width = cameraStream.videoWidth;
    canvas.height = cameraStream.videoHeight;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(cameraStream, 0, 0);

    canvas.toBlob((blob) => {
        selectedFile = new File([blob], 'camera-photo.jpg', { type: 'image/jpeg' });
        selectedImageUrl = canvas.toDataURL('image/jpeg');
        previewImage.src = selectedImageUrl;
        closeCamera();
        
        // Hide upload area when photo captured
        uploadArea.style.display = 'none';
        previewSection.style.display = 'block';
    }, 'image/jpeg');
}

// Analyze image (forceWaste = true untuk melewati Stage 1 Gatekeeper)
async function analyzeImage(forceWaste = false) {
    if (!selectedFile) {
        alert('Pilih gambar terlebih dahulu!');
        return;
    }

    // Hide all sections except loading
    uploadArea.style.display = 'none';
    previewSection.style.display = 'none';
    resultSection.style.display = 'none';
    cameraSection.style.display = 'none';
    
    // Show loading
    loading.style.display = 'block';

    // Prepare form data
    const formData = new FormData();
    formData.append('image', selectedFile);
    if (forceWaste === true) {
        formData.append('force_waste', 'true');
    }

    try {
        // Call API
        const response = await fetch(`${API_URL}/predict`, {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (data.status === 'success') {
            if (data.is_waste === false && data.gatekeeper) {
                displayNonWasteResult(data);
            } else {
                displayResult(data);
            }
        } else {
            throw new Error(data.message || 'Error analyzing image');
        }
    } catch (error) {
        console.error('Error:', error);
        alert('Terjadi kesalahan saat menganalisis gambar. Pastikan backend sudah berjalan.');
        
        // Back to preview on error
        loading.style.display = 'none';
        previewSection.style.display = 'block';
    }
}

function displayNonWasteResult(data) {
    const gk = data.gatekeeper || {};

    // Sembunyikan bagian lain
    uploadArea.style.display = 'none';
    previewSection.style.display = 'none';
    loading.style.display = 'none';
    cameraSection.style.display = 'none';

    // Tampilkan preview gambar
    const resultImage = document.getElementById('resultImage');
    if (selectedImageUrl) {
        resultImage.src = selectedImageUrl;
        document.getElementById('resultImagePreview').style.display = 'block';
    }

    // Tampilkan kartu Non-Waste, sembunyikan kartu klasifikasi sampah 6-kelas
    const nonWasteCard = document.getElementById('nonWasteCard');
    const wasteResultContent = document.getElementById('wasteResultContent');
    if (wasteResultContent) wasteResultContent.style.display = 'none';
    if (nonWasteCard) {
        nonWasteCard.className = `non-waste-card category-${gk.category || 'non_waste'}`;
        document.getElementById('nonWasteIcon').textContent = gk.icon || '🚫';
        document.getElementById('nonWasteTitle').textContent = gk.title || 'OBJEK BUKAN SAMPAH';
        const confText = gk.confidence ? ` (${gk.confidence}%)` : '';
        document.getElementById('nonWasteDetected').textContent = `Terdeteksi: ${gk.detected_object || 'Bukan Sampah'}${confText}`;
        document.getElementById('nonWasteReason').textContent = gk.reason || 'Gambar yang diunggah bukan termasuk dalam 6 kategori sampah.';
        const tipEl = document.getElementById('nonWasteTip');
        if (tipEl) {
            tipEl.textContent = gk.tip ? `💡 Tips: ${gk.tip}` : '';
            tipEl.style.display = gk.tip ? 'block' : 'none';
        }
        nonWasteCard.style.display = 'block';
    }

    resultSection.style.display = 'block';
}

function displayResult(data) {
    const prediction = data.prediction;
    const allPredictions = data.all_predictions;

    // Pastikan kartu Non-Waste tersembunyi & konten klasifikasi sampah tampil
    const nonWasteCard = document.getElementById('nonWasteCard');
    const wasteResultContent = document.getElementById('wasteResultContent');
    if (nonWasteCard) nonWasteCard.style.display = 'none';
    if (wasteResultContent) wasteResultContent.style.display = 'block';

    // Hide ALL other sections first
    uploadArea.style.display = 'none';
    previewSection.style.display = 'none';
    loading.style.display = 'none';
    cameraSection.style.display = 'none';

    // Display image in result
    const resultImage = document.getElementById('resultImage');
    if (selectedImageUrl) {
        resultImage.src = selectedImageUrl;
        document.getElementById('resultImagePreview').style.display = 'block';
    }

    // Get waste info
    const classKey = (prediction.class || '').toLowerCase();
    const info = wasteInfo[classKey] || wasteInfo.organic || wasteInfo.trash;

    // Update result display
    document.getElementById('wasteIcon').textContent = info.icon;
    document.getElementById('wasteType').textContent = prediction.class.toUpperCase();
    document.getElementById('confidenceValue').textContent = `${prediction.confidence}%`;
    document.getElementById('wasteDescription').textContent = info.description;

    // Set confidence badge color
    const confidenceBadge = document.getElementById('confidenceBadge');
    if (prediction.confidence >= 70) {
        confidenceBadge.style.background = 'rgba(56, 239, 125, 0.3)';
    } else if (prediction.confidence >= 40) {
        confidenceBadge.style.background = 'rgba(255, 193, 7, 0.3)';
    } else {
        confidenceBadge.style.background = 'rgba(244, 67, 54, 0.3)';
    }

    // Display all probabilities
    const probabilityList = document.getElementById('probabilityList');
    probabilityList.innerHTML = '';

    Object.entries(allPredictions).forEach(([wasteType, probability]) => {
        const item = document.createElement('div');
        item.className = 'probability-item';
        
        item.innerHTML = `
            <span class="probability-label">${wasteType}</span>
            <div class="probability-bar-container">
                <div class="probability-bar" style="width: ${probability}%" data-value="${probability}%"></div>
            </div>
        `;
        
        probabilityList.appendChild(item);
    });

    // ── Fitur 1: Deteksi Ambiguitas & Top-2 Prediction ──────────────────────
    const ambiguityBanner = document.getElementById('ambiguityBanner');
    const ambiguityText = document.getElementById('ambiguityText');
    const top2Box = document.getElementById('top2Box');

    const sortedPredictions = Object.entries(allPredictions).sort((a, b) => b[1] - a[1]);
    const rank1 = sortedPredictions[0]; // [class, %]
    const rank2 = sortedPredictions[1]; // [class, %]
    const margin = rank2 ? Math.round((rank1[1] - rank2[1]) * 100) / 100 : 100;

    const isAmbiguous = (data.ambiguity && data.ambiguity.is_ambiguous) || (rank1[1] < 70) || (margin < 30);

    if (isAmbiguous && rank2 && ambiguityBanner) {
        const name1 = wasteInfo[rank1[0]]?.name || rank1[0];
        const name2 = wasteInfo[rank2[0]]?.name || rank2[0];
        const icon1 = wasteInfo[rank1[0]]?.icon || '📦';
        const icon2 = wasteInfo[rank2[0]]?.icon || '🍎';

        ambiguityText.innerHTML = `Model mendeteksi kemiripan visual yang kuat antara <strong>${name1}</strong> (${rank1[1]}%) dan <strong>${name2}</strong> (${rank2[1]}%). Pantulan cahaya, tekstur permukaan, atau sampah campuran dapat memicu ambiguitas.`;

        top2Box.innerHTML = `
            <div class="top2-card primary">
                <span>${icon1}</span>
                <span>Peringkat 1: <strong>${name1}</strong> (${rank1[1]}%)</span>
            </div>
            <div class="top2-vs">VS</div>
            <div class="top2-card secondary">
                <span>${icon2}</span>
                <span>Peringkat 2: <strong>${name2}</strong> (${rank2[1]}%)</span>
            </div>
        `;
        ambiguityBanner.style.display = 'block';
    } else if (ambiguityBanner) {
        ambiguityBanner.style.display = 'none';
    }

    // ── Fitur 2: Human-in-the-Loop Feedback & Manual Correction ─────────────
    const feedbackButtons = document.getElementById('feedbackButtons');
    const feedbackToast = document.getElementById('feedbackToast');
    if (feedbackToast) feedbackToast.style.display = 'none';

    if (feedbackButtons) {
        feedbackButtons.innerHTML = '';
        const categories = ['cardboard', 'glass', 'metal', 'organic', 'paper', 'plastic'];

        categories.forEach(cat => {
            const catInfo = wasteInfo[cat];
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.className = 'btn-feedback';

            // Beri highlight khusus pada runner-up (peringkat ke-2)
            if (rank2 && cat === rank2[0]) {
                btn.classList.add('highlight-candidate');
                btn.innerHTML = `${catInfo.icon} ${catInfo.name} ⭐ (Kandidat Alternatif)`;
                btn.title = `Klik untuk koreksi ke ${catInfo.name} (Peringkat 2: ${rank2[1]}%)`;
            } else {
                btn.innerHTML = `${catInfo.icon} ${catInfo.name}`;
            }

            btn.addEventListener('click', () => {
                submitCorrection(cat, prediction.class, prediction.confidence, btn);
            });

            feedbackButtons.appendChild(btn);
        });
    }

    // Remove old dev note if exists
    const oldDevNote = document.querySelector('.dev-mode-note');
    if (oldDevNote) {
        oldDevNote.remove();
    }

    // Add note for development mode
    if (data.mode === 'development') {
        const devNote = document.createElement('div');
        devNote.className = 'dev-mode-note';
        devNote.style.cssText = 'background: #fff3cd; padding: 15px; border-radius: 10px; margin-top: 20px; border-left: 4px solid #ffc107;';
        devNote.innerHTML = '<strong>⚠️ Mode Development:</strong> Ini adalah prediksi mock untuk testing. Model ML asli akan digunakan setelah deployment.';
        document.querySelector('.result-card').appendChild(devNote);
    }

    // Show ONLY result section
    resultSection.style.display = 'block';
}

function submitCorrection(correctedClass, originalPredictedClass, originalConfidence, clickedBtn) {
    const feedbackToast = document.getElementById('feedbackToast');
    const targetInfo = wasteInfo[correctedClass] || wasteInfo.organic;

    // 1. Update UI secara instan ke kelas yang dipilih
    document.getElementById('wasteIcon').textContent = targetInfo.icon;
    document.getElementById('wasteType').textContent = (targetInfo.name || correctedClass).toUpperCase();
    document.getElementById('confidenceValue').textContent = 'Koreksi Pengguna (100%)';
    document.getElementById('wasteDescription').textContent = targetInfo.description;

    const confidenceBadge = document.getElementById('confidenceBadge');
    if (confidenceBadge) {
        confidenceBadge.style.background = 'rgba(56, 239, 125, 0.4)';
    }

    // 2. Beri efek tombol aktif
    const allButtons = document.querySelectorAll('.btn-feedback');
    allButtons.forEach(b => b.classList.remove('active'));
    if (clickedBtn) clickedBtn.classList.add('active');

    // 3. Sembunyikan ambiguity banner jika sudah dikoreksi
    const ambiguityBanner = document.getElementById('ambiguityBanner');
    if (ambiguityBanner) ambiguityBanner.style.display = 'none';

    // 4. Kirim data koreksi ke backend Flask (/feedback)
    const formData = new FormData();
    if (selectedFile) {
        formData.append('image', selectedFile);
    }
    formData.append('predicted_class', originalPredictedClass);
    formData.append('corrected_class', correctedClass);
    formData.append('confidence', originalConfidence);

    fetch(`${API_URL}/feedback`, {
        method: 'POST',
        body: formData
    })
    .then(res => {
        if (!res.ok) {
            throw new Error(`Status ${res.status} (${res.statusText || 'Endpoint Tidak Ditemukan'})`);
        }
        return res.json();
    })
    .then(result => {
        if (feedbackToast) {
            feedbackToast.className = 'feedback-toast success';
            feedbackToast.textContent = `✅ Berhasil dikoreksi menjadi ${targetInfo.name || correctedClass}! Gambar telah disimpan ke database feedback untuk retraining model.`;
            feedbackToast.style.display = 'block';
        }
    })
    .catch(err => {
        console.warn('Feedback API error:', err);
        if (feedbackToast) {
            feedbackToast.className = 'feedback-toast error';
            feedbackToast.textContent = `⚠️ Gagal menyimpan ke server: ${err.message}. Pastikan terminal Flask backend sudah direstart.`;
            feedbackToast.style.display = 'block';
        }
    });
}

// Check API health on load & periodically
async function checkBackendHealth() {
    const badge = document.getElementById('backendStatus');
    const badgeText = document.getElementById('backendStatusText');
    if (!badge || !badgeText) return;

    try {
        const response = await fetch(`${API_URL}/health`);
        const data = await response.json();
        if (data.status === 'healthy' || data.success) {
            badge.className = 'backend-status-badge status-online';
            const gkLabel = data.gatekeeper_active ? ' + Gatekeeper' : '';
            badgeText.textContent = `Backend Aktif (${data.model_status || 'Ready'}${gkLabel})`;
            console.log('✅ Backend Connected:', data);
        } else {
            badge.className = 'backend-status-badge status-checking';
            badgeText.textContent = 'Backend Memuat Model';
        }
    } catch (error) {
        badge.className = 'backend-status-badge status-offline';
        badgeText.textContent = 'Backend Offline';
        console.warn('⚠️ Backend not reachable at:', API_URL);
    }
}

window.addEventListener('load', () => {
    checkBackendHealth();
    // Re-check status every 10 seconds
    setInterval(checkBackendHealth, 10000);
});
