# 🔥 Backend API - Waste Detection

Backend Flask API untuk aplikasi deteksi jenis sampah menggunakan TensorFlow.

## 📋 Features

- ✅ REST API endpoint `/predict` untuk prediksi gambar
- ✅ Support upload gambar (PNG, JPG, JPEG)
- ✅ Maximum file size: 5MB
- ✅ CORS enabled untuk frontend
- ✅ Health check endpoint
- ✅ Optimized untuk Render deployment

## 🚀 API Endpoints

### 1. **GET /** - Home
```
Response: API info dan available endpoints
```

### 2. **GET /health** - Health Check
```json
{
  "status": "healthy",
  "model": "loaded",
  "classes": ["cardboard", "glass", "metal", "organic", "paper", "plastic"]
}
```

### 3. **POST /predict** - Predict Waste Type
```
Request: multipart/form-data with 'image' field
Response:
{
  "status": "success",
  "prediction": {
    "class": "plastic",
    "confidence": 85.67
  },
  "all_predictions": {
    "plastic": 85.67,
    "cardboard": 8.32,
    "paper": 3.21,
    ...
  }
}
```

## 💻 Local Development

### Prerequisites
- Python 3.10+
- Model file: `model/waste_detection_model.h5`
- Labels file: `model/class_labels.json`

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Run Server
```bash
python app.py
```

Server akan berjalan di `http://localhost:5000`

### Test API
```bash
# Health check
curl http://localhost:5000/health

# Predict (with image file)
curl -X POST -F "image=@test.jpg" http://localhost:5000/predict
```

## 📦 Project Structure

```
backend/
├── app.py                  # Main Flask application
├── requirements.txt        # Python dependencies
├── Procfile               # Render deployment config
├── runtime.txt            # Python version
├── model/
│   ├── waste_detection_model.h5
│   └── class_labels.json
├── uploads/               # Temporary upload folder
└── README.md
```

## 🌐 Deploy ke Render

### 1. Push ke GitHub
```bash
git init
git add .
git commit -m "Initial backend"
git remote add origin <your-repo-url>
git push -u origin main
```

### 2. Deploy di Render
1. Buka https://render.com
2. **New > Web Service**
3. Connect repository
4. Configure:
   - **Name:** waste-detection-api
   - **Environment:** Python 3
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** (kosongkan, pakai Procfile)
   - **Plan:** Free

### 3. Environment Variables (Optional)
```
PORT=10000  # Render default
```

### 4. Deploy!
Klik **Create Web Service** dan tunggu deployment selesai (~5-10 menit)

## ⚡ Optimization untuk Render Free Tier

- ✅ Gunakan `tensorflow-cpu` (lebih ringan)
- ✅ Workers: 1, Threads: 2
- ✅ Timeout: 120s
- ✅ Model size: <100MB
- ✅ Memory usage: <512MB

## 🔧 Troubleshooting

### Model tidak load
```
Error: Could not load model
Solution: Pastikan file model ada di backend/model/
```

### Memory error di Render
```
Error: Out of memory
Solution: 
1. Gunakan tensorflow-cpu
2. Reduce model size dengan quantization
3. Upgrade Render plan
```

### CORS error
```
Error: CORS policy blocked
Solution: CORS sudah enabled, pastikan frontend URL benar
```

## 📝 Notes

- Model sekarang accuracy masih rendah (~27%)
- Untuk production, ganti dengan model yang lebih baik
- Tinggal replace file `waste_detection_model.h5`
- Tidak perlu ubah code!

## 🚀 Next Steps

1. ✅ Backend sudah jadi
2. ⏳ Bikin Frontend
3. ⏳ Deploy ke Render
4. ⏳ Improve model

---

Made with ❤️ for Waste Classification Project
