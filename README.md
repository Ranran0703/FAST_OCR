# 🧾 Mentahan OCR — Capstone Project DBS

Proyek ini merupakan **Capstone Project** untuk program **DBS Foundation**. Proyek ini berfokus pada ekstraksi dan strukturisasi informasi dari foto struk belanja Indonesia secara otomatis menggunakan pipeline Deep Learning, OCR, dan Large Language Model (LLM).

## 👥 Profil Pengembang
- **Nama:** Rani
- **Gmail:** maharanifetra@gmail.com
- **Status Proyek:** In Progress

---

## 📌 Deskripsi Proyek
Mentahan OCR adalah sistem API yang mampu membaca foto struk belanja (termasuk foto nyata, bukan hanya scan) dan mengekstrak informasi seperti nama toko, tanggal, total belanja, dan daftar item secara otomatis menggunakan pipeline:

```
📷 Foto Struk → 🔍 Detection Model (crop area struk) → 📝 EasyOCR (ekstrak teks) → 🤖 LLaMA 3 (parse ke JSON terstruktur)
```

---

## 🗂️ Struktur Folder
```
capstone-project-dbs/
├── main.py                               # FastAPI server
├── ocr_pipeline.py                       # Pipeline OCR utama
├── schemas.py                            # Pydantic schemas
├── requirements.txt                      # Dependencies
├── .env                                  # Token HF (jangan di-commit!)
├── .gitignore                            # Include .env di sini
└── best_detection_model(mae-0.42).keras  # Detection model
```

---

## ⚙️ Setup & Instalasi

**1. Clone repo**
```bash
git clone https://github.com/username/capstone-project-dbs.git
cd capstone-project-dbs
```

**2. Buat virtual environment**
```bash
python -m venv venv
venv\Scripts\activate  # Windows
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Buat file `.env`**
```
HF_TOKEN=hf_token_kamu_disini
```
Ambil token di https://huggingface.co/settings/tokens

**5. Jalankan server**
```bash
python main.py
```
Server berjalan di `http://localhost:8001`

---

## 🚀 Endpoints

| Method | Endpoint | Deskripsi |
|--------|----------|-----------|
| GET | `/` | Info API |
| GET | `/health` | Status server & model |
| POST | `/predict` | Upload gambar struk |

---

## 📤 Contoh Output
```json
{
  "store_name": "Indomaret",
  "date": "2026-05-21",
  "total_amount": 45000.0,
  "items": [
    {
      "name": "Indomie Goreng",
      "price": 3500.0,
      "category": "Makanan"
    }
  ],
  "category_summary": "Belanja harian kebutuhan pokok rumah tangga",
  "confidence_score": 0.85
}
```

---

## ⚠️ Catatan
- Jangan commit file `.env` ke GitHub — token HF bisa auto-revoked
- EasyOCR membutuhkan RAM minimal 8GB saat berjalan di CPU
- Pastikan model `Llama-3.3-70B-Instruct` sudah mendapat akses di HuggingFace
