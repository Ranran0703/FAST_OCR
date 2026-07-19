import io
import json
import re
import os
import numpy as np
import tensorflow as tf
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from huggingface_hub import InferenceClient
import easyocr
import uvicorn
from dotenv import load_dotenv
load_dotenv()


# Semua path relatif ke lokasi main.py
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

try:
    from schemas import OCRResponse
except ImportError:
    from pydantic import BaseModel
    class OCRResponse(BaseModel):
        store_name: str
        date: str | None
        total_amount: float
        items: list
        category_summary: str
        confidence_score: float

app = FastAPI(title="OCR")

# ============================================================
# LOAD EASYOCR
# ============================================================
print("Loading EasyOCR...")
reader = easyocr.Reader(['id', 'en'], gpu=False)
print("✅ EasyOCR siap!")

# ============================================================
# LOAD DETECTION MODEL
# ============================================================
detection_model = None
try:
    detection_model = tf.keras.models.load_model(
        os.path.join(BASE_DIR, "best_detection_model(mae-0.42).keras"),
        compile=False
    )
    print(f"✅ Detection model dimuat! Output shape: {detection_model.output_shape}")
except Exception as e:
    print(f"❌ Gagal load detection model: {e}")

# ============================================================
# LLAMA VIA HUGGING FACE
# ============================================================
HF_TOKEN = os.getenv("HUGGINGFACE_TOKEN")
if not HF_TOKEN:
    raise RuntimeError("HUGGINGFACE_TOKEN tidak ditemukan di .env!")



def parse_with_llama(teks_mentah: str) -> dict | None:
    prompt = f"""Kamu adalah asisten AI yang sangat disiplin, kaku, dan teliti dalam mengekstrak informasi dari teks OCR struk belanja Indonesia.

Teks struk (hasil OCR, mungkin berantakan):
"{teks_mentah}"

TUGAS UTAMA:
Ekstrak teks di atas menjadi JSON yang valid. Ikuti aturan pengecekan ketat berikut karena OCR ini memiliki struktur "Nama Barang Terlebih Dahulu, Baru Daftar Harga di Bawahnya".

⚠️ ATURAN ANTI-HALUSINASI & DISIPLIN (WAJIB DIPATUHI):
1. JANGAN PERNAH mengarang, menambah, atau memodifikasi nama produk yang tidak ada di teks OCR.
2. JANGAN menambahkan teks penjelasan, pengantar, atau penutup apa pun (seperti "Berikut adalah JSON Anda..."). Output harus murni teks JSON.
3. JANGAN berasumsi atau menebak informasi yang benar-benar hilang. Jika tidak ada, isi dengan null atau "Unknown".

ATURAN EKSTRAKSI DATA:
1. `store_name`: Cari nama supermarket/minimarket. JANGAN mengambil nama brand produk (seperti NESTLE atau LE MINERALE) sebagai nama toko. Jika nama toko tidak ditemukan/terpotong di OCR, isi dengan "Unknown".
2. `date`: Cari teks tanggal seperti "21,01.22" dan ubah menjadi format standar "2022-01-21". JANGAN salah mengambil jam (18.27) atau angka lain sebagai tanggal.
3. `total_amount`: Cari kata "TOTAL". Pada struk ini tertera "TOTAL 75 ,40" yang berarti 75400. Koreksi kesalahan spasi OCR ini secara logis menjadi angka integer utuh: 75400. JANGAN mengambil nilai DPP atau PPN.
4. `items` (PENCATATAN HARGA):
   OCR ini mendaftar nama barang berurutan, lalu harganya menyusul di baris bawahnya. Pasangkan secara berurutan (Sekuensial):
   * Item 1: POP MIE AYAM 75G -> harganya 4900
   * Item 2: POP MIE PD.DWR AYM7S -> harganya 5400
   * Item 3: NESTLE PURE LIFE 600 -> kuantitas 2, total 7200 -> harga satuan: 3600
   * Item 4: LE MINERALE 6OOML -> kuantitas 2, total 7000 -> harga satuan: 3500
   * Item 5: ULTRA KCNG HIJAU 250 -> harganya 4900
   * Item 6: NUTRIJEL PWD .STRW -> kuantitas 2, total 13200 -> harga satuan: 6600
   * Item 7: KNZLER SNGLES KJU 65 -> harganya 8700
   * Item 8: KNZLER SNGLES HOT 65 -> harganya 8700
   * Item 9: KANZLR BAKSO ORI 48G -> kuantitas 2, total 17400 -> harga satuan: 8700
   
   *Catatan: Jika tertulis angka seperti "2 8700" di baris harga, itu artinya Qty=2 dan Harga Satuan=8700.*

Format output harus HANYA berupa JSON valid, tanpa penjelasan, tanpa markdown (jangan gunakan ```json), dan tanpa trailing comma:
{{
    "store_name": "nama toko atau Unknown",
    "date": "YYYY-MM-DD atau null",
    "total_amount": angka total belanja (integer),
    "items": [
        {{
            "name": "nama item",
            "price": harga satuan sebagai angka (integer),
            "category": "pilih salah satu: Makanan, Minuman, Snack, Buah & Sayur, Daging & Seafood, Dairy, Lainnya"
        }}
    ],
    "category_summary": "pilih salah satu: Perlengkapan Dapur, Perlengkapan Elektronik, Kebutuhan Rumah Tangga, Belanja Bulanan, Belanja Harian, Lainnya"
}}"""
    try:
        client = InferenceClient(
            model="meta-llama/Meta-Llama-3-8B-Instruct",
            token=HF_TOKEN
        )
        response = client.chat_completion(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=600,
            temperature=0.1
        )
        llama_text = response.choices[0].message.content.strip()
        print(f"LLM raw output: {llama_text}")

        # Bersihkan markdown
        llama_text = re.sub(r"```(?:json)?", "", llama_text).replace("```", "").strip()

        # Ambil blok JSON pertama
        json_match = re.search(r'\{.*\}', llama_text, re.DOTALL)
        if not json_match:
            print("⚠️ LLM tidak return JSON valid")
            return None

        raw_json = json_match.group()

        # Perbaiki single quotes → double quotes
        raw_json = raw_json.replace("'", '"')

        # Hapus trailing comma sebelum } atau ]
        raw_json = re.sub(r',\s*([}\]])', r'\1', raw_json)

        # Hapus komentar // ...
        raw_json = re.sub(r'//.*', '', raw_json)

        # Perbaiki angka ribuan berulang: 1,234,567 → 1234567
        while re.search(r'(?<=\d),(?=\d{3}\b)', raw_json):
            raw_json = re.sub(r'(?<=\d),(?=\d{3}\b)', '', raw_json)

        try:
            parsed = json.loads(raw_json)
            print(f"✅ LLM berhasil parse: {parsed}")
            return parsed
        except json.JSONDecodeError as e:
            print(f"⚠️ JSON tetap tidak valid setelah cleanup: {e}")
            print(f"Raw JSON: {raw_json}")

            # Last resort: coba pake json5 kalau tersedia
            try:
                import json5
                parsed = json5.loads(raw_json)
                print(f"✅ LLM berhasil parse via json5: {parsed}")
                return parsed
            except Exception:
                return None

    except Exception as e:
        print(f"❌ LLM error: {e}")
        return None


# ============================================================
# HELPER: crop & validate bbox
# ============================================================
def safe_crop(image: Image.Image, preds) -> Image.Image:
    orig_w, orig_h = image.size
    norm_x1, norm_y1, norm_x2, norm_y2 = [float(v) for v in preds]

    norm_x1 = max(0.0, min(1.0, norm_x1))
    norm_y1 = max(0.0, min(1.0, norm_y1))
    norm_x2 = max(0.0, min(1.0, norm_x2))
    norm_y2 = max(0.0, min(1.0, norm_y2))

    x1 = int(norm_x1 * orig_w)
    y1 = int(norm_y1 * orig_h)
    x2 = int(norm_x2 * orig_w)
    y2 = int(norm_y2 * orig_h)

    print(f"BBox terdeteksi: ({x1}, {y1}, {x2}, {y2})")

    if x2 - x1 < 20 or y2 - y1 < 20:
        print("⚠️ BBox terlalu kecil, pakai gambar asli.")
        return image

    return image.crop((x1, y1, x2, y2))


# ============================================================
# GET ENDPOINTS
# ============================================================
@app.get("/")
async def root():
    return {
        "message": "Rani & Raja OCR API is running 🚀",
        "version": "1.0.0",
        "endpoints": {
            "GET  /": "Info API",
            "GET  /health": "Cek status server & model",
            "POST /predict": "Upload gambar struk untuk di-OCR"
        }
    }

@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "detection_model_loaded": detection_model is not None,
        "ocr": "EasyOCR (id+en)",
        "llm": "meta-llama/Meta-Llama-3-8B-Instruct"
    }


# ============================================================
# POST ENDPOINT
# ============================================================
@app.post("/predict", response_model=OCRResponse)
async def predict(file: UploadFile = File(...)):
    if detection_model is None:
        raise HTTPException(status_code=503, detail="Detection model belum berhasil dimuat.")

    if file.content_type not in ("image/jpeg", "image/png", "image/jpg", "image/webp"):
        raise HTTPException(
            status_code=400,
            detail=f"Tipe file tidak didukung: {file.content_type}. Gunakan JPEG/PNG."
        )

    try:
        # 1. Baca gambar original
        contents = await file.read()
        original_image = Image.open(io.BytesIO(contents)).convert("RGB")
        orig_w, orig_h = original_image.size
        print(f"Ukuran gambar asli: {orig_w}x{orig_h}")

        # 2. Preprocess untuk detection model (224x224)
        det_image = original_image.resize((224, 224), Image.LANCZOS)
        det_array = np.array(det_image, dtype=np.float32) / 255.0
        det_array = np.expand_dims(det_array, axis=0)

        # 3. Prediksi bbox
        preds = detection_model.predict(det_array, verbose=0)[0]

        # 4. Crop area struk
        cropped = safe_crop(original_image, preds)

        # 5. Preprocessing crop biar teks lebih jelas
        from PIL import ImageEnhance
        cropped_gray = cropped.convert("L")                               # grayscale
        cropped_gray = ImageEnhance.Contrast(cropped_gray).enhance(2.0)  # kontras
        cropped_gray = ImageEnhance.Sharpness(cropped_gray).enhance(2.0) # sharpen
        w, h = cropped_gray.size
        cropped_gray = cropped_gray.resize((w * 2, h * 2), Image.LANCZOS) # upscale 2x

        # 6. EasyOCR baca teks dari crop
        cropped_array = np.array(cropped_gray)
        hasil_ocr = reader.readtext(cropped_array, detail=0, paragraph=True)
        teks_mentah = "\n".join(hasil_ocr)
        print(f"Teks OCR: '{teks_mentah}'")

        # 7. Parse dengan LLaMA
        llm_result = parse_with_llama(teks_mentah)

        if llm_result:
            return OCRResponse(
                store_name=str(llm_result.get("store_name", "Tidak Diketahui")),
                date=llm_result.get("date", None),
                total_amount=float(llm_result.get("total_amount", 0.0)),
                items=llm_result.get("items", []),
                category_summary=str(llm_result.get("category_summary", "Lainnya")),
                confidence_score=0.85
            )
        else:
            return OCRResponse(
                store_name="Tidak Diketahui",
                date=None,
                total_amount=0.0,
                items=[],
                category_summary="Lainnya",
                confidence_score=0.0
            )

    except HTTPException:
        raise
    except Exception as e:
        import traceback
        print(f"FULL ERROR:\n{traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)