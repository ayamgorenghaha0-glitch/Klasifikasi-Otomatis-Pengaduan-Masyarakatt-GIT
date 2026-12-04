import os
import re
import string
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from pymongo import MongoClient

load_dotenv()

MONGODB_URI: str = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
DB_NAME: str = os.getenv("DB_NAME", "pengaduan_denpasar_db")
MODEL_PATH: str = os.getenv("MODEL_PATH", "model_pengaduan_denpasar.joblib")

# ------------------------------------------------------------------------------
# 1. INISIALISASI KONEKSI MONGODB (2 KOLEKSI: complaints & predictions)
# ------------------------------------------------------------------------------
client = MongoClient(MONGODB_URI, serverSelectionTimeoutMS=5000)
db = client[DB_NAME]
complaints_col = db["complaints"]
predictions_col = db["predictions"]

# ------------------------------------------------------------------------------
# 2. MUAT ARTEFAK MODEL (.joblib) & FUNGSI PREPROCESSING
# ------------------------------------------------------------------------------
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"File model '{MODEL_PATH}' tidak ditemukan di folder backend/. "
        "Pastikan file .joblib sudah dipindahkan ke folder ini."
    )

artifact: Dict[str, Any] = joblib.load(MODEL_PATH)
tfidf_vectorizer = artifact["tfidf"]
ml_model = artifact["model"]
KAMUS_NORMALISASI: Dict[str, str] = artifact.get("kamus_normalisasi", {})
STOPWORDS_ID: set[str] = set(artifact.get("stopwords_id", []))
KATA_KECUALI_STEM: set[str] = set(artifact.get("kata_kecuali_stem", []))
OPD_MAPPING: Dict[str, str] = artifact.get("opd_mapping", {})
KATA_KUNCI_TINGGI: List[str] = artifact.get("kata_kunci_tinggi", [])
KATA_KUNCI_RENDAH: List[str] = artifact.get("kata_kunci_rendah", [])


def simple_id_stem(word: str) -> str:
    if len(word) <= 4 or word in KATA_KECUALI_STEM:
        return word
    word = re.sub(r"(lah|kah|tah|pun|ku|mu|nya)$", "", word)
    if len(word) <= 4 or word in KATA_KECUALI_STEM:
        return word

    prefixes = (
        "meng", "meny", "men", "mem", "me", "peng", "peny", "pen", "pem",
        "ber", "bel", "be", "ter", "per", "di", "ke", "se",
    )
    for pref in prefixes:
        if word.startswith(pref) and len(word) - len(pref) >= 4:
            word = word[len(pref):]
            break

    if word not in KATA_KECUALI_STEM:
        for suff in ("kan", "an", "i"):
            if word.endswith(suff) and len(word) - len(suff) >= 4:
                word = word[:-len(suff)]
                break
    return word


def preprocess_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = text.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))
    tokens = text.split()
    tokens = [KAMUS_NORMALISASI.get(tok, tok) for tok in tokens]
    tokens = " ".join(tokens).split()
    tokens = [tok for tok in tokens if tok not in STOPWORDS_ID and len(tok) > 1]
    stemmed = [simple_id_stem(tok) for tok in tokens]
    stemmed = [tok for tok in stemmed if tok not in STOPWORDS_ID and len(tok) > 1]
    return " ".join(stemmed)


def deteksi_urgensi(teks_asli: str) -> str:
    t = teks_asli.lower()
    if any(k in t for k in KATA_KUNCI_TINGGI):
        return "Tinggi"
    if any(k in t for k in KATA_KUNCI_RENDAH):
        return "Rendah"
    return "Sedang"


# ------------------------------------------------------------------------------
# 3. INISIALISASI FASTAPI & MIDDLEWARE VALIDASI / LOGGING
# ------------------------------------------------------------------------------
app = FastAPI(
    title="API Klasifikasi Pengaduan Masyarakat Kota Denpasar",
    description="REST API terintegrasi ML (.joblib) dan MongoDB untuk Proyek PDTT.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_request_latency(request: Request, call_next):
    start_time = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start_time) * 1000
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
    print(f"[API LOG] {request.method} {request.url.path} -> {response.status_code} ({elapsed_ms:.2f} ms)")
    return response


# ------------------------------------------------------------------------------
# 4. SKEMA VALIDASI INPUT (PYDANTIC)
# ------------------------------------------------------------------------------
class ComplaintCreateRequest(BaseModel):
    pelapor_dummy: str = Field(default="Warga Denpasar (Anonim)", max_length=80)
    kecamatan: str = Field(..., examples=["Denpasar Selatan"])
    teks_pengaduan: str = Field(..., min_length=10, max_length=1500)


class StatusUpdateRequest(BaseModel):
    status_tindak_lanjut: str = Field(..., pattern="^(Menunggu Verifikasi|Diproses|Selesai)$")


# ------------------------------------------------------------------------------
# 5. ENDPOINT REST API (3 ENDPOINT UTAMA + UPDATE STATUS)
# ------------------------------------------------------------------------------
@app.get("/")
def health_check() -> Dict[str, str]:
    return {"status": "online", "service": "Klasifikasi Pengaduan Masyarakat Denpasar API"}


@app.post("/api/v1/complaints")
def create_and_classify_complaint(payload: ComplaintCreateRequest) -> Dict[str, Any]:
    teks_clean = preprocess_text(payload.teks_pengaduan)
    if not teks_clean:
        raise HTTPException(
            status_code=400,
            detail="Teks pengaduan tidak mengandung kata bermakna setelah preprocessing.",
        )

    vektor = tfidf_vectorizer.transform([teks_clean])
    kategori_pred = str(ml_model.predict(vektor)[0])

    if hasattr(ml_model, "predict_proba"):
        confidence = float(np.max(ml_model.predict_proba(vektor)))
    else:
        confidence = 0.85

    opd_tujuan = OPD_MAPPING.get(kategori_pred, "Sekretariat Daerah Kota Denpasar")
    tingkat_urgensi = deteksi_urgensi(payload.teks_pengaduan)

    ticket_id = f"ADU-{datetime.now().strftime('%y%m%d')}-{uuid.uuid4().hex[:4].upper()}"
    now_iso = datetime.now(timezone.utc).isoformat()

    complaint_doc = {
        "ticket_id": ticket_id,
        "pelapor_dummy": payload.pelapor_dummy,
        "kecamatan": payload.kecamatan,
        "teks_pengaduan": payload.teks_pengaduan,
        "teks_bersih": teks_clean,
        "status_tindak_lanjut": "Menunggu Verifikasi",
        "created_at": now_iso,
        "resolved_at": None,
        "durasi_penyelesaian_jam": None,
    }
    complaints_col.insert_one(complaint_doc)

    prediction_doc = {
        "ticket_id": ticket_id,
        "kategori_prediksi": kategori_pred,
        "opd_tujuan": opd_tujuan,
        "confidence_score": round(confidence * 100, 2),
        "tingkat_urgensi": tingkat_urgensi,
        "predicted_at": now_iso,
    }
    predictions_col.insert_one(prediction_doc)

    return {
        "message": "Pengaduan berhasil diklasifikasikan dan disimpan ke MongoDB.",
        "data": {
            "ticket_id": ticket_id,
            "pelapor_dummy": payload.pelapor_dummy,
            "kecamatan": payload.kecamatan,
            "teks_pengaduan": payload.teks_pengaduan,
            "teks_bersih": teks_clean,
            "kategori_prediksi": kategori_pred,
            "confidence_score": round(confidence * 100, 2),
            "opd_tujuan": opd_tujuan,
            "tingkat_urgensi": tingkat_urgensi,
            "status_tindak_lanjut": "Menunggu Verifikasi",
            "created_at": now_iso,
        },
    }


@app.get("/api/v1/complaints")
def list_complaints(
    kategori: Optional[str] = Query(default=None),
    status: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
) -> Dict[str, Any]:
    pipeline: List[Dict[str, Any]] = [
        {"$sort": {"created_at": -1}},
        {
            "$lookup": {
                "from": "predictions",
                "localField": "ticket_id",
                "foreignField": "ticket_id",
                "as": "prediksi",
            }
        },
        {"$unwind": {"path": "$prediksi", "preserveNullAndEmptyArrays": True}},
        {
            "$project": {
                "_id": 0,
                "ticket_id": 1,
                "pelapor_dummy": 1,
                "kecamatan": 1,
                "teks_pengaduan": 1,
                "status_tindak_lanjut": 1,
                "created_at": 1,
                "durasi_penyelesaian_jam": 1,
                "kategori_prediksi": "$prediksi.kategori_prediksi",
                "opd_tujuan": "$prediksi.opd_tujuan",
                "confidence_score": "$prediksi.confidence_score",
                "tingkat_urgensi": "$prediksi.tingkat_urgensi",
            }
        },
    ]

    match_filter: Dict[str, Any] = {}
    if kategori:
        match_filter["kategori_prediksi"] = kategori
    if status:
        match_filter["status_tindak_lanjut"] = status
    if match_filter:
        pipeline.append({"$match": match_filter})

    pipeline.append({"$limit": limit})
    items = list(complaints_col.aggregate(pipeline))
    return {"total": len(items), "items": items}


@app.patch("/api/v1/complaints/{ticket_id}/status")
def update_complaint_status(ticket_id: str, payload: StatusUpdateRequest) -> Dict[str, Any]:
    existing = complaints_col.find_one({"ticket_id": ticket_id})
    if not existing:
        raise HTTPException(status_code=404, detail="Tiket pengaduan tidak ditemukan.")

    update_fields: Dict[str, Any] = {"status_tindak_lanjut": payload.status_tindak_lanjut}
    if payload.status_tindak_lanjut == "Selesai":
        created_dt = datetime.fromisoformat(existing["created_at"])
        now_dt = datetime.now(timezone.utc)
        hours_diff = max(round((now_dt - created_dt).total_seconds() / 3600, 2), 0.1)
        update_fields["resolved_at"] = now_dt.isoformat()
        update_fields["durasi_penyelesaian_jam"] = hours_diff

    complaints_col.update_one({"ticket_id": ticket_id}, {"$set": update_fields})
    return {"message": f"Status tiket {ticket_id} diperbarui menjadi '{payload.status_tindak_lanjut}'."}


@app.get("/api/v1/dashboard/stats")
def get_dashboard_statistics() -> Dict[str, Any]:
    total_aduan = complaints_col.count_documents({})
    total_tinggi = predictions_col.count_documents({"tingkat_urgensi": "Tinggi"})
    total_selesai = complaints_col.count_documents({"status_tindak_lanjut": "Selesai"})

    by_category = list(
        predictions_col.aggregate([
            {"$group": {"_id": "$kategori_prediksi", "jumlah": {"$sum": 1}}},
            {"$sort": {"jumlah": -1}},
        ])
    )

    by_district = list(
        complaints_col.aggregate([
            {"$group": {"_id": "$kecamatan", "jumlah": {"$sum": 1}}},
            {"$sort": {"jumlah": -1}},
        ])
    )

    avg_res = list(
        complaints_col.aggregate([
            {"$match": {"status_tindak_lanjut": "Selesai", "durasi_penyelesaian_jam": {"$ne": None}}},
            {"$group": {"_id": None, "rata_rata_jam": {"$avg": "$durasi_penyelesaian_jam"}}},
        ])
    )
    avg_hours = round(avg_res[0]["rata_rata_jam"], 2) if avg_res else 0.0

    top_kat = by_category[0]["_id"] if by_category else "Belum ada data"
    top_kec = by_district[0]["_id"] if by_district else "Belum ada data"
    rekomendasi = (
        f"Prioritaskan koordinasi lapangan dengan OPD terkait kategori '{top_kat}' "
        f"terutama di wilayah {top_kec}. Terdapat {total_tinggi} laporan berstatus urgensi Tinggi "
        f"yang memerlukan respons cepat."
        if total_aduan > 0
        else "Belum ada pengaduan masuk. Silakan kirim laporan uji coba melalui formulir pengaduan."
    )

    return {
        "ringkasan": {
            "total_aduan": total_aduan,
            "urgensi_tinggi": total_tinggi,
            "tiket_selesai": total_selesai,
            "rata_rata_penyelesaian_jam": avg_hours,
        },
        "per_kategori": [{"kategori": x["_id"], "jumlah": x["jumlah"]} for x in by_category],
        "per_kecamatan": [{"kecamatan": x["_id"], "jumlah": x["jumlah"]} for x in by_district],
        "rekomendasi_keputusan": rekomendasi,
    }