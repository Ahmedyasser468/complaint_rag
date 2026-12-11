"""Endpoints for submitting and viewing complaints."""
import os
import time
import uuid

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Complaint
from app.schemas import ComplaintOut, StatusUpdate, TextComplaintIn
from app.services import asr
from app.services.pipeline import process_complaint

router = APIRouter(prefix="/complaints", tags=["Complaints"])

UPLOAD_DIR = os.getenv("UPLOAD_DIR", "uploads")


@router.post("/text", response_model=ComplaintOut, status_code=201)
def submit_text(payload: TextComplaintIn, db: Session = Depends(get_db)):
    text = payload.text.strip()
    if len(text) < 3:
        raise HTTPException(422, "Complaint text is empty")
    return process_complaint(db, text=text)


@router.post("/audio", response_model=ComplaintOut, status_code=201)
async def submit_audio(file: UploadFile = File(...), db: Session = Depends(get_db)):
    asr._load()                                  # formats + size limit come from asr_service.py
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in asr.SUPPORTED_EXTENSIONS:
        raise HTTPException(415, f"Unsupported audio type. Allowed: {sorted(asr.SUPPORTED_EXTENSIONS)}")

    data = await file.read()
    if not data:
        raise HTTPException(422, "Audio file is empty")
    if len(data) > asr.MAX_MB * 1024 * 1024:
        raise HTTPException(413, f"Audio file larger than {asr.MAX_MB} MB")

    os.makedirs(UPLOAD_DIR, exist_ok=True)
    path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex}{ext}")
    with open(path, "wb") as f:
        f.write(data)

    # Transcribe first: bad audio -> 422 (nothing saved), so the user can record again.
    transcript, asr_error = None, None
    started = time.perf_counter()
    try:
        transcript = await run_in_threadpool(asr.transcribe, path)
    except asr.AudioRejected as e:
        os.remove(path)
        raise HTTPException(422, f"Audio rejected: {e}")
    except Exception as e:                       # Groq down / rate limit: keep the complaint for a human
        asr_error = e

    return await run_in_threadpool(process_complaint, db, text=transcript, audio_path=path, asr_error=asr_error,
                                   asr_seconds=time.perf_counter() - started)


@router.get("", response_model=list[ComplaintOut])
def list_complaints(
    department: str | None = None,
    status: str | None = None,
    limit: int = Query(50, le=500),
    db: Session = Depends(get_db),
):
    q = db.query(Complaint)
    if department:
        q = q.filter(Complaint.department == department)
    if status:
        q = q.filter(Complaint.status == status)
    return q.order_by(Complaint.created_at.desc()).limit(limit).all()


@router.get("/{complaint_id}", response_model=ComplaintOut)
def get_complaint(complaint_id: int, db: Session = Depends(get_db)):
    complaint = db.get(Complaint, complaint_id)
    if not complaint:
        raise HTTPException(404, "Complaint not found")
    return complaint


@router.patch("/{complaint_id}/status", response_model=ComplaintOut)
def update_status(complaint_id: int, payload: StatusUpdate, db: Session = Depends(get_db)):
    complaint = db.get(Complaint, complaint_id)
    if not complaint:
        raise HTTPException(404, "Complaint not found")
    complaint.status = payload.status
    db.commit()
    db.refresh(complaint)
    return complaint
