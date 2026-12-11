"""
The full flow for one complaint. This file connects everything:
   (audio -> ASR) -> PII masking -> analyze (department / sentiment / urgency) -> route -> RAG -> save
"""
import logging
import time
from concurrent.futures import ThreadPoolExecutor

from sqlalchemy.orm import Session

from app.models import Complaint
from app.services import analyzer, asr, rag, routing

log = logging.getLogger(__name__)

# The RAG (embedding + a long Groq answer) does not need the analysis result, so it runs at the same time.
_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="rag")


def _timed(fn, *args):
    start = time.perf_counter()
    value = fn(*args)
    return value, time.perf_counter() - start


def process_complaint(db: Session, *, text: str | None = None, audio_path: str | None = None,
                      asr_error: Exception | None = None, asr_seconds: float | None = None) -> Complaint:
    """text = typed complaint, or the transcript when the router already ran ASR on audio_path."""
    source = "audio" if audio_path else "text"
    complaint = Complaint(source=source, text="", audio_path=audio_path, status="received")
    db.add(complaint)
    db.commit()

    started = time.perf_counter()
    times = {"asr": asr_seconds} if asr_seconds is not None else {}
    try:
        if asr_error is not None:
            raise asr_error
        if text is not None:
            raw = text
        else:
            raw, times["asr"] = _timed(asr.transcribe, audio_path)
        complaint.text = analyzer.mask_pii(raw)          # raw text with phone numbers/emails is never stored

        # real RAG ignores the department -> start it now, in parallel with the analysis
        rag_future = _pool.submit(_timed, rag.answer, complaint.text, None) if rag.is_real() else None

        result, times["analyze"] = _timed(analyzer.analyze, complaint.text)
        times.update(analyzer.last_timings())         # dept / sent / urg (+ dept_retries if Groq refused)
        complaint.department = result.department
        complaint.urgency = result.urgency.value
        complaint.sentiment = result.sentiment.value
        complaint.sentiment_score = result.sentiment_score
        complaint.model_version = result.model_version

        for key, value in routing.route(result).items():
            setattr(complaint, key, value)

        if rag_future is not None:
            complaint.suggested_reply, times["rag"] = rag_future.result()
        else:
            complaint.suggested_reply = rag.answer(complaint.text, result.department)
        complaint.status = "routed"
    except Exception as e:
        # A model failing must not lose the complaint: keep it, mark it, send to humans.
        log.exception("Processing failed for complaint %s", complaint.id)
        complaint.status = "failed"
        complaint.assigned_queue = "Manual Review"
        complaint.needs_human_review = True
        complaint.review_reason = f"{type(e).__name__}: {e}"[:500]

    times["total"] = time.perf_counter() - started + (asr_seconds or 0)
    # shown in the server window, so you can see which step is slow
    print(f"Complaint {complaint.id} [{complaint.status}]: "
          + " | ".join(f"{k} {v}" if k == "dept_retries" else f"{k} {v:.1f}s" for k, v in times.items()),
          flush=True)

    db.commit()
    db.refresh(complaint)
    return complaint
