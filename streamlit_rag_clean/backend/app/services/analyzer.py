"""
Complaint analysis: department + sentiment + urgency.

  department -> LLM classifier (ml_models/department_llm.py)       real if GROQ_API_KEY is set
  sentiment  -> MARBERT (ml_models/asr_sentiment.py)               real if the saved model folder exists
  urgency    -> zero-shot mDeBERTa (ml_models/urgency_zero_shot.py) real unless URGENCY_MODE=rule
                (the keyword rule below is the fallback if the model cannot load)

Any part whose model is not available uses a mock, so the backend always runs.
"""
import logging
import os
import threading
import time

from app.schemas import AnalysisResult

log = logging.getLogger(__name__)

_dept_clf = None
_sent = None
_urg = None
STATUS = {"department": "mock", "sentiment": "mock", "urgency": "rule"}


# ---------------------------------------------------------------------------
# PII masking: the notebook's mask_pii (same patterns), used before any model
# ---------------------------------------------------------------------------
def mask_pii(text: str) -> str:
    _load_sentiment()
    if _sent is not None:
        return _sent.mask_pii(text)[0]
    import re

    from app.services._pii_fallback import PII_PATTERNS

    for token, pattern in PII_PATTERNS.items():
        text = re.sub(pattern, token, text)
    return text


# ---------------------------------------------------------------------------
# Loading (once)
# ---------------------------------------------------------------------------
def _load_department():
    global _dept_clf
    if _dept_clf is not None or not os.getenv("GROQ_API_KEY"):
        return
    try:
        from ml_models.department_llm import DepartmentClassifier

        model = os.getenv("LLM_MODEL", "openai/gpt-oss-20b")
        _dept_clf = DepartmentClassifier(
            api_key=os.environ["GROQ_API_KEY"],
            model=model,
            rpm=int(os.getenv("LLM_RPM", "10")),
            max_calls_per_day=int(os.getenv("LLM_MAX_CALLS_PER_DAY", "500")),
        )
        STATUS["department"] = f"llm ({model})"
    except Exception as e:
        log.warning("Department: LLM unavailable (%s). Using mock.", e)


def _load_sentiment():
    global _sent
    if _sent is not None:
        return
    model_dir = os.getenv("SENTIMENT_MODEL_DIR", "ml_models/sentiment_model")
    if not os.path.isfile(os.path.join(model_dir, "config.json")):
        return
    try:
        from ml_models import asr_sentiment

        asr_sentiment.predict_sentiment("تجربة")      # load MARBERT now, so the first complaint is not slow
        _sent = asr_sentiment
        STATUS["sentiment"] = "MARBERT"
    except Exception as e:
        log.warning("Sentiment: model unavailable (%s). Using mock.", e)


def _load_urgency():
    global _urg
    if _urg is not None or os.getenv("URGENCY_MODE", "auto") == "rule":
        return
    try:
        from ml_models import urgency_zero_shot

        urgency_zero_shot.predict_urgency("تجربة")   # load mDeBERTa now (downloads ~1 GB the first time)
        _urg = urgency_zero_shot
        STATUS["urgency"] = "zero-shot (mDeBERTa)"
    except Exception as e:
        log.warning("Urgency: zero-shot model unavailable (%s). Using rule.", e)


def load_models():
    """Called once at server startup."""
    _load_department()
    _load_sentiment()
    _load_urgency()
    return STATUS


# ---------------------------------------------------------------------------
# Main function used by the pipeline
# ---------------------------------------------------------------------------
# per-request timings of the last analyze() call in this thread (printed by the pipeline)
_timing = threading.local()


def last_timings() -> dict:
    return getattr(_timing, "value", {})


def analyze(text: str) -> AnalysisResult:
    """`text` must already be PII-masked."""
    load_models()
    times = {}
    t0 = time.perf_counter()

    # department
    if _dept_clf is not None:
        retries_before = _dept_clf.stats.get("retries", 0)
        d = _dept_clf.classify(text)
        retries = _dept_clf.stats.get("retries", 0) - retries_before
        if retries:
            times["dept_retries"] = retries
        department, needs_review = d["department"], d["needs_review"]
        review_reason = d["error"] or (d["reason"] if needs_review else None)
    else:
        department, needs_review, review_reason = _mock_department(text), False, None
    times["dept"] = time.perf_counter() - t0
    t0 = time.perf_counter()

    # sentiment
    if _sent is not None:
        s = _sent.predict_sentiment(text)
        sentiment, sentiment_score = s["label"], s["score"]
    else:
        sentiment, sentiment_score = _mock_sentiment(text), None
    times["sent"] = time.perf_counter() - t0
    t0 = time.perf_counter()

    urgency = _urg.predict_urgency(text)["label"] if _urg is not None else _urgency(text, sentiment, department)
    times["urg"] = time.perf_counter() - t0
    _timing.value = times

    return AnalysisResult(
        department=department,
        sentiment=sentiment,
        sentiment_score=sentiment_score,
        urgency=urgency,
        needs_review=needs_review,
        review_reason=review_reason,
        model_version=f"dept:{STATUS['department']} | sent:{STATUS['sentiment']} | urg:{STATUS['urgency']}",
    )


# ---------------------------------------------------------------------------
# Urgency fallback rule (used only when the zero-shot model is off or cannot load)
# ---------------------------------------------------------------------------
_URGENT_WORDS = ["حالا", "فورا", "ضروري", "عاجل", "واقف", "الشغل واقف", "urgent", "asap", "immediately"]


def _urgency(text: str, sentiment: str, department: str) -> str:
    t = text.lower()
    if any(w in t for w in _URGENT_WORDS):
        return "critical"
    if department == "Security Team":
        return "high"
    if sentiment == "negative":
        return "medium"
    return "low"


# ---------------------------------------------------------------------------
# Mocks (used only when a real model is not available)
# ---------------------------------------------------------------------------
_DEPT_KEYWORDS = {
    "Network Team": ["النت", "انترنت", "الانترنت", "واي فاي", "wifi", "vpn", "راوتر", "router"],
    "Hardware Support": ["لابتوب", "اللابتوب", "طابعة", "الطابعة", "شاشة", "الشاشة", "كيبورد", "printer", "laptop"],
    "Application Support": ["outlook", "teams", "excel", "erp", "برنامج", "error"],
    "Access Management": ["باسورد", "الباسورد", "password", "حساب", "اكونت", "صلاحية"],
    "Security Team": ["مشبوه", "فيرس", "فيروس", "اختراق", "phishing", "virus", "hack"],
    "Service Desk": ["عايز اطلب", "تنصيب", "تثبيت", "install"],
}
_NEGATIVE = ["مش", "محدش", "بايظ", "واقف", "فاصل", "مش معقول", "زفت", "وحش", "bad", "not working"]
_POSITIVE = ["شكرا", "ممتاز", "اتحلت", "thanks", "great"]


def _mock_department(text: str) -> str:
    t = text.lower()
    return next((d for d, words in _DEPT_KEYWORDS.items() if any(w in t for w in words)), "Unknown")


def _mock_sentiment(text: str) -> str:
    t = text.lower()
    neg, pos = sum(w in t for w in _NEGATIVE), sum(w in t for w in _POSITIVE)
    return "negative" if neg > pos else "positive" if pos > neg else "neutral"
