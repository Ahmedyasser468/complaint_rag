"""
ASR (Member 1): audio file -> text.

Real model: ml_models/asr_service.py (copied as-is) -> Groq cloud API, Whisper Large V3.
Nothing is downloaded or run locally. Needs GROQ_API_KEY (the same key as the department LLM).
Falls back to a mock if there is no key or ASR_MODE=mock in .env.
"""
import logging
import os
import re

log = logging.getLogger(__name__)

_real = None          # ml_models.asr_service, loaded once
MODE = "mock"

# same limits as asr_service.py (Groq free tier)
SUPPORTED_EXTENSIONS = {".flac", ".mp3", ".mp4", ".mpeg", ".mpga", ".m4a", ".ogg", ".wav", ".webm"}
MAX_MB = 25


class AudioRejected(ValueError):
    """The audio is the user's problem: bad format, corrupt, too big, or no speech in it."""


# A recording counts as speech only if it has at least MIN_LOUD_SECONDS of 30 ms frames louder than
# SILENCE_DB (dB below full scale). A laptop mic in a quiet room sits around -50..-60 dB, speech around -30..-10 dB.
SILENCE_DB = float(os.getenv("ASR_SILENCE_DB", "-40"))
MIN_LOUD_SECONDS = 0.3

# Whisper is known to invent these (YouTube-caption phrases) when the audio is silence or noise.
_HALLUCINATIONS = [
    "شكرا للمشاهدة", "شكراً للمشاهدة", "شكرا على المشاهدة", "شكراً على المشاهدة", "شكرا لكم على المشاهدة",
    "اشتركوا في القناة", "اشترك في القناة", "لا تنسوا الاشتراك", "ترجمة نانسي قنقر", "المترجم للقناة",
    "سبحان الله", "Thank you for watching", "Thanks for watching", "Subtitles by", "Amara.org",
]


def _is_silent(audio_path: str) -> bool:
    """True if the file has (almost) no sound louder than the background. Skipped if PyAV is missing."""
    try:
        import av
        import numpy as np
    except ImportError:
        return False
    try:
        with av.open(audio_path) as container:
            resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
            chunks = []
            for frame in container.decode(audio=0):
                for out in resampler.resample(frame):
                    chunks.append(out.to_ndarray().reshape(-1))
    except Exception:
        return False                       # cannot decode here -> let Groq decide
    if not chunks:
        return True
    samples = np.concatenate(chunks).astype(np.float32) / 32768.0
    frame = 480                            # 30 ms at 16 kHz
    n = len(samples) // frame
    if n == 0:
        return True
    rms = np.sqrt(np.mean(samples[: n * frame].reshape(n, frame) ** 2, axis=1) + 1e-12)
    loud = np.sum(20 * np.log10(rms) > SILENCE_DB)
    return loud * 0.03 < MIN_LOUD_SECONDS


def _only_hallucination(text: str) -> bool:
    """True if, after removing the known invented phrases and punctuation, nothing is left."""
    rest = text
    for phrase in _HALLUCINATIONS:
        rest = rest.replace(phrase, " ")
    return not re.sub(r"[\W_]+", "", rest)


def _load():
    global _real, MODE, SUPPORTED_EXTENSIONS, MAX_MB
    if _real is not None or os.getenv("ASR_MODE", "auto") == "mock":
        return
    if not os.getenv("GROQ_API_KEY"):
        return
    try:
        from ml_models import asr_service

        _real = asr_service
        SUPPORTED_EXTENSIONS = set(asr_service.SUPPORTED_EXTENSIONS)
        MAX_MB = asr_service.MAX_BYTES // (1024 * 1024)
        MODE = f"Groq {os.getenv('ASR_MODEL', asr_service.DEFAULT_MODEL)}"
    except Exception as e:  # groq package missing -> keep the mock
        log.warning("ASR: real model unavailable (%s). Using mock.", e)


def transcribe(audio_path: str) -> str:
    """Returns the transcript. Raises AudioRejected for bad audio; other errors (rate limit,
    network, bad key) are raised as-is so the complaint is kept and sent to Manual Review."""
    _load()
    if _real is None:
        return "النت فاصل من امبارح ومحدش بيرد عليا ده مش معقول"      # MOCK
    if _is_silent(audio_path):               # checked here, so a silent recording never reaches Groq
        raise AudioRejected("no speech detected (the recording is silent)")
    try:
        text = _real.transcribe_audio(audio_path)
    except _real.InvalidAudioError as e:
        raise AudioRejected(str(e)) from e
    if not text or _only_hallucination(text):
        raise AudioRejected("no speech detected")
    return text
