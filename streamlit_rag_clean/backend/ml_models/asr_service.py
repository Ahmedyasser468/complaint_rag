"""asr_service.py - Speech-to-Text for the Arabic ITSM Complaint Intelligence System.

Converts a spoken IT complaint (Egyptian Arabic + English IT terms) into text using the
Groq cloud API (Whisper Large V3). Nothing runs locally and no model weights are downloaded.
This module ONLY does speech-to-text; sentiment / urgency / department logic lives elsewhere.

Requirements : pip install groq
Environment  : GROQ_API_KEY   (required)
               ASR_MODEL      (optional, default "whisper-large-v3")

Language     : language="ar" is the default (Egyptian complaints with English IT terms).
               Pass language=None only if the recording language is truly unknown.
Quick test   : python asr_service.py path/to/complaint.m4a
"""
from __future__ import annotations

import io
import logging
import os
import re
from pathlib import Path
from typing import Optional

from groq import (
    APIConnectionError,
    APIStatusError,
    AuthenticationError,
    BadRequestError,
    Groq,
    GroqError,
    RateLimitError,
)

__all__ = [
    "transcribe_audio",
    "clean_transcription",
    "ASRError",
    "ASRConfigError",
    "InvalidAudioError",
    "TranscriptionAPIError",
    "RateLimitedError",
    "DEFAULT_MODEL",
    "IT_HINT_PROMPT",
]

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "whisper-large-v3"          # alternative: "whisper-large-v3-turbo"
# Formats listed in Groq's Speech-to-Text docs.
SUPPORTED_EXTENSIONS = {".flac", ".mp3", ".mp4", ".mpeg", ".mpga", ".m4a", ".ogg", ".wav", ".webm"}
MAX_BYTES = 25 * 1024 * 1024                # free-tier upload limit (dev tier: 100 MB)
REQUEST_TIMEOUT_S = 60.0

# ---------------------------------------------------------------------------
# Shared transcription logic. This block is IDENTICAL in the notebook (Section 5)
# and in asr_service.py (Section 9). It never translates and never guesses words.
# ---------------------------------------------------------------------------
# Whisper treats `prompt` as text that came BEFORE the audio - it is a style/spelling hint,
# not an instruction. So: (1) the term list comes first, (2) the text that sits right before
# the audio is a natural Egyptian-Arabic sentence with Latin-script terms inside it.
# The sample sentence deliberately does not reuse words from the test recordings.
_PROMPT_SAMPLE = (
    "أنا عندي مشكلة في الـ Wi-Fi، والـ VPN مش بيشتغل، "
    "ومحتاج أعمل Update للـ Windows، وكل ما أفتح الـ Browser بيطلع لي Error."
)
IT_HINT_PROMPT = (
    "Outlook, Microsoft Teams, VPN, Wi-Fi, Server, Network, Internet, Windows, Login, "
    "Password, Email, Emails, Error, Account, Application, Update, Download, Upload, "
    "Browser, System. " + _PROMPT_SAMPLE
)

# Arabic-script spellings of English IT terms that are unambiguous (they are not real Arabic
# words). Alef variants (ا أ إ آ) are matched automatically. "نت"/"انترنت" -> Internet was added on
# the user's request (Egyptian speakers say "النت"). Deliberately NOT included: "سيستم" and anything
# that is also a real Arabic word.
_TERM_RULES = [
    (["مايكروسوفت تيمز", "مايكروسوفت تيمس", "ميكروسوفت تيمز", "ميكروسوفت تيمس"], "Microsoft Teams"),
    (["اوتلوك", "اوتلك", "اوت لوك"], "Outlook"),
    (["في بي ان"], "VPN"),
    (["واي فاي", "وايفاي", "واي-فاي"], "Wi-Fi"),
    (["سيرفر", "سرفر"], "Server"),
    (["نتورك", "نيتورك"], "Network"),
    (["انترنت", "نت"], "Internet"),
    (["ويندوز", "وندوز"], "Windows"),
    (["لوجن", "لوجين", "لوغن", "لوغين", "لوج ان"], "Login"),
    (["باسورد", "باسوورد"], "Password"),
    (["ايميلز", "ايميلس"], "Emails"),
    (["ايميل"], "Email"),
    (["ايرور", "ارور"], "Error"),
    (["اكاونت", "اكونت"], "Account"),
    (["ابليكيشن", "ابلكيشن"], "Application"),
    (["ابديت"], "Update"),
    (["داونلود", "دوانلود"], "Download"),
    (["ابلود"], "Upload"),
    (["براوزر", "بروزر"], "Browser"),
]


def _build_term_pattern(variants):
    parts = []
    for v in variants:
        p = re.escape(v).replace(r"\ ", r"\s+")
        p = re.sub("[اأإآ]", "[اأإآ]", p)
        parts.append(p)
    # whole word only; optional Arabic definite-article prefix (ال / بال / وال / فال)
    return re.compile(
        r"(?<![\u0600-\u06FF])(?P<pre>(?:[وفب]?ال)?)(?:" + "|".join(parts) + r")(?![\u0600-\u06FF])"
    )


_COMPILED_TERM_RULES = [(_build_term_pattern(v), en) for v, en in _TERM_RULES]


def normalize_it_terms(text: str) -> str:
    """Rewrite known Arabic-letter spellings of English IT terms into Latin script.
    'في الأوتلوك' -> 'في الـ Outlook'. Only the whole-word spellings listed in _TERM_RULES are
    touched; real Arabic words (e.g. أبعد) and unknown words are never changed."""
    for pattern, english in _COMPILED_TERM_RULES:
        text = pattern.sub(
            lambda m, en=english: (m.group("pre") + "ـ " + en) if m.group("pre") else en, text
        )
    return text


def strip_prompt_echo(text: str) -> str:
    """Whisper sometimes copies the prompt into the output on very short/quiet audio. Remove
    only an EXACT copy of our own sample sentence (we wrote it, so it cannot be speech)."""
    return " ".join(text.replace(_PROMPT_SAMPLE, " ").split())


def remove_exact_duplicate_sentences(text: str, min_words: int = 3) -> str:
    """Remove CONSECUTIVE, EXACTLY identical sentences (Whisper repetition loops).
    Sentences shorter than `min_words` words are kept, so real emphasis ("لا. لا.") survives."""
    sentences = re.split(r"(?<=[.!?؟])\s+", text.strip())
    cleaned = []
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if cleaned and sentence == cleaned[-1] and len(sentence.split()) >= min_words:
            continue
        cleaned.append(sentence)
    return " ".join(cleaned)


def clean_transcription(text: str, normalize_terms: bool = True) -> str:
    """Safe post-processing: whitespace -> drop prompt echo -> (optional) Latin IT terms ->
    drop consecutive exact duplicate sentences. No translation, no guessed words."""
    text = " ".join((text or "").split())
    text = strip_prompt_echo(text)
    if normalize_terms:
        text = normalize_it_terms(text)
    return remove_exact_duplicate_sentences(text)


# --------------------------------------------------------------------------- errors
class ASRError(Exception):
    """Base class for all ASR errors."""


class ASRConfigError(ASRError):
    """Missing / invalid configuration (e.g. GROQ_API_KEY missing or rejected)."""


class InvalidAudioError(ASRError):
    """Audio input is missing, empty, too large or in an unsupported format."""


class TranscriptionAPIError(ASRError):
    """The Groq API call failed (network, server, quota...)."""

    def __init__(self, message: str, status_code: Optional[int] = None):
        super().__init__(message)
        self.status_code = status_code


class RateLimitedError(TranscriptionAPIError):
    """Free-tier rate limit hit (HTTP 429). Retry later; see `retry_after` (seconds, may be None)."""

    def __init__(self, message: str, retry_after: Optional[float] = None):
        super().__init__(message, status_code=429)
        self.retry_after = retry_after


# --------------------------------------------------------------------------- client
_client: Optional[Groq] = None
_client_key: Optional[str] = None


def _get_client() -> Groq:
    """Create (once) and return the Groq client. The key is read from the environment only."""
    global _client, _client_key
    key = (os.getenv("GROQ_API_KEY") or "").strip()
    if not key:
        raise ASRConfigError("Environment variable GROQ_API_KEY is not set.")
    if _client is None or key != _client_key:
        _client = Groq(api_key=key, timeout=REQUEST_TIMEOUT_S, max_retries=2)  # SDK retries 429/5xx
        _client_key = key
    return _client


def _scrub(message: str) -> str:
    """Make sure an error message can never contain the API key."""
    key = os.getenv("GROQ_API_KEY") or ""
    return message.replace(key, "***") if key else message


# --------------------------------------------------------------------------- input handling
def _read_audio(audio_file, filename: Optional[str]):
    """Return (filename, bytes) from a path, bytes, or file-like object (UploadFile / FileStorage / open file)."""
    if isinstance(audio_file, (str, Path)):
        path = Path(audio_file)
        if not path.is_file():
            raise InvalidAudioError(f"Audio file not found: {path.name}")
        if path.stat().st_size > MAX_BYTES:
            raise InvalidAudioError("Audio file exceeds the 25 MB free-tier limit.")
        return filename or path.name, path.read_bytes()

    if isinstance(audio_file, (bytes, bytearray)):
        if not filename:
            raise InvalidAudioError("When passing raw bytes, 'filename' (with extension) is required.")
        return filename, bytes(audio_file)

    # FastAPI UploadFile -> .file ; Flask FileStorage -> .stream ; open file / BytesIO -> itself
    name = filename or getattr(audio_file, "filename", None) or getattr(audio_file, "name", None)
    stream = getattr(audio_file, "file", None) or getattr(audio_file, "stream", None) or audio_file
    if not hasattr(stream, "read"):
        raise InvalidAudioError("Unsupported input type: expected a path, bytes or a file-like object.")
    if hasattr(stream, "seek"):
        try:
            stream.seek(0)
        except Exception:  # non-seekable stream: read from the current position
            pass
    data = stream.read(MAX_BYTES + 1)           # never load more than limit + 1 byte into memory
    if not isinstance(name, (str, Path)) or not str(name):
        raise InvalidAudioError("Could not determine the file name/extension; pass 'filename'.")
    return Path(str(name)).name, data


# --------------------------------------------------------------------------- main function
def transcribe_audio(
    audio_file,
    language: Optional[str] = "ar",
    filename: Optional[str] = None,
    model: Optional[str] = None,
    use_hint: bool = True,
    prompt: Optional[str] = None,
    normalize_terms: bool = True,
) -> str:
    """Transcribe one audio complaint and return ONLY the recognised text.

    Args:
        audio_file: path (str/Path), bytes (then pass `filename`), or a file-like object
                    (FastAPI UploadFile, Flask FileStorage, open(...,"rb"), BytesIO + filename).
        language:   "ar" (default) fixes the decoder to Arabic, so Egyptian Arabic stays Arabic and
                    English IT terms can still appear as Latin text. None = Whisper auto-detects ONE
                    language per file (can drift to English on mixed speech) - use only if unknown.
        filename:   file name with extension (required for raw bytes / nameless streams).
        model:      override the model (default: env ASR_MODEL or "whisper-large-v3").
        use_hint:   send the IT-vocabulary prompt (IT_HINT_PROMPT). Ignored if `prompt` is given.
                    The prompt is only a hint to Whisper - it does not guarantee spelling/recognition.
        prompt:     custom vocabulary/style hint (max ~224 tokens).
        normalize_terms: rewrite known Arabic-letter spellings of IT terms (e.g. لوجن -> Login) into
                    Latin script. Safe whole-word rules only; never translates or guesses words.

    Returns:
        str - the transcription. May be "" if no speech was detected.

    Raises:
        InvalidAudioError, ASRConfigError, RateLimitedError, TranscriptionAPIError
    """
    name, data = _read_audio(audio_file, filename)

    ext = Path(name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise InvalidAudioError(f"Unsupported audio format '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}")
    if not data:
        raise InvalidAudioError("Audio file is empty.")
    if len(data) > MAX_BYTES:
        raise InvalidAudioError("Audio file exceeds the 25 MB free-tier limit.")

    kwargs = {
        "file": (name, data),
        "model": model or os.getenv("ASR_MODEL", DEFAULT_MODEL),
        "response_format": "json",
        "temperature": 0.0,
    }
    if language:
        kwargs["language"] = language
    hint = prompt or (IT_HINT_PROMPT if use_hint else None)
    if hint:
        kwargs["prompt"] = hint

    client = _get_client()
    try:
        result = client.audio.transcriptions.create(**kwargs)
    except RateLimitError as exc:
        retry_after = None
        try:
            retry_after = float(exc.response.headers.get("retry-after"))
        except Exception:
            pass
        logger.warning("Groq rate limit hit (retry_after=%s)", retry_after)
        raise RateLimitedError("Groq rate limit reached; please retry later.", retry_after) from exc
    except AuthenticationError as exc:
        raise ASRConfigError("Groq rejected the API key (check GROQ_API_KEY).") from exc
    except BadRequestError as exc:
        raise InvalidAudioError(_scrub(f"Groq could not process this audio: {getattr(exc, 'message', 'bad request')}")) from exc
    except APIStatusError as exc:
        logger.error("Groq API status error %s", exc.status_code)
        raise TranscriptionAPIError(f"Groq API error (HTTP {exc.status_code}).", exc.status_code) from exc
    except APIConnectionError as exc:           # includes timeouts
        logger.error("Groq connection error: %s", type(exc).__name__)
        raise TranscriptionAPIError("Could not reach the Groq API (network/timeout).") from exc
    except GroqError as exc:
        raise TranscriptionAPIError(_scrub(f"Groq SDK error: {type(exc).__name__}")) from exc

    text = result if isinstance(result, str) else getattr(result, "text", "")
    text = clean_transcription(text or "", normalize_terms=normalize_terms)
    if not text:
        logger.warning("Empty transcription for %s", name)
    return text


if __name__ == "__main__":  # tiny CLI for a quick manual test
    import sys

    if len(sys.argv) != 2:
        sys.exit("usage: python asr_service.py <audio_file>")
    try:
        print(transcribe_audio(sys.argv[1]))
    except ASRError as err:
        sys.exit(f"ASR error: {err}")
