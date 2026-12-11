"""
ASR + PII masking + normalization + sentiment, copied from the notebook
"sentiment_with_audio_milestone_final_.ipynb" (Member 1).

The code below is the notebook code AS-IS (cells: PII Removal, Normalization, Audio: Config,
Audio: Upload and Validation, Audio: Transcription, Audio: Connect to the Ticket Pipeline).
Only the backend glue is new, and every such line is marked with  # [backend]:
  - the notebook variables `pii_patterns` / `char_map` are defined here (same values)
  - /content/... paths -> local folders
  - "cpu_whisper_size" was missing from AUDIO_CFG -> added
  - predict_sentiment(): the notebook used the in-memory `ft_trained[best_name]` (MARBERT);
    here the same model is loaded from the folder it was saved to (SENTIMENT_MODEL_DIR).
"""
import os                                                     # [backend]
import torch                                                  # [backend] notebook imported it in the first cell
import pandas as pd                                           # [backend] notebook imported it in the first cell
from transformers import pipeline                             # [backend] notebook imported it in the first cell

# ---------------- notebook cell: PII Removal (patterns only) ----------------
pii_patterns = {
    "EMAIL_ADDR": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
    "URL_LINK":   r"(?:https?://|www\.)\S+",
    "PHONE_NUM":  r"(?<!\d)(?:(?:\+|00)20[\s-]?1[0125]|01[0125])(?:[\s-]?\d){8}(?!\d)",
    "ID_NUM":     r"(?<!\d)\d{14}(?!\d)",
    "IP_ADDR":    r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
}


# ---------------- notebook cell: Normalization (char_map only) ----------------
char_map = str.maketrans({
    "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا",
    "ى": "ي", "ؤ": "و", "ئ": "ي", "ة": "ه",
    "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4",
    "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9",
})


# ---------------- notebook cell: Audio: Config ----------------
import re, json, uuid, shutil
from pathlib import Path
from datetime import datetime, timezone

import av                                   # installed with faster-whisper, used to probe/validate files
from faster_whisper import WhisperModel

AUDIO_CFG = {
    "upload_dir": Path("uploads"),
    "output_dir": Path("transcripts"),
    "allowed_ext": {".wav", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".flac", ".webm", ".mp4", ".wma", ".amr"},
    "max_size_mb": 100,
    "min_duration_s": 0.5,
    "max_duration_s": 30 * 60,
    "allowed_langs": {"ar", "en"},
    "fallback_lang": "ar",          # used when auto-detect returns something other than ar/en
    "min_lang_prob": 0.60,          # below this -> flagged for review
    "whisper_size": "large-v3" if torch.cuda.is_available() else "small",
    # [backend] get_asr() reads this key but the notebook config never defined it -> added with the same CPU size
    "cpu_whisper_size": os.getenv("WHISPER_SIZE", "small"),
}

# ---------------- notebook cell: Audio: Upload and Validation ----------------
class AudioError(ValueError):
    """File rejected by validation (bad format, too big, corrupt, empty ...)."""

def validate_audio(path):
    path = Path(path)
    if not path.is_file():
        raise AudioError("file not found")

    ext = path.suffix.lower()
    if ext not in AUDIO_CFG["allowed_ext"]:
        raise AudioError(f"unsupported format '{ext}'")

    size_mb = path.stat().st_size / 1024 / 1024
    if size_mb == 0:
        raise AudioError("empty file")
    if size_mb > AUDIO_CFG["max_size_mb"]:
        raise AudioError(f"file too large ({size_mb:.1f} MB > {AUDIO_CFG['max_size_mb']} MB)")

    # the extension can lie, so check that the container really decodes and has audio
    try:
        with av.open(str(path)) as container:
            stream = next((s for s in container.streams if s.type == "audio"), None)
            if stream is None:
                raise AudioError("no audio stream in file")
            duration = float(container.duration / av.time_base) if container.duration else None
            codec = stream.codec_context.name
    except AudioError:
        raise
    except Exception as e:
        raise AudioError(f"cannot decode file: {e}")

    if duration is not None:
        if duration < AUDIO_CFG["min_duration_s"]:
            raise AudioError(f"audio too short ({duration:.2f}s)")
        if duration > AUDIO_CFG["max_duration_s"]:
            raise AudioError(f"audio too long ({duration/60:.1f} min)")

    return {"ext": ext, "size_mb": round(size_mb, 3), "duration_s": round(duration, 2) if duration else None, "codec": codec}

def save_upload(src_path):
    info = validate_audio(src_path)
    audio_id = uuid.uuid4().hex[:12]
    AUDIO_CFG["upload_dir"].mkdir(parents=True, exist_ok=True)
    dest = AUDIO_CFG["upload_dir"] / f"{audio_id}{info['ext']}"      # generated name, original name never used as a path
    shutil.copy2(src_path, dest)
    return {"audio_id": audio_id, "stored_path": str(dest), "original_name": Path(src_path).name, **info}

# ---------------- notebook cell: Audio: Transcription ----------------
_asr = {}

def _preload_cuda12_libs():
    """ctranslate2 needs CUDA-12 cuBLAS/cuDNN. If the pip packages exist, load them explicitly (no restart needed)."""
    import ctypes, importlib.util, glob
    for pkg, names in (("nvidia.cublas", ["libcublasLt.so.12", "libcublas.so.12"]), ("nvidia.cudnn", ["libcudnn.so.9"])):
        try:
            spec = importlib.util.find_spec(pkg)
            if not spec or not spec.submodule_search_locations:
                continue
            for loc in spec.submodule_search_locations:
                for name in names:
                    for lib in glob.glob(f"{loc}/lib/{name}*"):
                        ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
                        break
        except Exception:
            pass

def get_asr(force_cpu=False):
    force_cpu = force_cpu or _asr.get("gpu_broken", False)
    key = "cpu" if force_cpu else "gpu_or_cpu"
    if key not in _asr:
        gpu = torch.cuda.is_available() and not force_cpu
        if gpu:
            _preload_cuda12_libs()
        size = AUDIO_CFG["whisper_size"] if gpu else AUDIO_CFG["cpu_whisper_size"]
        _asr[key] = WhisperModel(size, device="cuda" if gpu else "cpu", compute_type="float16" if gpu else "int8")
    return _asr[key]

def load_audio(path, sr=16000):
    """Decode any container/codec to a mono 16 kHz float32 array with the installed `av`.
    (Avoids faster-whisper's own decoder, which needs a newer `av` than Colab ships with.)"""
    import numpy as np
    resampler = av.AudioResampler(format="s16", layout="mono", rate=sr)
    chunks = []

    def collect(out):
        if out is None:
            return
        for f in (out if isinstance(out, (list, tuple)) else [out]):   # old av returns a frame, new av a list
            chunks.append(f.to_ndarray().reshape(-1))

    with av.open(str(path)) as container:
        stream = next(s for s in container.streams if s.type == "audio")
        for frame in container.decode(stream):
            frame.pts = None
            collect(resampler.resample(frame))
        try:
            collect(resampler.resample(None))                          # flush
        except Exception:
            pass

    if not chunks:
        raise AudioError("no audio samples decoded")
    return np.concatenate(chunks).astype(np.float32) / 32768.0

def _transcribe(audio, model):
    def run(lang):
        segs, info = model.transcribe(audio, language=lang, task="transcribe",
                                      vad_filter=True, beam_size=5,
                                      condition_on_previous_text=False)   # avoids repetition loops on long audio
        return list(segs), info

    segments, info = run(None)                       # None = auto-detect
    detected, prob = info.language, float(info.language_probability)
    forced = detected not in AUDIO_CFG["allowed_langs"]
    if forced:
        segments, info = run(AUDIO_CFG["fallback_lang"])

    return {
        "text": " ".join(s.text.strip() for s in segments).strip(),
        "language": AUDIO_CFG["fallback_lang"] if forced else detected,
        "detected_language": detected,
        "language_probability": round(prob, 3),
        "language_forced": forced,
        "segments": [{"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()} for s in segments],
    }

def transcribe_audio(path):
    audio = load_audio(path)
    try:
        return _transcribe(audio, get_asr())
    except RuntimeError as e:
        if "libcu" in str(e) or "cuda" in str(e).lower() or "cudnn" in str(e).lower():
            print(f"GPU libraries for faster-whisper not available ({e}). Falling back to CPU ({AUDIO_CFG['cpu_whisper_size']} model).")
            _asr["gpu_broken"] = True
            return _transcribe(audio, get_asr(force_cpu=True))
        raise

# ---------------- notebook cell: Audio: Connect to the Ticket Pipeline ----------------
def mask_pii(text):
    found = {}
    for token, pattern in pii_patterns.items():
        found[token] = len(re.findall(pattern, text))
        text = re.sub(pattern, token, text)
    return text, {k: v for k, v in found.items() if v}

def normalize_text(texts):
    """Same chain as the Normalization cell, for a list of strings."""
    t = pd.Series(list(texts), dtype="object").str.normalize("NFKC")
    t = t.str.replace("\u0640", "", regex=False)                                   # tatweel
    t = t.str.replace(r"[\u064b-\u065f\u0670]", "", regex=True)                     # diacritics
    t = t.str.translate(char_map)
    t = t.str.replace(r"([\u0621-\u064a])\1{2,}", r"\1\1", regex=True)
    t = t.str.replace(r"([\u0600-\u06ff])([A-Za-z0-9])", r"\1 \2", regex=True)
    t = t.str.replace(r"([A-Za-z0-9])([\u0600-\u06ff])", r"\1 \2", regex=True)
    t = t.str.lower()
    t = t.str.replace(r"[،؟؛,:;!?()\[\]{}\"'«»“”‘’…]+", " ", regex=True)
    t = t.str.replace(r"(?<!\d)\.|\.(?!\d)", " ", regex=True)
    t = t.str.replace(r"\s+", " ", regex=True).str.strip()
    return t.tolist()


# ---------------- [backend] sentiment model loaded from disk ----------------
# Same call as the notebook's predict_sentiment() fine-tuned branch (MARBERT = best_name).
SENTIMENT_MODEL_DIR = os.getenv("SENTIMENT_MODEL_DIR", "ml_models/sentiment_model")   # [backend]
_clf_cache = {}

def predict_sentiment(text_masked, text_norm=None):
    name = "MARBERT"                                                                   # [backend] was best_name
    if name not in _clf_cache:
        _clf_cache[name] = pipeline("text-classification", model=SENTIMENT_MODEL_DIR, tokenizer=SENTIMENT_MODEL_DIR,
                                    device=0 if torch.cuda.is_available() else -1)
    r = _clf_cache[name](text_masked, truncation=True, max_length=128)[0]
    return {"model": name, "label": r["label"], "score": round(float(r["score"]), 4)}
