"""Single entry point for Streamlit Community Cloud.

It starts the FastAPI backend inside the same container (one time), waits until it is
healthy, and then runs the unchanged dashboard from ./frontend.
"""
import os
import runpy
import subprocess
import sys
import time
import urllib.request

import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
BACKEND_DIR = os.path.join(ROOT, "backend")
FRONT_DIR = os.path.join(ROOT, "frontend")
PORT = 8000
API = f"http://127.0.0.1:{PORT}"
DEFAULT_MODEL_REPO = "Hanenosama/complaint-sentiment-model"

# set_page_config must be the first Streamlit call. Call it here once,
# then turn the dashboard's own call into a no-op.
if not hasattr(st, "_orig_set_page_config"):
    st._orig_set_page_config = st.set_page_config
st._orig_set_page_config(page_title="Complaint Intelligence Dashboard", layout="wide")
st.set_page_config = lambda *a, **k: None


def _healthy() -> bool:
    try:
        with urllib.request.urlopen(API + "/health", timeout=3) as r:
            return r.status == 200
    except Exception:
        return False


def _download_model(repo: str) -> None:
    target = os.path.join(BACKEND_DIR, "ml_models", "sentiment_model")
    if os.path.isfile(os.path.join(target, "model.safetensors")) or os.environ.get("SKIP_MODEL_DOWNLOAD"):
        return
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=repo, local_dir=target)


def _download_rag_embeddings(repo: str) -> None:
    """The .npy is ~41 MB (too big for GitHub's web upload), so it lives next to the model on Hugging Face."""
    target = os.path.join(BACKEND_DIR, "ml_models", "rag_data")
    if os.path.isfile(os.path.join(target, "bge_m3_embeddings.npy")) or os.environ.get("SKIP_MODEL_DOWNLOAD"):
        return
    try:
        from huggingface_hub import hf_hub_download

        os.makedirs(target, exist_ok=True)
        hf_hub_download(repo_id=repo, filename="bge_m3_embeddings.npy", local_dir=target)
    except Exception as exc:  # RAG simply stays in mock mode
        print("RAG embeddings not downloaded:", exc, flush=True)


@st.cache_resource(show_spinner="Starting the backend. The first start takes a few minutes...")
def _start_backend():
    env = os.environ.copy()
    for key in ("GROQ_API_KEY", "URGENCY_MODE", "SENTIMENT_REPO", "RAG_DISABLE"):
        try:
            if key in st.secrets:
                env[key] = str(st.secrets[key])
        except Exception:
            pass
    env.setdefault("URGENCY_MODE", "rule")          # keeps memory low (Community Cloud ~2.7 GB)
    env.setdefault("DATABASE_URL", "sqlite:////tmp/complaints.db")
    env.setdefault("UPLOAD_DIR", "/tmp/uploads")

    repo = env.get("SENTIMENT_REPO") or DEFAULT_MODEL_REPO
    _download_model(repo)
    if not env.get("RAG_DISABLE"):          # set RAG_DISABLE = "1" in Secrets to keep RAG as mock (saves RAM)
        _download_rag_embeddings(repo)

    proc = None
    if not _healthy():
        proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(PORT)],
            cwd=BACKEND_DIR,
            env=env,
        )
    deadline = time.time() + 600
    while time.time() < deadline:
        if _healthy():
            return proc
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"The backend stopped with exit code {proc.returncode}. Check the app logs.")
        time.sleep(2)
    raise RuntimeError("The backend did not become ready in time. Check the app logs.")


try:
    _proc = _start_backend()
    if _proc is not None and _proc.poll() is not None:      # it died after the first start -> restart once
        _start_backend.clear()
        _proc = _start_backend()
except Exception as exc:
    st.error(f"Could not start the backend: {exc}")
    st.stop()

os.environ["COMPLAINT_API_URL"] = API
if FRONT_DIR not in sys.path:
    sys.path.insert(0, FRONT_DIR)
runpy.run_path(os.path.join(FRONT_DIR, "app.py"), run_name="__main__")
