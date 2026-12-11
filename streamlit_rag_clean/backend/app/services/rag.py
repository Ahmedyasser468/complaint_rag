"""
RAG (Member 2): complaint text -> suggested solution from similar past tickets.

Real model: ml_models/RAG.py (copied as-is) + ml_models/rag_data/complaints_with_solutions.csv
It is used only when the embeddings file exists (build it once: python scripts/build_rag_index.py).
Otherwise a mock reply is returned, so the backend always runs.
"""
import logging
import os

log = logging.getLogger(__name__)

CSV_PATH = os.getenv("RAG_CSV", "ml_models/rag_data/complaints_with_solutions.csv")
EMB_PATH = os.getenv("RAG_EMBEDDINGS", "ml_models/rag_data/bge_m3_embeddings.npy")

_rag = None
_records = None
_embeddings = None
MODE = "mock"


def load():
    """Load RAG.py, the CSV and the saved embeddings once (called at startup)."""
    global _rag, _records, _embeddings, MODE
    if _rag is not None or os.getenv("RAG_MODE", "auto") == "mock":
        return MODE
    if not os.getenv("GROQ_API_KEY"):
        return MODE
    if not os.path.isfile(EMB_PATH):
        log.warning("RAG: %s not found -> mock. Build it once with: python scripts/build_rag_index.py", EMB_PATH)
        return MODE
    try:
        from ml_models import RAG

        import numpy as np

        records = RAG.load_csv_records(CSV_PATH)
        saved = np.load(EMB_PATH, mmap_mode="r").shape[0]
        if saved != len(records):
            # RAG.get_or_build_embeddings would silently rebuild (hours on a laptop CPU) -> refuse at startup
            log.warning("RAG: %s has %d rows but the CSV has %d cases -> mock. Rebuild the file on Colab "
                        "with the full CSV (see ml_models/README.md).", EMB_PATH, saved, len(records))
            MODE = f"mock (embeddings file has {saved} rows, CSV has {len(records)})"
            return MODE
        embeddings = RAG.get_or_build_embeddings(records, cache_path=EMB_PATH)
        _rag, _records, _embeddings = RAG, records, embeddings
        MODE = f"RAG ({RAG.EMBEDDING_MODEL} + {RAG.GENERATION_MODEL}, {len(records)} cases)"
    except Exception as e:
        log.warning("RAG unavailable (%s). Using mock.", e)
    return MODE


def is_real() -> bool:
    load()
    return _rag is not None


def answer(query: str, department: str | None = None) -> str:
    load()
    if _rag is None:
        return (                                                        # MOCK
            f"شكرًا لتواصلك. تم تحويل شكواك لقسم {department or 'المختص'} "
            "وهيتم التواصل معاك خلال 24 ساعة."
        )
    return _rag.answer_from_csv(query, _records, _embeddings)


def ask(question: str) -> dict:
    """Ask the RAG directly (separate from complaints): answer + the past cases it used."""
    load()
    if _rag is None:
        return {"mode": MODE, "answer": answer(question), "cases": []}
    matches = _rag.retrieve_top_rows(question, _records, _embeddings, k=3)     # same retrieval answer_from_csv uses
    return {
        "mode": MODE,
        "answer": _rag.answer_from_csv(question, _records, _embeddings),
        "cases": [
            {"case": i + 1, "row_index": rec["row_index"], "score": round(score, 3),
             "description": rec["description_raw"], "solution": rec["solution"]}
            for i, (rec, score) in enumerate(matches)
        ],
    }
