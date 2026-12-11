
import os
import numpy as np
import pandas as pd

from groq import Groq
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()

# ==========================================
# 1. Initialize clients and models
# ==========================================

client = Groq(api_key=os.environ["GROQ_API_KEY"])

EMBEDDING_MODEL = "BAAI/bge-m3"
GENERATION_MODEL = "openai/gpt-oss-120b"

embedding_model = SentenceTransformer(EMBEDDING_MODEL)


# ==========================================
# 2. Load CSV records
# ==========================================

def load_csv_records(csv_path: str) -> list[dict]:

    df = pd.read_csv(csv_path)

    required_cols = {"description_raw", "solution"}

    if not required_cols.issubset(df.columns):
        raise ValueError(
            f"CSV must contain: {required_cols}"
        )

    df = df.dropna(
        subset=["description_raw", "solution"]
    ).copy()

    records = []

    for idx, row in df.iterrows():

        desc = str(row["description_raw"]).strip()
        sol = str(row["solution"]).strip()

        if desc and sol:

            records.append({
                "row_index": int(idx),
                "description_raw": desc,
                "solution": sol,
                "document_text": (
                    f"Description: {desc}\n"
                    f"Solution: {sol}"
                )
            })

    return records


# ==========================================
# 3. Generate embeddings
# ==========================================

def embed_texts(
    texts: list[str],
    batch_size: int = 32
) -> np.ndarray:

    embeddings = embedding_model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    return embeddings.astype(np.float32)


# ==========================================
# 4. Cache embeddings
# ==========================================

def get_or_build_embeddings(
    records: list[dict],
    cache_path: str = "bge_m3_embeddings.npy"
) -> np.ndarray:

    if os.path.exists(cache_path):

        cached = np.load(cache_path)

        if cached.shape[0] == len(records):
            return cached


    doc_texts = [
        record["document_text"]
        for record in records
    ]

    embeddings = embed_texts(doc_texts)

    np.save(cache_path, embeddings)


    return embeddings


# ==========================================
# 5. Retrieve relevant cases
# ==========================================

def retrieve_top_rows(
    query: str,
    records: list[dict],
    doc_embeddings: np.ndarray,
    k: int = 3
):

    query_vec = embed_texts([query])[0]

    # Both document and query vectors are normalized.
    # Therefore, dot product = cosine similarity.

    scores = doc_embeddings @ query_vec

    top_k = min(k, len(records))

    top_indices = np.argsort(scores)[::-1][:top_k]

    return [
        (records[i], float(scores[i]))
        for i in top_indices
    ]


# ==========================================
# 6. Generate answer using Groq
# ==========================================

def answer_from_csv(
    query: str,
    records: list[dict],
    doc_embeddings: np.ndarray
) -> str:

    matches = retrieve_top_rows(
        query,
        records,
        doc_embeddings,
        k=3
    )

    context_block = "\n\n---\n\n".join(

        f"Case #{idx + 1} "
        f"(Row {rec['row_index']}, "
        f"score={score:.3f})\n"

        f"Description: {rec['description_raw']}\n"
        f"Solution: {rec['solution']}"

        for idx, (rec, score) in enumerate(matches)
    )

    prompt = f"""
You are a technical support assistant.

Your task is to help users resolve technical issues.

IMPORTANT RULES:

1. Use ONLY the provided cases as your source of information.
2. Do not invent solutions or technical procedures.
3. Explain the relevant solution clearly.
4. Cite the case number and original CSV row index.
5. If none of the retrieved cases are relevant,
   explicitly say that no matching solution was found.
6. If the provided information is insufficient,
   acknowledge that limitation.

RETRIEVED CASES:

{context_block}

USER ISSUE:

{query}

Provide a clear and helpful answer.
"""

    response = client.chat.completions.create(

        model=GENERATION_MODEL,

        messages=[
            {
                "role": "system",
                "content": (
                    "You are a reliable technical "
                    "support assistant. Never invent "
                    "information."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],

        temperature=0.2,
        max_completion_tokens=1024
    )

    return response.choices[0].message.content or ""


# ==========================================
# 7. Main
# ==========================================

if __name__ == "__main__":

    csv_file = "complaints_with_solutions.csv"

    records = load_csv_records(csv_file)


    doc_embeddings = get_or_build_embeddings(
        records,
        cache_path="bge_m3_embeddings.npy"
    )

    user_query = (
        "Users get a 504 timeout when exporting "
        "large reports"
    )


    reply = answer_from_csv(
        user_query,
        records,
        doc_embeddings
    )


    print(reply)
