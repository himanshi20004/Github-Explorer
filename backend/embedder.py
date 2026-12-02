import os
import time
import numpy as np
import requests
import cohere

COHERE_API_KEY = os.getenv("COHERE_API_KEY", "")
VOYAGE_API_KEY = os.getenv("VOYAGE_API_KEY", "")
JINA_API_KEY = os.getenv("JINA_API_KEY", "")

# Auto-select code-specialized provider if configured, else Cohere
if VOYAGE_API_KEY:
    EMBED_PROVIDER = "voyage"
    EMBED_MODEL = "voyage-code-2"
    EMBED_DIM = 1536
elif JINA_API_KEY:
    EMBED_PROVIDER = "jina"
    EMBED_MODEL = "jina-embeddings-v2-base-code"
    EMBED_DIM = 768
else:
    EMBED_PROVIDER = "cohere"
    EMBED_MODEL = "embed-english-v3.0"
    EMBED_DIM = 1024

client = cohere.ClientV2(api_key=COHERE_API_KEY) if COHERE_API_KEY else None
BATCH_SIZE = 90
MAX_RETRIES = 3


def _embed_voyage(texts: list[str], input_type: str) -> list[list[float]]:
    resp = requests.post(
        "https://api.voyageai.com/v1/embeddings",
        headers={"Authorization": f"Bearer {VOYAGE_API_KEY}"},
        json={"input": texts, "model": EMBED_MODEL, "input_type": input_type},
        timeout=30,
    )
    resp.raise_for_status()
    return [item["embedding"] for item in resp.json()["data"]]


def _embed_jina(texts: list[str]) -> list[list[float]]:
    resp = requests.post(
        "https://api.jina.ai/v1/embeddings",
        headers={"Authorization": f"Bearer {JINA_API_KEY}"},
        json={"input": texts, "model": EMBED_MODEL},
        timeout=30,
    )
    resp.raise_for_status()
    return [item["embedding"] for item in resp.json()["data"]]


def embed_texts(texts: list[str], task_type: str = "search_document") -> np.ndarray | None:
    """Embed texts in batches with retry logic. Returns None if API is unavailable (triggers BM25 fallback)."""
    if not texts:
        return np.zeros((0, EMBED_DIM), dtype="float32")

    if EMBED_PROVIDER == "cohere" and not client:
        print("[Embedder] No COHERE_API_KEY configured — using BM25-only mode")
        return None

    all_embeddings: list[list[float]] = []

    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        success = False
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                if EMBED_PROVIDER == "voyage":
                    vecs = _embed_voyage(batch, "document")
                elif EMBED_PROVIDER == "jina":
                    vecs = _embed_jina(batch)
                else:
                    response = client.embed(
                        texts=batch,
                        model=EMBED_MODEL,
                        input_type=task_type,
                        embedding_types=["float"],
                    )
                    vecs = response.embeddings.float_
                all_embeddings.extend(vecs)
                time.sleep(0.2)
                success = True
                break
            except cohere.TooManyRequestsError:
                wait = 2 ** attempt
                print(f"[Embedder] Rate limited — waiting {wait}s (attempt {attempt})")
                time.sleep(wait)
            except Exception as e:
                print(f"[Embedder] Error on batch {i // BATCH_SIZE} ({EMBED_PROVIDER}): {e}")
                if attempt < MAX_RETRIES:
                    time.sleep(1.5 * attempt)

        if not success:
            print("[Embedder] Embedding API exhausted — falling back to BM25-only mode")
            return None

    return np.array(all_embeddings, dtype="float32")


def embed_query(query: str) -> np.ndarray | None:
    """Embed a single query string. Returns None on failure so search degrades to BM25."""
    if EMBED_PROVIDER == "cohere" and not client:
        return None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            if EMBED_PROVIDER == "voyage":
                vecs = _embed_voyage([query], "query")
                return np.array(vecs[0], dtype="float32").reshape(1, -1)
            if EMBED_PROVIDER == "jina":
                vecs = _embed_jina([query])
                return np.array(vecs[0], dtype="float32").reshape(1, -1)
            response = client.embed(
                texts=[query],
                model=EMBED_MODEL,
                input_type="search_query",
                embedding_types=["float"],
            )
            return np.array(response.embeddings.float_[0], dtype="float32").reshape(1, -1)
        except cohere.TooManyRequestsError:
            wait = 2 ** attempt
            print(f"[Embedder] Rate limited on query — waiting {wait}s")
            time.sleep(wait)
        except Exception as e:
            print(f"[Embedder] Query embedding error ({EMBED_PROVIDER}): {e}")
            break
    return None
