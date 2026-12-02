import os
import time
import numpy as np
import cohere

client = cohere.ClientV2(api_key=os.getenv("COHERE_API_KEY"))

EMBED_MODEL = "embed-english-v3.0"
EMBED_DIM = 1024
BATCH_SIZE = 90
MAX_RETRIES = 3


def embed_texts(texts: list[str], task_type: str = "search_document") -> np.ndarray:
    """Embed a list of texts in batches with retry logic."""
    all_embeddings = []

    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                response = client.embed(
                    texts=batch,
                    model=EMBED_MODEL,
                    input_type=task_type,
                    embedding_types=["float"],
                )
                all_embeddings.extend(response.embeddings.float_)
                time.sleep(0.2)  # stay under rate limit
                break
            except cohere.TooManyRequestsError:
                wait = 2 ** attempt
                print(f"[Embedder] Rate limited — waiting {wait}s (attempt {attempt})")
                time.sleep(wait)
                if attempt == MAX_RETRIES:
                    all_embeddings.extend([[0.0] * EMBED_DIM] * len(batch))
            except Exception as e:
                print(f"[Embedder] Error on batch {i // BATCH_SIZE}: {e}")
                if attempt == MAX_RETRIES:
                    # Use zero vectors as a last resort so we don't crash
                    all_embeddings.extend([[0.0] * EMBED_DIM] * len(batch))

    return np.array(all_embeddings, dtype="float32")


def embed_query(query: str) -> np.ndarray:
    """Embed a single query string."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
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
            print(f"[Embedder] Query embedding error: {e}")
            break
    # Fallback: zero vector
    return np.zeros((1, EMBED_DIM), dtype="float32")
