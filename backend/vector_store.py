import faiss
import numpy as np
from embedder import embed_texts, embed_query, EMBED_DIM


def chunk_file(path: str, content: str, max_chars: int = 4000) -> list[dict]:
    """Split a file into overlapping chunks with line-boundary awareness."""
    chunks = []
    lines = content.split("\n")
    current_chunk: list[str] = []
    current_len = 0

    for line in lines:
        current_chunk.append(line)
        current_len += len(line) + 1

        if current_len >= max_chars:
            chunk_text = "\n".join(current_chunk)
            chunks.append({
                "path": path,
                "content": chunk_text,
                "text": f"File: {path}\n\n{chunk_text}",
            })
            # 15-line overlap to preserve context across chunk boundaries
            current_chunk = current_chunk[-15:]
            current_len = sum(len(l) + 1 for l in current_chunk)

    if current_chunk:
        chunk_text = "\n".join(current_chunk)
        if chunk_text.strip():
            chunks.append({
                "path": path,
                "content": chunk_text,
                "text": f"File: {path}\n\n{chunk_text}",
            })

    return chunks


class RepoVectorStore:
    def __init__(self):
        self.index: faiss.Index | None = None
        self.chunks: list[dict] = []

    def build(self, files: list[dict]) -> None:
        """Chunk all files, embed them, and build a FAISS inner-product index."""
        self.chunks = []
        for f in files:
            self.chunks.extend(chunk_file(f["path"], f["content"]))

        print(f"[VectorStore] Created {len(self.chunks)} chunks from {len(files)} files")
        texts = [c["text"] for c in self.chunks]

        print("[VectorStore] Embedding chunks with Cohere…")
        embeddings = embed_texts(texts)

        # Normalize for cosine similarity via inner product
        faiss.normalize_L2(embeddings)
        self.index = faiss.IndexFlatIP(EMBED_DIM)
        self.index.add(embeddings)
        print(f"[VectorStore] FAISS index built with {self.index.ntotal} vectors")

    def search(self, query: str, k: int = 8) -> list[dict]:
        """Return top-k most relevant chunks for a query."""
        if self.index is None or self.index.ntotal == 0:
            return []
        q_emb = embed_query(query)
        faiss.normalize_L2(q_emb)
        k = min(k, self.index.ntotal)
        distances, indices = self.index.search(q_emb, k)

        results = []
        seen_paths: dict[str, int] = {}  # path -> count of chunks from that file already added
        for idx, dist in zip(indices[0], distances[0]):
            if idx < len(self.chunks):
                chunk = self.chunks[idx]
                # Diversity: allow at most 3 chunks from the same file
                path_count = seen_paths.get(chunk["path"], 0)
                if path_count < 3:
                    seen_paths[chunk["path"]] = path_count + 1
                    results.append({**chunk, "score": float(dist)})
        return results
