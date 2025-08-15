
import os
import glob
import numpy as np
from typing import List, Dict, Any, Tuple
from sentence_transformers import SentenceTransformer
import faiss

# Embedding model (384-dim for all-MiniLM-L6-v2)
MODEL_NAME = "all-MiniLM-L6-v2"

class VectorStore:
    def __init__(self, data_path: str = "backend/data", model_name: str = MODEL_NAME):
        self.data_path = data_path
        self.model = SentenceTransformer(model_name)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        self.index = faiss.IndexFlatL2(self.embedding_dim)
        self.chunks: List[str] = []
        self.metadatas: List[Dict[str, Any]] = []
        self._build()

    def _read_files(self) -> List[Tuple[str, str]]:
        """Return list of (source, content) from .txt files."""
        items = []
        for fp in glob.glob(os.path.join(self.data_path, "*.txt")):
            try:
                with open(fp, "r", encoding="utf-8") as f:
                    items.append((os.path.basename(fp), f.read()))
            except Exception:
                pass
        return items

    def _chunk_text(self, text: str, source: str, chunk_size: int = 600, overlap: int = 80) -> None:
        """Naive chunker by characters to keep it simple and robust."""
        start = 0
        n = len(text)
        while start < n:
            end = min(start + chunk_size, n)
            chunk = text[start:end].strip()
            if chunk:
                self.chunks.append(chunk)
                self.metadatas.append({"source": source})
            start = end - overlap if end - overlap > 0 else end

    def _build(self) -> None:
        """Load files, chunk, embed, add to FAISS."""
        pairs = self._read_files()
        for source, content in pairs:
            self._chunk_text(content, source)

        if not self.chunks:
            # Ensure index has at least one vector to avoid empty search errors
            dummy = np.zeros((1, self.embedding_dim), dtype="float32")
            self.index.add(dummy)
            self.chunks.append("No data available.")
            self.metadatas.append({"source": "N/A"})
            return

        vectors = self.model.encode(self.chunks, convert_to_numpy=True).astype("float32")
        self.index.add(vectors)

    def search(self, query: str, top_k: int = 4) -> List[Dict[str, Any]]:
        """Return top_k chunks with metadata and distances."""
        q = self.model.encode([query], convert_to_numpy=True).astype("float32")
        D, I = self.index.search(q, top_k)
        results = []
        for rank, idx in enumerate(I[0]):
            meta = self.metadatas[idx] if idx < len(self.metadatas) else {"source": "N/A"}
            text = self.chunks[idx] if idx < len(self.chunks) else ""
            results.append({"rank": rank + 1, "text": text, "metadata": meta, "distance": float(D[0][rank])})
        return results
