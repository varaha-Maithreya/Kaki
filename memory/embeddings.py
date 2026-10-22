"""
Text embeddings for the memory pyramid: similar meaning -> nearby vectors, in Telugu and English.

    from memory.embeddings import embed
    vec = embed("నేను రేపు హైదరాబాద్ వెళ్తున్నాను")      # List[float], unit length

Backends (KAKI_EMBED_BACKEND):
  auto (default)          sentence-transformers if installed, otherwise the hashing fallback
  sentence-transformers   a real multilingual model (KAKI_EMBED_MODEL, default
                          intfloat/multilingual-e5-small: ~470 MB, downloaded once on first use;
                          BAAI/bge-m3 is stronger but ~2.2 GB). Optional: pip install sentence-transformers
  hash                    deterministic hashing-trick vectors: no model, no download

The fallback hashes word and character n-gram features with hashlib (never Python's hash(), which is
randomized per process), so the same text gives the same vector in every process and after every
restart. It catches shared words and spellings, not meaning; install sentence-transformers for that.
Vectors from different backends aren't comparable, so cosine similarity of mismatched sizes is 0.
"""

import hashlib
import math
import threading
import unicodedata
from typing import List, Optional

from core.config import get_env

DEFAULT_MODEL = "intfloat/multilingual-e5-small"
HASH_DIM = 384


def _tokens(text: str) -> List[str]:
    """Words made of letters, combining marks and digits. Python's \\w splits Telugu words at their
    vowel signs (category Mc/Mn), so tokens are found by Unicode category instead."""
    out, cur = [], []
    for ch in unicodedata.normalize("NFC", text.lower()):
        if unicodedata.category(ch)[0] in "LMN":
            cur.append(ch)
        elif cur:
            out.append("".join(cur))
            cur = []
    if cur:
        out.append("".join(cur))
    return out


class HashingEmbedder:
    """Feature hashing over words and character 3-grams (which also helps with agglutinative Telugu)."""

    name = "hash"

    def __init__(self, dim: int = HASH_DIM):
        self.dim = dim

    def _features(self, text: str):
        words = _tokens(text)
        for w in words:
            yield "w:" + w, 1.0
            padded = f"<{w}>"
            for i in range(max(1, len(padded) - 2)):
                yield "c:" + padded[i:i + 3], 0.5
        for a, b in zip(words, words[1:]):
            yield f"b:{a} {b}", 0.7

    def embed(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        for feat, weight in self._features(text or ""):
            h = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(h[:4], "little") % self.dim
            vec[idx] += weight if h[4] & 1 else -weight
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm else vec


class SentenceTransformerEmbedder:
    """A sentence-transformers model, loaded lazily on first use."""

    name = "sentence-transformers"

    def __init__(self, model_name: str = DEFAULT_MODEL, device: Optional[str] = None):
        from sentence_transformers import SentenceTransformer   # ImportError -> caller falls back
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)
        self.dim = int(self.model.get_sentence_embedding_dimension() or 0)
        # E5 models are trained with "query: " / "passage: " prefixes; "query: " suits symmetric matching.
        self.prefix = "query: " if "e5" in model_name.lower() else ""

    def embed(self, text: str) -> List[float]:
        vec = self.model.encode(self.prefix + (text or ""), normalize_embeddings=True)
        return [float(v) for v in vec]


_embedder = None
_lock = threading.Lock()


def get_embedder():
    """The process-wide embedder chosen by KAKI_EMBED_BACKEND / KAKI_EMBED_MODEL."""
    global _embedder
    with _lock:
        if _embedder is not None:
            return _embedder
        backend = (get_env("KAKI_EMBED_BACKEND") or "auto").strip().lower()
        model = (get_env("KAKI_EMBED_MODEL") or DEFAULT_MODEL).strip()
        if backend in ("auto", "sentence-transformers", "st"):
            try:
                _embedder = SentenceTransformerEmbedder(model, device=get_env("KAKI_EMBED_DEVICE") or None)
                print(f"[Memory] embeddings: {model}")
                return _embedder
            except ImportError:
                print("[Memory] WARNING: sentence-transformers isn't installed, so memory search uses simple "
                      "word matching. For real multilingual (Telugu + English) recall run: "
                      "pip install sentence-transformers")
            except Exception as e:
                print(f"[Memory] WARNING: couldn't load the embedding model '{model}' ({e!r}); "
                      "falling back to simple word matching.")
        elif backend != "hash":
            print(f"[Memory] WARNING: unknown KAKI_EMBED_BACKEND '{backend}'; using the hashing fallback.")
        _embedder = HashingEmbedder()
        return _embedder


def set_embedder(embedder):
    """Swap the embedder (tests, or an app that manages its own model)."""
    global _embedder
    with _lock:
        _embedder = embedder


def embed(text: str) -> List[float]:
    return get_embedder().embed(text)
