"""memory/embeddings.py: deterministic fallback (across processes), Telugu tokenization, backend choice."""
import builtins
import os
import subprocess
import sys

import pytest

import memory.embeddings as emb
from memory.embeddings import HashingEmbedder, _tokens
from memory.memory_pyramid import cosine_similarity, mock_embed

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TEXT = "నేను రేపు హైదరాబాద్ వెళ్తున్నాను, then dinner with Amma"


def _vector_in_fresh_process(seed: str):
    code = ("import json; from memory.embeddings import HashingEmbedder; "
            f"print(json.dumps(HashingEmbedder().embed({TEXT!r})))")
    env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONPATH=ROOT)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=ROOT, check=True)
    import json
    return json.loads(out.stdout)


def test_fallback_is_identical_across_processes_with_different_hash_seeds():
    a, b = _vector_in_fresh_process("1"), _vector_in_fresh_process("12345")
    assert a == b == HashingEmbedder().embed(TEXT)


def test_fallback_vectors_are_unit_length_and_meaningful():
    e = HashingEmbedder()
    v = e.embed(TEXT)
    assert len(v) == 384 and abs(sum(x * x for x in v) - 1.0) < 1e-9
    near = cosine_similarity(e.embed("I'm going to Hyderabad tomorrow"), e.embed("going to Hyderabad tomorrow by train"))
    far = cosine_similarity(e.embed("I'm going to Hyderabad tomorrow"), e.embed("my cat likes warm milk"))
    assert near > far + 0.3
    te_near = cosine_similarity(e.embed("నేను హైదరాబాద్ వెళ్తున్నాను"), e.embed("హైదరాబాద్ వెళ్తున్నాను రేపు"))
    te_far = cosine_similarity(e.embed("నేను హైదరాబాద్ వెళ్తున్నాను"), e.embed("పిల్లి పాలు తాగుతుంది"))
    assert te_near > te_far + 0.3
    assert e.embed("") == [0.0] * 384


def test_telugu_words_are_not_split_at_vowel_signs():
    assert _tokens("నేను ఇంటికి వెళ్తున్నాను hello!") == ["నేను", "ఇంటికి", "వెళ్తున్నాను", "hello"]


def test_mismatched_vector_sizes_are_not_compared():
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0, 0.0]) == 0.0


def test_mock_embed_alias_is_now_deterministic():
    assert mock_embed("hello there") == mock_embed("hello there")


@pytest.fixture
def fresh_embedder():
    emb.set_embedder(None)
    yield
    emb.set_embedder(None)


def test_auto_backend_falls_back_with_a_warning_when_sentence_transformers_is_missing(monkeypatch, capsys, fresh_embedder):
    real_import = builtins.__import__

    def no_st(name, *args, **kwargs):
        if name.startswith("sentence_transformers"):
            raise ImportError("not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setenv("KAKI_EMBED_BACKEND", "auto")
    monkeypatch.setattr(builtins, "__import__", no_st)
    assert isinstance(emb.get_embedder(), HashingEmbedder)
    assert "pip install sentence-transformers" in capsys.readouterr().out


def test_sentence_transformers_backend_is_used_when_available(monkeypatch, fresh_embedder):
    class FakeModel:
        def __init__(self, name, device=None):
            self.name, self.inputs = name, []

        def get_sentence_embedding_dimension(self):
            return 3

        def encode(self, text, normalize_embeddings=False):
            self.inputs.append(text)
            return [1.0, 0.0, 0.0]

    import types
    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=FakeModel))
    monkeypatch.setenv("KAKI_EMBED_BACKEND", "sentence-transformers")
    monkeypatch.setenv("KAKI_EMBED_MODEL", "intfloat/multilingual-e5-small")
    e = emb.get_embedder()
    assert e.name == "sentence-transformers" and e.dim == 3
    assert emb.embed("namaste") == [1.0, 0.0, 0.0]
    assert e.model.inputs == ["query: namaste"]           # E5 models need their prefix
