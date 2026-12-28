import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from core.chunker import SentenceChunker


def feed(deltas, **kw):
    c = SentenceChunker(**kw); out = []
    for d in deltas: out += c.push(d)
    return out + c.flush()


def test_splits_sentences_across_deltas():
    assert feed(["Oh, hel", "lo there my friend. Dr. Smith is ", "here! It costs 3.5 dollars. And more"]) == [
        "Oh, hello there my friend.", "Dr. Smith is here!", "It costs 3.5 dollars.", "And more"]


def test_first_chunk_flushes_early_at_clause():
    text = "Well, I was thinking that maybe, just maybe we could go. Sure."
    out = feed([w + " " for w in text.split()], first_min_words=4)   # arrives word by word
    assert out[0].endswith(",") and len(out) >= 3      # first clause flushed before the sentence ended


def test_newline_is_a_boundary_and_flush_returns_rest():
    assert feed(["one\ntwo\nthree"]) == ["one", "two", "three"]


def test_runaway_sentence_is_capped():
    out = feed(["word " * 100], max_words=20)
    assert all(len(c.split()) <= 20 for c in out) and sum(len(c.split()) for c in out) == 100


def test_does_not_split_on_ellipsis():
    assert feed(["I... honestly didn't see that coming. Really!"]) == [
        "I... honestly didn't see that coming.",
        "Really!",
    ]


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("ok", n)
