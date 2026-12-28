"""Incremental text chunker: turns a token/text stream into speakable chunks ASAP."""

import re

# A sentence end: .!? (optionally followed by closing quotes/brackets) then whitespace.
_SENTENCE_END = re.compile(r'([.!?]+["\')\]]*)\s+')
# Don't split after common abbreviations or single initials ("Dr. Smith", "e.g. this", "J. K.").
_ABBREV = re.compile(r'(?:\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e)|\b[A-Z])\.$')
_CLAUSE_END = re.compile(r'([,;:—])\s+')


class SentenceChunker:
    """
    Feed text deltas with push(); get back complete chunks as soon as they exist.

    The first chunk of a reply is flushed early (at a clause boundary once it has
    `first_min_words` words) so audio can start sooner; later chunks are whole
    sentences, which CSM prosody handles better.
    """

    def __init__(self, first_min_words: int = 6, max_words: int = 40):
        self.buf = ""
        self.emitted = 0
        self.first_min_words = first_min_words
        self.max_words = max_words

    def push(self, delta: str):
        self.buf += delta
        out = []
        while True:
            chunk = self._take()
            if chunk is None:
                break
            out.append(chunk)
        return out

    def flush(self):
        rest = self.buf.strip()
        self.buf = ""
        return [rest] if rest else []

    def _take(self):
        # Newlines are hard boundaries.
        if "\n" in self.buf:
            head, _, tail = self.buf.partition("\n")
            self.buf = tail
            if head.strip():
                return self._emit(head)
            return self._take()

        for m in _SENTENCE_END.finditer(self.buf):
            head = self.buf[:m.end(1)]
            if _ABBREV.search(head) or head.endswith(".."):
                continue
            # Decimal like "3. 5" is not real; require the next char to exist (the \s+ guarantees it).
            self.buf = self.buf[m.end():]
            return self._emit(head)

        words = self.buf.split()
        if self.emitted == 0 and len(words) >= self.first_min_words:
            for m in _CLAUSE_END.finditer(self.buf):
                head = self.buf[:m.end(1)]
                if len(head.split()) >= self.first_min_words:
                    self.buf = self.buf[m.end():]
                    return self._emit(head)

        if len(words) >= self.max_words:
            # Runaway sentence with no punctuation: cut at the last clause break, else at the limit.
            cut = max((m.end(1) for m in _CLAUSE_END.finditer(self.buf)), default=0)
            if cut == 0:
                head = " ".join(words[:self.max_words])
                self.buf = " ".join(words[self.max_words:])
                return self._emit(head)
            head, self.buf = self.buf[:cut], self.buf[cut:].lstrip()
            return self._emit(head)
        return None

    def _emit(self, text):
        text = text.strip()
        if not text:
            return None
        self.emitted += 1
        return text
