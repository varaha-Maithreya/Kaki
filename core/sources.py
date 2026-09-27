"""
Turn uploaded files into material a persona can learn from.

Accepts Markdown, plain text, PDF and JSON chat exports (ChatGPT, Telegram, Discord and similar
shapes). Each file becomes plain text plus a guess at what it is:

    chat       a conversation log; one speaker is "the persona" and we learn how they talk
    workflow   steps, playbooks, SOPs the persona should follow
    behaviour  tone and conduct notes ("always...", "never...")
    knowledge  anything else the persona should know

For chats we compute a style fingerprint (message length, questions, energy, emoji, catchphrases)
from the persona speaker's own lines. It runs locally, with no model, so it works offline and
shows the user exactly what was learned.
"""

import io
import json
import os
import re
from collections import Counter

from core.studio_fs import StudioError

MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_TEXT_CHARS = 400_000
MAX_PDF_PAGES = 300

FORMATS = {".md": "markdown", ".markdown": "markdown", ".txt": "text", ".pdf": "pdf", ".json": "json"}
KINDS = ("chat", "workflow", "behaviour", "knowledge")


class SourceError(StudioError):
    pass


# ---------------------------------------------------------------- extraction

def extract(filename: str, data: bytes) -> dict:
    """Return {"text", "format", "truncated"} for an uploaded file, or raise SourceError."""
    ext = os.path.splitext((filename or "").lower())[1]
    fmt = FORMATS.get(ext)
    if fmt is None:
        raise SourceError(f"{filename}: use .md, .txt, .pdf or .json files.")
    if len(data) > MAX_FILE_BYTES:
        raise SourceError(f"{filename} is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB.")
    if fmt == "pdf":
        text = _pdf_text(filename, data)
    elif fmt == "json":
        text = _json_text(filename, _decode(data))
    else:
        text = _decode(data)
    text = _normalize(text)
    if len(re.findall(r"\w+", text)) < 3:
        raise SourceError(f"{filename}: no readable text found.")
    truncated = len(text) > MAX_TEXT_CHARS
    return {"text": text[:MAX_TEXT_CHARS], "format": fmt, "truncated": truncated}


def _decode(data: bytes) -> str:
    if data.startswith(b"\xef\xbb\xbf"):
        return data[3:].decode("utf-8", errors="replace")
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", errors="replace")  # WhatsApp and Notepad exports on Windows
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def _normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f​‎‏﻿]", "", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _pdf_text(filename: str, data: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError:
        raise SourceError("PDF import needs the pypdf package (pip install pypdf).")
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise SourceError(f"{filename} is password-protected.")
        pages = []
        for page in reader.pages[:MAX_PDF_PAGES]:
            pages.append(page.extract_text() or "")
            if sum(map(len, pages)) > MAX_TEXT_CHARS:
                break
        return "\n\n".join(pages)
    except SourceError:
        raise
    except Exception:
        raise SourceError(f"Couldn't read {filename}. If it's a scan, export it as text first.")


_TEXT_KEYS = ("text", "content", "body", "message", "parts")
_WHO_KEYS = ("author", "sender", "from", "role", "speaker", "name", "user")


def _json_text(filename: str, raw: str) -> str:
    """Flatten a chat export into "Speaker: message" lines (or plain text where no speaker exists)."""
    try:
        data = json.loads(raw)
    except ValueError:
        raise SourceError(f"{filename} isn't valid JSON.")

    lines = []

    def who_of(d):
        for k in _WHO_KEYS:
            v = d.get(k)
            if isinstance(v, str) and 0 < len(v.strip()) <= 40:
                return v.strip()
            if isinstance(v, dict):
                for kk in ("name", "role", "username"):
                    if isinstance(v.get(kk), str) and v[kk].strip():
                        return v[kk].strip()
        return None

    def text_of(v, depth=0):
        if depth > 6:
            return ""
        if isinstance(v, str):
            return v
        if isinstance(v, list):
            return " ".join(t for t in (text_of(x, depth + 1) for x in v) if t)
        if isinstance(v, dict):
            for k in _TEXT_KEYS:
                if k in v:
                    t = text_of(v[k], depth + 1)
                    if t:
                        return t
        return ""

    def walk(node, depth):
        if depth > 60 or len(lines) > 100_000:
            return
        if isinstance(node, list):
            for v in node:
                walk(v, depth + 1)
            return
        if not isinstance(node, dict):
            return
        who = who_of(node)
        for k in _TEXT_KEYS:
            if k not in node:
                continue
            direct = isinstance(node[k], str) or (
                isinstance(node[k], list) and all(isinstance(x, (str, dict)) for x in node[k]))
            if who or direct:
                text = text_of(node[k]).strip()
                if text:
                    lines.append(f"{who}: {text}" if who else text)
                    return
        for v in node.values():
            walk(v, depth + 1)

    walk(data, 0)
    return "\n".join(lines)


# ---------------------------------------------------------------- chat parsing

_STAMP = r"(?:\[?\d{1,4}[./-]\d{1,2}[./-]\d{1,4},?\s+\d{1,2}:\d{2}(?::\d{2})?\s*(?:[APap]\.?[Mm]\.?)?\]?\s*(?:-\s*)?)?"
_CHAT_LINE = re.compile(r"^\s*" + _STAMP + r"(?:\*\*)?(?P<who>[^\n:*\[\]]{1,32}?)(?:\*\*)?:\s+(?P<msg>\S.*)$")
_NOT_SPEAKERS = {"note", "notes", "step", "tip", "warning", "example", "q", "a", "todo", "http", "https",
                 "summary", "goal", "rule", "input", "output", "system", "tool"}
_MEDIA = re.compile(r"^<(?:media omitted|attached:.*)>$|^(?:image|video|audio|sticker) omitted$", re.I)


def parse_chat(text: str):
    """Return [(speaker, message)] if the text looks like a chat log, else []."""
    msgs = []
    nonblank = 0
    for line in text.split("\n"):
        if not line.strip():
            continue
        nonblank += 1
        m = _CHAT_LINE.match(line)
        who = m and m.group("who").strip()
        if m and len(who.split()) <= 4 and who.lower() not in _NOT_SPEAKERS and not who[0].isdigit():
            msg = m.group("msg").strip()
            if not _MEDIA.match(msg):
                msgs.append([who, msg])
        elif msgs:
            msgs[-1][1] += " " + line.strip()  # continuation of a multi-line message
    counts = Counter(w for w, _ in msgs)
    regular = [w for w, c in counts.items() if c >= 3]
    if len(msgs) < 6 or not regular or len(msgs) < 0.3 * nonblank:
        return []
    return [(w, m) for w, m in msgs if counts[w] >= 2]


def speakers(chat) -> list:
    return [{"name": w, "messages": c} for w, c in Counter(w for w, _ in chat).most_common(12)]


def detect_kind(filename: str, text: str, chat=None) -> str:
    name = (filename or "").lower()
    if chat is None:
        chat = parse_chat(text)
    if chat or re.search(r"chat|whatsapp|conversation|transcript|messages|telegram|discord", name):
        return "chat" if chat else "knowledge"
    if re.search(r"workflow|sop|process|playbook|procedure|runbook|steps", name):
        return "workflow"
    if re.search(r"persona|behavio|style|tone|rules|guideline|voice|character|personality", name):
        return "behaviour"
    lines = [l for l in text.split("\n") if l.strip()]
    if lines:
        steps = sum(1 for l in lines if re.match(r"^\s*(?:\d+[.)]|[-*•]|step\s+\d+)", l, re.I))
        if steps / len(lines) > 0.35:
            return "workflow"
        rules = len(re.findall(r"\b(?:always|never|don't|do not|avoid|must|should)\b", text, re.I))
        if rules / max(1, len(text.split())) > 0.02:
            return "behaviour"
    return "knowledge"


# ---------------------------------------------------------------- style fingerprint

_EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿\U0001F1E6-\U0001F1FF]")
_LAUGH = re.compile(r"\b(?:ha(?:ha)+|lol|lmao|rofl|hehe+)\b|😂|🤣", re.I)
_CONTRACTION = re.compile(r"\b\w+'(?:s|re|ve|ll|d|m|t)\b", re.I)
_STOP = set("""a an the and or but if so to of in on at for with from by as is are was were be been am i you he she
it we they me him her us them my your our their this that these those there here what which who when where why how
not no yes do does did done have has had just really very can could would should will shall may might must ok okay
im its dont thats youre ill ive id""".split())


def _words(s):
    return re.findall(r"[a-z']+", s.lower())


def fingerprint(messages) -> dict:
    """Measurable habits of whoever wrote `messages` (a list of strings)."""
    messages = [m.strip() for m in messages if m and m.strip()]
    n = len(messages)
    if n == 0:
        return {}
    word_counts = [len(m.split()) for m in messages]
    total_words = max(1, sum(word_counts))

    def rate(pred):
        return round(sum(1 for m in messages if pred(m)) / n, 3)

    grams = Counter()
    openers = Counter()
    for m in messages:
        ws = [w.strip("'") for w in _words(m)]
        if ws:
            openers[ws[0]] += 1
        for size in (2, 3):
            for i in range(len(ws) - size + 1):
                g = ws[i:i + size]
                if sum(1 for w in g if w not in _STOP) >= 1 and all(len(w) > 1 or w == "i" for w in g):
                    grams[" ".join(g)] += 1
    floor = max(3, n // 60)
    phrases = []
    for g, c in grams.most_common(60):
        if c < floor:
            break
        if not any(g in p or p in g for p in phrases):
            phrases.append(g)
        if len(phrases) == 6:
            break

    return {
        "messages": n,
        "avg_words": round(total_words / n, 1),
        "question_rate": rate(lambda m: "?" in m),
        "exclaim_rate": rate(lambda m: "!" in m),
        "emoji_rate": rate(lambda m: bool(_EMOJI.search(m))),
        "ellipsis_rate": rate(lambda m: "..." in m or "…" in m),
        "lowercase_rate": rate(lambda m: m[0].isalpha() and m[0].islower()),
        "laugh_rate": rate(lambda m: bool(_LAUGH.search(m))),
        "contraction_rate": round(len(_CONTRACTION.findall(" ".join(messages))) / total_words, 3),
        "phrases": phrases,
        "openers": [w for w, c in openers.most_common(3) if c >= max(3, n // 12) and w not in {"i", "the", "a"}],
    }


def describe(fp: dict) -> list:
    """Plain-English habits for the persona brief and the UI."""
    if not fp:
        return []
    out = []
    w = fp["avg_words"]
    if w < 8:
        out.append(f"Keeps it short and punchy, about {round(w)} words at a time.")
    elif w > 25:
        out.append(f"Talks in long, detailed turns, about {round(w)} words at a time.")
    else:
        out.append(f"Medium-length turns, about {round(w)} words at a time.")
    if fp["question_rate"] > 0.3:
        out.append("Asks a lot of questions and keeps the other person talking.")
    if fp["exclaim_rate"] > 0.25:
        out.append("High energy: exclaims freely.")
    if fp["emoji_rate"] > 0.15:
        out.append("Playful and emotive (uses emoji a lot in text).")
    if fp["laugh_rate"] > 0.1:
        out.append("Laughs easily.")
    if fp["ellipsis_rate"] > 0.15:
        out.append("Trails off and lets thoughts hang...")
    if fp["lowercase_rate"] > 0.5 or fp["contraction_rate"] > 0.04:
        out.append("Casual and conversational, never stiff.")
    elif fp["contraction_rate"] < 0.01 and w > 12:
        out.append("Formal, careful phrasing.")
    if fp.get("openers"):
        out.append("Often opens with: " + ", ".join(f'"{o}"' for o in fp["openers"]) + ".")
    return out


def suggest_traits(fp: dict) -> dict:
    """Starting slider values (0-100) implied by a fingerprint."""
    if not fp:
        return {}

    def clamp(v):
        return int(max(5, min(95, round(v))))

    return {
        "energy": clamp(40 + fp["exclaim_rate"] * 90 + fp["emoji_rate"] * 40),
        "curiosity": clamp(30 + fp["question_rate"] * 110),
        "formality": clamp(65 - fp["lowercase_rate"] * 45 - fp["contraction_rate"] * 500),
        "concision": clamp(100 - fp["avg_words"] * 3),
        "wit": clamp(40 + fp["laugh_rate"] * 160 + fp["emoji_rate"] * 30),
    }


def sample_lines(messages, limit: int = 20) -> list:
    """Representative lines in the speaker's own words, spread across the whole file."""
    seen, pool = set(), []
    for m in messages:
        words = len(m.split())
        key = re.sub(r"\W+", "", m.lower())
        if 4 <= words <= 40 and key not in seen and not re.search(r"https?://", m):
            seen.add(key)
            pool.append(m)
    if len(pool) <= limit:
        return pool
    step = len(pool) / limit
    return [pool[int(i * step)] for i in range(limit)]


def analyse(filename: str, text: str, kind: str = None, speaker: str = None) -> dict:
    """Everything the Studio shows about a source; recomputed when the user changes kind/speaker."""
    chat = parse_chat(text)
    kind = kind if kind in KINDS else detect_kind(filename, text, chat)
    info = {"kind": kind, "speakers": speakers(chat) if chat else [], "speaker": None,
            "fingerprint": {}, "habits": [], "suggested_traits": {}, "samples": []}
    if kind == "chat" and chat:
        names = [s["name"] for s in info["speakers"]]
        speaker = speaker if speaker in names else names[0]
        mine = [m for w, m in chat if w == speaker]
        info["speaker"] = speaker
    elif kind == "chat":
        mine = [l for l in text.split("\n") if l.strip()]
    else:
        return info
    fp = fingerprint(mine)
    info.update(fingerprint=fp, habits=describe(fp), suggested_traits=suggest_traits(fp), samples=sample_lines(mine))
    return info
