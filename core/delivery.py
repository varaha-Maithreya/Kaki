"""
Delivery: how the brain's emotional intent becomes sound, without ever changing the voice.

The voice identity is fixed by the persona seed (persona/jasmine.wav + .txt) and is the same for
every utterance. The brain (the CRM agent) controls *delivery* with a small closed vocabulary of
inline tags plus ordinary punctuation:

    [pause]   hesitation, thinking, low energy          -> silence
    [breath]  before a long clause / high arousal       -> short breath-length silence
    [sigh]    sadness, frustration, dropping arousal    -> longer silence (or assets/sigh.wav if present)
    [laugh]   joy, affection                            -> a spoken "Haha" in the same voice
    [stutter] arousal spikes; mangles the next word

CSM has no emotion parameter, so tags are rendered with things that cannot alter the voice:
silences, words the model speaks in the seed voice, and (optionally) recorded assets.
"""

import os
import random
import re
from typing import List, Tuple

TAGS = ("pause", "breath", "sigh", "laugh", "stutter")
_TAG_RE = re.compile(r"\[(pause|breath|sigh|laugh)\]", re.IGNORECASE)
_STUTTER_RE = re.compile(r"\[stutter\]\s*([A-Za-z]+)", re.IGNORECASE)
_ANY_BRACKET_RE = re.compile(r"\[[^\]]*\]")

SILENCE_SECONDS = {"pause": 0.6, "breath": 0.3, "sigh": 0.5}

# ("speak", text) | ("silence", seconds) | ("file", path)
Segment = Tuple[str, object]


def apply_stutter(text: str, arousal: float = 0.0, rng=random) -> str:
    """Mangle the word after [stutter]; more arousal means a harder stutter."""
    def repl(m):
        word = m.group(1)
        severity = rng.random() + arousal * 0.5
        first = word[0]
        if severity > 1.2:
            return f"{first}- {first}- {word}"
        if severity > 0.8:
            return f"{word[:min(3, len(word))]}... {word}"
        return f"uh, {word}"
    return _STUTTER_RE.sub(repl, text)


def strip_tags(text: str) -> str:
    """Text as it should be shown to a person: no delivery tags."""
    return re.sub(r"\s+", " ", _ANY_BRACKET_RE.sub("", text)).strip()


def parse_delivery(text: str, arousal: float = 0.0, assets_dir: str = "assets") -> List[Segment]:
    """Split a chunk into speech and non-speech segments, in order. Unknown [tags] are dropped."""
    text = apply_stutter(text, arousal)
    segments: List[Segment] = []

    def add_speech(s):
        s = _ANY_BRACKET_RE.sub("", s)
        s = re.sub(r"\s+", " ", s).strip()
        if s:
            segments.append(("speak", s))

    pos = 0
    for m in _TAG_RE.finditer(text):
        add_speech(text[pos:m.start()])
        tag = m.group(1).lower()
        asset = os.path.join(assets_dir, f"{tag}.wav")
        if tag != "pause" and os.path.isfile(asset):
            segments.append(("file", asset))
        elif tag == "laugh":
            segments.append(("speak", "Haha."))
        else:
            segments.append(("silence", SILENCE_SECONDS[tag]))
        pos = m.end()
    add_speech(text[pos:])
    return segments


def temperature_for(arousal: float, base: float = 0.9) -> float:
    """More aroused speech is allowed more prosodic variation (never touches the voice prompt)."""
    return max(0.7, min(1.05, base + 0.15 * arousal))
