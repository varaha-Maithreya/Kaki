"""CSMPipeline.stream_reply orchestration with a stubbed brain + TTS backend (no GPU needed).

Checks: audio is yielded while the brain is still writing, chunks arrive incrementally, cancel
stops work, only spoken text is remembered, delivery tags become silence (never speech), a
missing TTS backend (browser-voice mode) yields text only, active/on_idle track busy state,
mode="text" never touches TTS regardless of what's configured, an untagged-but-long sentence
is rerouted to the longform backend, and [long] survives parse_delivery's tag stripping to
actually reach that routing decision (it did not, before this file's most recent change).
"""
import asyncio, os, sys, threading, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import numpy as np
from audio.pipeline import CSMPipeline


class FakeBrain:
    def __init__(self, sents): self.sents = sents; self.memory = []
    def sentences(self, user_text, session_id, cancel):
        for s in self.sents:
            time.sleep(0.3); yield s
    def remember(self, session_id, user_text, spoken): self.memory.append((user_text, list(spoken)))


class FakeTTS:
    def __init__(self, name="primary"): self.name = name; self.spoken_texts = []
    def synthesize_stream(self, text, emit, cancel):            # 3 chunks of 0.32s, 0.1s apart
        self.spoken_texts.append(text)
        for _ in range(3):
            if cancel.is_set(): return
            time.sleep(0.1); emit(np.ones(7680, dtype="<i2").tobytes())


def make(sents):
    return CSMPipeline(brain=FakeBrain(sents), tts=FakeTTS())


async def run_full():
    p = make(["Well, hello there.", "How are you today?", "I am fine."]); t0 = time.time(); ev = []
    async for e in p.stream_reply("hi", "abcdefgh1234", threading.Event()):
        ev.append((round(time.time() - t0, 2), e["type"]))
    audio = [t for t, k in ev if k == "audio"]
    assert len(audio) == 9, ev
    assert audio[0] < 0.6, f"first audio should come long before the brain finishes (~0.9s): {audio[0]}"
    assert p.brain.memory == [("hi", ["Well, hello there.", "How are you today?", "I am fine."])]
    assert p.active == 0, p.active
    return ev


async def run_cancel():
    p = make(["Well, hello there.", "How are you today?", "I am fine."]); cancel = threading.Event(); n = 0
    async for e in p.stream_reply("again", "abcdefgh1234", cancel):
        if e["type"] == "audio":
            n += 1
            if n == 2: cancel.set()
    assert n <= 4, n
    assert p.brain.memory == [("again", [])], p.brain.memory     # nothing was fully spoken


async def run_tags():
    p = make(["Um, [pause] I don't know. [sigh] It's fine."]); events = []
    async for e in p.stream_reply("x", "abcdefgh1234", threading.Event()):
        events.append(e)
    shown = [e["text"] for e in events if e["type"] == "text"]
    assert shown == ["Um, I don't know. It's fine."], shown
    assert all("[" not in t and "pause" not in t and "sigh" not in t for t in p.tts.spoken_texts), p.tts.spoken_texts
    silences = [e for e in events if e["type"] == "audio" and not np.frombuffer(e["pcm"], "<i2").any()]
    assert len(silences) == 2, len(silences)          # one for [pause], one for [sigh]


async def run_browser_mode():
    """No TTS backend at all (browser-voice mode): text events only, no audio, still remembered."""
    p = CSMPipeline(brain=FakeBrain(["Hello there.", "How are you?"]), tts=None)
    events = []
    async for e in p.stream_reply("hi", "abcdefgh1234", threading.Event()):
        events.append(e)
    assert [e["type"] for e in events] == ["text", "text"], events
    assert p.brain.memory == [("hi", ["Hello there.", "How are you?"])]


async def run_busy_tracking():
    """active/on_idle: the busy count rises during a reply and on_idle fires once it drops to 0."""
    p = make(["One.", "Two."])
    idled = []
    p.on_idle = lambda: idled.append(p.active)
    seen_busy = False
    async for e in p.stream_reply("hi", "abcdefgh1234", threading.Event()):
        if e["type"] == "text":
            seen_busy = seen_busy or p.active == 1
    assert seen_busy
    assert p.active == 0
    assert idled == [0], idled


async def run_no_brain():
    p = CSMPipeline(tts=FakeTTS())
    try:
        async for _ in p.stream_reply("hi", "abcdefgh1234", threading.Event()):
            pass
        raise SystemExit("expected RuntimeError for a missing brain")
    except RuntimeError:
        pass


async def run_text_mode():
    """mode="text": text events only, no audio at all, even though a TTS backend IS configured."""
    p = make(["Hello there.", "[pause] How are you? [long] Fine, thanks!"])
    events = []
    async for e in p.stream_reply("hi", "abcdefgh1234", threading.Event(), mode="text"):
        events.append(e)
    assert [e["type"] for e in events] == ["text", "text"], events
    # Tags -- including [long], which only means something to the voice path -- never show up.
    assert events[1]["text"] == "How are you? Fine, thanks!", events[1]
    assert p.tts.spoken_texts == [], "text mode must never touch the TTS backend"
    assert p.brain.memory == [("hi", ["Hello there.", "How are you? Fine, thanks!"])]


async def run_long_tag_reaches_longform():
    """
    Regression test: parse_delivery() strips every bracketed tag it doesn't itself recognize
    (including [long]) while splitting a sentence into speak/silence/file segments. [long] must
    therefore be read off the *raw* sentence before that split, or it never reaches the routing
    decision at all -- which is exactly what happened before this test was added.
    """
    p = make(["[long] Once upon a time, in a land far away, there lived a story."])
    p.longform = FakeTTS(name="longform")
    events = []
    async for e in p.stream_reply("tell me a story", "abcdefgh1234", threading.Event()):
        events.append(e)
    assert events[0] == {"type": "text", "text": "Once upon a time, in a land far away, there lived a story."}
    assert p.tts.spoken_texts == [], "must not fall through to the primary voice"
    assert p.longform.spoken_texts == ["Once upon a time, in a land far away, there lived a story."]


async def run_long_tag_without_longform_falls_back():
    """[long] with no longform backend configured: still speaks (on the primary voice), tag stripped."""
    p = make(["[long] Fine either way."])
    events = []
    async for e in p.stream_reply("x", "abcdefgh1234", threading.Event()):
        events.append(e)
    assert events[0] == {"type": "text", "text": "Fine either way."}
    assert p.tts.spoken_texts == ["Fine either way."]


async def run_untagged_long_sentence_reroutes():
    """A sentence the brain didn't tag, but that's long enough to risk CSM's own ceiling, still
    gets rerouted -- the technical backstop behind the brain's own ~10s guidance."""
    p = make(["word " * 40])           # 40 words / 2.0 words/s (see MAX_VOICE_SECONDS) = 20s estimated
    p.longform = FakeTTS(name="longform")
    async for _ in p.stream_reply("x", "abcdefgh1234", threading.Event()):
        pass
    assert p.tts.spoken_texts == []
    assert len(p.longform.spoken_texts) == 1


async def run_short_sentence_stays_on_primary():
    """The length backstop doesn't fire for an ordinary short reply."""
    p = make(["Sure, I can do that for you."])
    p.longform = FakeTTS(name="longform")
    async for _ in p.stream_reply("x", "abcdefgh1234", threading.Event()):
        pass
    assert p.longform.spoken_texts == []
    assert p.tts.spoken_texts == ["Sure, I can do that for you."]


if __name__ == "__main__":
    for fn in (run_full, run_cancel, run_tags, run_browser_mode, run_busy_tracking, run_no_brain,
               run_text_mode, run_long_tag_reaches_longform, run_long_tag_without_longform_falls_back,
               run_untagged_long_sentence_reroutes, run_short_sentence_stays_on_primary):
        asyncio.run(fn())
    print("ALL OK")
