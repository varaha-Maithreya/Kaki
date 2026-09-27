"""CSMPipeline.stream_reply orchestration with a stubbed brain + TTS (no GPU needed).

Checks: audio is yielded while the brain is still writing, chunks arrive incrementally, cancel
stops work, only spoken text is remembered, and delivery tags become silence (never speech).
"""
import asyncio, concurrent.futures, os, sys, threading, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import numpy as np
from audio.pipeline import CSMPipeline


class FakeBrain:
    def __init__(self, sents): self.sents = sents; self.memory = []
    def sentences(self, user_text, session_id, cancel):
        for s in self.sents:
            time.sleep(0.3); yield s
    def remember(self, session_id, user_text, spoken): self.memory.append((user_text, list(spoken)))


def make(sents):
    p = CSMPipeline.__new__(CSMPipeline)
    p.brain = FakeBrain(sents); p._gpu = concurrent.futures.ThreadPoolExecutor(1); p.spoken_texts = []
    def fake_tts(text, emit, cancel):            # 3 chunks of 0.32s, 0.1s apart
        p.spoken_texts.append(text)
        for _ in range(3):
            if cancel.is_set(): return
            time.sleep(0.1); emit(np.ones(7680, dtype="<i2").tobytes())
    p._synthesize_stream = fake_tts
    return p


async def run_full():
    p = make(["Well, hello there.", "How are you today?", "I am fine."]); t0 = time.time(); ev = []
    async for e in p.stream_reply("hi", "abcdefgh1234", threading.Event()):
        ev.append((round(time.time() - t0, 2), e["type"]))
    audio = [t for t, k in ev if k == "audio"]
    assert len(audio) == 9, ev
    assert audio[0] < 0.6, f"first audio should come long before the brain finishes (~0.9s): {audio[0]}"
    assert p.brain.memory == [("hi", ["Well, hello there.", "How are you today?", "I am fine."])]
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
    assert all("[" not in t and "pause" not in t and "sigh" not in t for t in p.spoken_texts), p.spoken_texts
    silences = [e for e in events if e["type"] == "audio" and not np.frombuffer(e["pcm"], "<i2").any()]
    assert len(silences) == 2, len(silences)          # one for [pause], one for [sigh]


if __name__ == "__main__":
    print(asyncio.run(run_full())); asyncio.run(run_cancel()); asyncio.run(run_tags()); print("ALL OK")
