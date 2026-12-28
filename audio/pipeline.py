import asyncio
import concurrent.futures
import re
import threading
import time

import numpy as np

from core.delivery import parse_delivery, strip_tags

SAMPLE_RATE = 24000
_LONG_TAG_RE = re.compile(r"^\s*\[long\]\s*", re.IGNORECASE)

# CSM's own generation call has a real ceiling around 10s of audio (the reason replies are split
# into sentences at all: past that, quality degrades into repetition or silence). The brain is
# asked to keep voice replies within that budget and to prefix a reply that truly needs more with
# [long]; this is the technical backstop for when it doesn't. The estimate deliberately assumes
# slower, more deliberate speech than CSM typically produces (measured ~3-4.5 words/s), so a
# borderline line is caught early rather than clipped by CSM's own limit.
MAX_VOICE_SECONDS = 10.0
_ESTIMATE_WORDS_PER_SECOND = 2.0


def _estimate_speech_seconds(text: str) -> float:
    words = len(text.split())
    return words / _ESTIMATE_WORDS_PER_SECOND if words else 0.0


class CSMPipeline:
    """
    Realtime voice pipeline: brain text stream -> sentence chunker -> TTS -> client.

    The stages overlap. The brain keeps writing while earlier sentences are being synthesized,
    and each ~0.3 s of audio is yielded the moment it is decoded, so first audio arrives after
    roughly (first clause from the brain + ~0.2 s of synthesis), not after the whole reply.

    Both `brain` and `tts` are pluggable and may be swapped at runtime (see core/engine.py):
      brain  anything with .sentences(user_text, session_id, cancel) -> iterator of sentences,
             and .remember(session_id, user_text, spoken)             (core/brains.py)
      tts    anything with .synthesize_stream(text, emit, cancel)     (audio/tts_backends.py),
             running locally or on a remote GPU worker. None means "no server-side voice"
             (the client falls back to its own browser voice).
      longform  an optional second TTS backend. A sentence the brain marks with a leading
             [long] tag is routed there instead of the primary `tts` (e.g. a slower, higher
             quality model for a reply the brain flagged as a long one).

    The voice identity itself is fixed by whichever backend is in use: emotion changes delivery
    (pauses, breaths, laughs -- see core/delivery.py), never the voice.
    """

    active = 0        # replies currently streaming; class default so bare __new__() instances are safe
    on_idle = None     # optional callback, invoked (not from the event loop thread) whenever active hits 0
    brain = None
    tts = None
    longform = None

    def __init__(self, brain=None, tts=None, longform=None):
        self.brain = brain
        self.tts = tts
        self.longform = longform
        self.active = 0
        self.on_idle = None
        # One GPU worker: serializes GPU-bound work (local CSM, or requests to a remote worker)
        # across concurrent replies, and lets callers (Settings, Voice Studio) queue voice/backend
        # changes safely, landing between sentences rather than mid-utterance.
        self._gpu = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="csm")

    # ---- TTS ----
    def _synthesize_stream(self, text, emit, cancel, force_longform=False):
        """Blocking (GPU thread). Calls emit(pcm_bytes) for every ~0.3 s of audio as it is decoded."""
        if force_longform:
            # The brain tagged the whole sentence [long]; fall back to the primary voice rather
            # than dropping the audio if no longform backend is actually configured.
            backend = self.longform or self.tts
        elif self.longform is not None and _estimate_speech_seconds(text) > MAX_VOICE_SECONDS:
            # Not flagged, but long enough to risk CSM's own per-call ceiling: reroute rather
            # than risk truncation or garbled audio.
            backend = self.longform
        else:
            backend = self.tts
        if backend is None:
            return

        t0 = time.time()
        state = {"first": None, "samples": 0}

        def on_audio(pcm):
            if state["first"] is None:
                state["first"] = time.time() - t0
            state["samples"] += len(pcm) // 2
            emit(pcm)

        backend.synthesize_stream(text, on_audio, cancel)
        dur = state["samples"] / SAMPLE_RATE
        total = time.time() - t0
        if dur:
            print(f"[TTS] '{text[:40]}' first audio {state['first']:.2f}s, {dur:.1f}s audio in {total:.2f}s (RTF {total / dur:.2f})")

    async def stream_reply(self, user_text, session_id, cancel: threading.Event, mode: str = "voice"):
        """
        Async generator of events:
          {"type": "text",  "text": str}                       (as soon as a sentence exists; tags removed)
          {"type": "audio", "pcm": bytes, "sample_rate": int}  (int16 mono PCM, as soon as synthesized)
        Set `cancel` to stop brain and TTS work early (barge-in / disconnect). Raises RuntimeError
        if no brain is configured.

        mode="voice" (default): also synthesizes audio, subject to MAX_VOICE_SECONDS (see above).
        mode="text": text events only, regardless of which TTS backend is configured, and with no
        length budget -- a typed conversation never needs to fit in a spoken utterance.
        """
        if self.brain is None:
            raise RuntimeError("No brain is configured")

        self.active += 1
        try:
            loop = asyncio.get_running_loop()
            sentences: asyncio.Queue = asyncio.Queue()
            DONE = object()

            def produce():
                from core.agent import tool_status_cb
                token = tool_status_cb.set(
                    lambda msg: loop.call_soon_threadsafe(
                        sentences.put_nowait, {"type": "status", "text": msg}
                    )
                )
                try:
                    for sentence in self.brain.sentences(user_text, session_id, cancel):
                        if cancel.is_set():
                            break
                        loop.call_soon_threadsafe(sentences.put_nowait, sentence)
                except Exception as e:  # surface to consumer
                    loop.call_soon_threadsafe(sentences.put_nowait, e)
                finally:
                    tool_status_cb.reset(token)
                    loop.call_soon_threadsafe(sentences.put_nowait, DONE)

            producer = loop.run_in_executor(None, produce)
            spoken = []
            pending_item = None
            stream_done = False
            try:
                while True:
                    if pending_item is not None:
                        item = pending_item
                        pending_item = None
                    elif stream_done:
                        break
                    else:
                        item = await sentences.get()
                    if item is DONE:
                        break
                    if isinstance(item, Exception):
                        raise item
                    if cancel.is_set():
                        break
                    if isinstance(item, dict) and item.get("type") == "status":
                        yield item
                        continue

                    shown = strip_tags(item)
                    if shown:
                        yield {"type": "text", "text": shown}

                    if mode == "text":
                        spoken.append(shown)
                        continue

                    if self.tts is None and self.longform is None:
                        # No server-side voice (browser-voice mode, or still loading): the client
                        # speaks `shown` itself. Nothing to synthesize here.
                        spoken.append(shown)
                        continue

                    # [long] is a whole-sentence directive ("render this on the longform voice"),
                    # so it must be read off the raw sentence: parse_delivery() strips every
                    # bracketed tag it doesn't itself recognize (including this one) while
                    # splitting into speak/silence/file segments, so by the time a "speak" segment
                    # comes out the other end, the tag is already gone from its text.
                    force_longform = bool(_LONG_TAG_RE.match(item))
                    item_for_tts = _LONG_TAG_RE.sub("", item, count=1) if force_longform else item

                    # Gemini TTS handles full replies smoothly in one HTTP stream; coalesce
                    # short follow-up sentences into one call to eliminate ~1.2s per-sentence gaps.
                    is_gemini_tts = (not force_longform) and getattr(self.tts, "engine", "") == "gemini"
                    if is_gemini_tts and shown:
                        batch_texts = [shown]
                        batch_words = len(shown.split())
                        deadline = loop.time() + 0.35
                        while batch_words < 45 and not cancel.is_set():
                            next_item = None
                            try:
                                next_item = sentences.get_nowait()
                            except asyncio.QueueEmpty:
                                if batch_words >= 18:
                                    break
                                remaining = deadline - loop.time()
                                if remaining <= 0:
                                    break
                                try:
                                    next_item = await asyncio.wait_for(sentences.get(), timeout=remaining)
                                except asyncio.TimeoutError:
                                    break
                            if next_item is DONE:
                                stream_done = True
                                break
                            if isinstance(next_item, Exception):
                                pending_item = next_item
                                break
                            if isinstance(next_item, dict) and next_item.get("type") == "status":
                                yield next_item
                                continue
                            if _LONG_TAG_RE.match(next_item):
                                pending_item = next_item
                                break
                            next_shown = strip_tags(next_item)
                            if next_shown:
                                next_words = len(next_shown.split())
                                if batch_words + next_words > 45:
                                    pending_item = next_item
                                    break
                                yield {"type": "text", "text": next_shown}
                                batch_texts.append(next_shown)
                                batch_words += next_words
                        spoken.extend(batch_texts)
                        segments = [("speak", " ".join(batch_texts))]
                        already_recorded = True
                    else:
                        segments = (
                            [("speak", shown)]
                            if (is_gemini_tts and shown)
                            else parse_delivery(item_for_tts)
                        )
                        already_recorded = False

                    for kind, value in segments:
                        if kind in ("silence", "file"):
                            secs = value if kind == "silence" else 0.4
                            yield {"type": "audio", "sample_rate": SAMPLE_RATE,
                                   "pcm": np.zeros(int(secs * SAMPLE_RATE), dtype="<i2").tobytes()}
                            continue

                        # Stream audio for this segment while the GPU thread is still generating it.
                        pcm_q: asyncio.Queue = asyncio.Queue()
                        END = object()
                        job = loop.run_in_executor(
                            self._gpu, self._synthesize_stream, value,
                            lambda b: loop.call_soon_threadsafe(pcm_q.put_nowait, b), cancel, force_longform,
                        )
                        job.add_done_callback(lambda _f: pcm_q.put_nowait(END))
                        while True:
                            pcm = await pcm_q.get()
                            if pcm is END:
                                break
                            yield {"type": "audio", "pcm": pcm, "sample_rate": SAMPLE_RATE}
                        await job  # re-raise TTS errors
                        if cancel.is_set():
                            break
                    if cancel.is_set():
                        break
                    if not already_recorded:
                        spoken.append(shown)
            finally:
                cancel.set()  # stops the brain producer if we exited early
                await producer
                # Remember only what was actually delivered, so an interrupted turn stays coherent.
                self.brain.remember(session_id, user_text, spoken)
        finally:
            self.active -= 1
            if self.active == 0 and self.on_idle:
                try:
                    self.on_idle()
                except Exception as e:
                    print(f"[Pipeline] on_idle callback failed: {e!r}")
