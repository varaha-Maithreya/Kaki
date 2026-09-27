import asyncio
import concurrent.futures
import threading
import time
import os
from collections import OrderedDict

import numpy as np
import torch

from audio.model import CSMAudioGenerator
from core.chunker import SentenceChunker
from core.config import get_env, require_env
from core.delivery import parse_delivery, strip_tags

MAX_SESSIONS = 100
SAMPLE_RATE = 24000


class CrmBrain:
    """
    The CRM eve agent is Jasmine's sole mind: it owns the persona, memory, tools and emotional
    delivery. There is no other brain and no local fallback — if the agent is unreachable or
    misconfigured, the turn fails rather than answering out of character from a bare model.
    """

    def __init__(self):
        from integrations.crm_client import CrmAgentClient  # noqa: F401  (fail early if misconfigured)
        require_env("AGENT_BRIDGE_SECRET")
        self._clients = OrderedDict()
        self._lock = threading.Lock()

    def _client(self, session_id):
        from integrations.crm_client import CrmAgentClient
        with self._lock:
            c = self._clients.get(session_id)
            if c is None:
                c = self._clients[session_id] = CrmAgentClient(user_id="jasmine-web", name="Jasmine")
                while len(self._clients) > MAX_SESSIONS:
                    self._clients.popitem(last=False)
            else:
                self._clients.move_to_end(session_id)
            return c

    def sentences(self, user_text, session_id, cancel):
        chunker = SentenceChunker()
        for delta in self._client(session_id).stream_reply(user_text, cancel=cancel):
            yield from chunker.push(delta)
        yield from chunker.flush()

    def remember(self, session_id, user_text, spoken):
        pass  # the agent's durable session already holds the conversation


class CSMPipeline:
    """
    Realtime voice pipeline: brain text stream -> sentence chunker -> CSM TTS -> client.

    The stages overlap. The brain keeps writing while earlier sentences are being synthesized,
    and each ~0.3 s of audio is yielded the moment it is decoded, so first audio arrives after
    roughly (first clause from the brain + ~0.2 s of synthesis), not after the whole reply.

    The voice is always the persona seed (persona/jasmine.wav). Emotion changes delivery only.
    """

    def __init__(self, device="cuda", checkpoint="checkpoints/jacobi_head.pt"):
        self.device = device
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")

        print("Loading CSM-1B into VRAM (fp16)...")
        self.csm = CSMAudioGenerator("sesame/csm-1b", device=device)
        if get_env("JASMINE_USE_JACOBI") == "1":
            # The shipped head mispronounces (it produced the same wrong sentence for any input);
            # keep it opt-in until it is retrained and verified with an STT round-trip.
            self.csm.apply_jacobi_head(checkpoint)
        else:
            self.csm.apply_fast_depth()

        # Consistent voice: every utterance is conditioned on the persona seed (prefilled once).
        ref_audio = "persona/jasmine.wav" if os.path.exists("persona/jasmine.wav") else None
        if ref_audio:
            ref_text = None
            if os.path.exists("persona/jasmine.txt"):
                with open("persona/jasmine.txt", "r", encoding="utf-8") as f:
                    ref_text = f.read().strip()
            self.csm.set_persona(ref_audio, ref_text)

        # Compile/warm kernels now so the first real request isn't slow.
        self.csm.generate_stream("Ready.", lambda b: None)

        self.brain = CrmBrain()
        # One GPU worker: serializes CUDA work across concurrent requests.
        self._gpu = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="csm")
        self._log_vram("after model load")

    def _log_vram(self, label=""):
        if not torch.cuda.is_available():
            return
        allocated = torch.cuda.memory_allocated() / 1e9
        reserved = torch.cuda.memory_reserved() / 1e9
        print(f"[VRAM] {label}: {allocated:.2f}GB allocated / {reserved:.2f}GB reserved")

    # ---- TTS ----
    def _synthesize_stream(self, text, emit, cancel):
        """Blocking (GPU thread). Calls emit(pcm_bytes) for every ~0.3 s of audio as it is decoded."""
        t0 = time.time()
        state = {"first": None, "samples": 0}

        def on_audio(pcm):
            if state["first"] is None:
                state["first"] = time.time() - t0
            state["samples"] += len(pcm) // 2
            emit(pcm)

        self.csm.generate_stream(text, on_audio, cancel)
        dur = state["samples"] / SAMPLE_RATE
        total = time.time() - t0
        if dur:
            print(f"[CSM] '{text[:40]}' first audio {state['first']:.2f}s, {dur:.1f}s audio in {total:.2f}s (RTF {total / dur:.2f})")

    async def stream_reply(self, user_text, session_id, cancel: threading.Event):
        """
        Async generator of events:
          {"type": "text",  "text": str}                       (as soon as a sentence exists; tags removed)
          {"type": "audio", "pcm": bytes, "sample_rate": int}  (int16 mono PCM, as soon as synthesized)
        Set `cancel` to stop brain and TTS work early (barge-in / disconnect).
        """
        loop = asyncio.get_running_loop()
        sentences: asyncio.Queue = asyncio.Queue()
        DONE = object()

        def produce():
            try:
                for sentence in self.brain.sentences(user_text, session_id, cancel):
                    if cancel.is_set():
                        break
                    loop.call_soon_threadsafe(sentences.put_nowait, sentence)
            except Exception as e:  # surface to consumer
                loop.call_soon_threadsafe(sentences.put_nowait, e)
            finally:
                loop.call_soon_threadsafe(sentences.put_nowait, DONE)

        producer = loop.run_in_executor(None, produce)
        spoken = []
        try:
            while True:
                item = await sentences.get()
                if item is DONE:
                    break
                if isinstance(item, Exception):
                    raise item
                if cancel.is_set():
                    break

                shown = strip_tags(item)
                if shown:
                    yield {"type": "text", "text": shown}

                for kind, value in parse_delivery(item):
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
                        lambda b: loop.call_soon_threadsafe(pcm_q.put_nowait, b), cancel,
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
                spoken.append(shown)
        finally:
            cancel.set()  # stops the brain producer if we exited early
            await producer
            # Remember only what was actually delivered, so an interrupted turn stays coherent.
            self.brain.remember(session_id, user_text, spoken)
