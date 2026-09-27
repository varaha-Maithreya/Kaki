import threading
from collections import deque

import numpy as np
import sounddevice as sd


class AudioPlayer:
    """
    Gapless streaming player. One persistent output stream pulls from a queue of PCM chunks,
    so audio can be appended while earlier audio is still playing (unlike sd.play(), which
    restarts the stream for every chunk and leaves an audible gap between them).

    A small jitter buffer holds playback until `prebuffer_s` of audio is queued (and again after
    an underrun), because generation runs close to realtime speed.
    """

    def __init__(self, sample_rate=24000, prebuffer_s=0.3):
        self.sample_rate = sample_rate
        self.prebuffer = int(prebuffer_s * sample_rate)
        self._chunks = deque()
        self._queued = 0            # samples waiting in _chunks
        self._lock = threading.Lock()
        self._idle = threading.Event()
        self._idle.set()
        self._gate_open = False     # False = filling the jitter buffer
        self._draining = False      # True = play whatever is queued, even below the prebuffer
        self._stream = sd.OutputStream(
            samplerate=sample_rate, channels=1, dtype="float32", callback=self._callback)
        self._stream.start()

    # ---- audio thread ----
    def _callback(self, outdata, frames, time_info, status):
        out = outdata[:, 0]
        out[:] = 0
        with self._lock:
            if not self._gate_open and (self._queued >= self.prebuffer or (self._draining and self._queued)):
                self._gate_open = True
            if not self._gate_open:
                return
            filled = 0
            while filled < frames and self._chunks:
                head = self._chunks[0]
                n = min(frames - filled, len(head))
                out[filled:filled + n] = head[:n]
                filled += n
                self._queued -= n
                if n == len(head):
                    self._chunks.popleft()
                else:
                    self._chunks[0] = head[n:]
            if not self._chunks:
                self._gate_open = False          # underrun/finished: rebuffer next time
                self._idle.set()

    # ---- producer API ----
    def play(self, audio_array):
        """Enqueue a numpy array or torch tensor (float, mono) for playback."""
        if isinstance(audio_array, (tuple, list)):
            audio_array = audio_array[0]
        if hasattr(audio_array, "cpu"):
            audio_array = audio_array.detach().cpu().float().numpy()
        audio = np.asarray(audio_array, dtype=np.float32).reshape(-1)
        self._enqueue(audio)

    def play_pcm(self, pcm_bytes: bytes):
        """Enqueue little-endian int16 mono PCM (as streamed by the synthesizer)."""
        self._enqueue(np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / 32768.0)

    def _enqueue(self, audio):
        if audio.size == 0:
            return
        with self._lock:
            self._chunks.append(audio)
            self._queued += audio.size
            self._idle.clear()

    def wait(self):
        """Block until everything queued has been played (also releases a short final buffer)."""
        with self._lock:
            self._draining = True
        self._idle.wait()
        with self._lock:
            self._draining = False

    def clear(self):
        """Drop queued audio immediately (barge-in)."""
        with self._lock:
            self._chunks.clear()
            self._queued = 0
            self._gate_open = False
            self._idle.set()

    def stop(self):
        self.clear()
        self._stream.stop()
        self._stream.close()
