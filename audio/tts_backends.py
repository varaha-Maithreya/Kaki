"""
Where Kaki's voice is synthesized. Every backend has the same contract:

    synthesize_stream(text, emit, cancel)   blocking; calls emit(int16 mono PCM bytes @ 24 kHz)
                                            for every ~0.3 s of audio as soon as it is decoded
    set_voice(path, text)                   condition every utterance on this reference clip
    info() / close()

LocalTTS runs CSM-1B on this machine's GPU. RemoteTTS streams it from a GPU worker (gpu_worker.py)
running anywhere: a cloud GPU, a gaming PC in the next room, a server in a closet. GoogleTTS uses
Google text-to-speech (free gTTS, Google Cloud TTS REST, or Gemini streaming TTS) with no GPU or
PyTorch needed. Nothing here imports torch, gtts, av, or google.* at module load.
"""

import base64
import gc
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import time
from typing import Optional

import requests

from core.config import get_env

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SAMPLE_RATE = 24000
MAX_VOICE_SECONDS = 30
MAX_VOICE_UPLOAD_BYTES = 16 * 1024 * 1024


class TTSError(RuntimeError):
    """A failure with a message a non-technical person can act on (`hint` says how to fix it)."""

    def __init__(self, message: str, hint: str = ""):
        super().__init__(message)
        self.hint = hint


def default_voice():
    """(wav, transcript) of the bundled persona seed, or None if it isn't there."""
    wav = os.path.join(_ROOT, "persona", "kaki.wav")
    if not os.path.isfile(wav):
        return None
    txt = os.path.join(_ROOT, "persona", "kaki.txt")
    text = None
    if os.path.isfile(txt):
        with open(txt, "r", encoding="utf-8") as f:
            text = f.read().strip() or None
    return wav, text


_gpu_cache = None


def _apple_silicon_gpu():
    """An Apple Silicon Mac's GPU, if this is one. No torch import; used before torch may exist."""
    import platform

    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return None
    name = "Apple GPU"
    try:
        out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                             capture_output=True, text=True, timeout=3).stdout.strip()
        if out:
            name = out
    except (OSError, subprocess.SubprocessError):
        pass
    mem_gb = None
    try:
        out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=3).stdout.strip()
        if out:
            mem_gb = round(int(out) / 1e9, 1)   # unified memory, shared with the rest of the system
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return {"name": name, "vram_gb": mem_gb, "kind": "mps", "unified_memory": True}


def detect_gpus():
    """
    GPUs on this machine we know how to use, best first: NVIDIA (via nvidia-smi) then Apple
    Silicon's Metal GPU. No torch import, so this is safe to call before torch may be installed.
    [] if none. Cached.
    """
    global _gpu_cache
    if _gpu_cache is not None:
        return _gpu_cache
    gpus = []
    exe = shutil.which("nvidia-smi")
    if exe:
        try:
            out = subprocess.run([exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5).stdout
            for line in out.strip().splitlines():
                name, _, mem = line.partition(",")
                if name.strip():
                    gpus.append({"name": name.strip(), "vram_gb": round(float(mem.strip() or 0) / 1024, 1), "kind": "cuda"})
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    if not gpus:
        apple = _apple_silicon_gpu()
        if apple:
            gpus.append(apple)
    _gpu_cache = gpus
    return gpus


def default_device() -> str:
    """Best guess for KAKI_DEVICE on this machine: an NVIDIA GPU, else Apple Silicon's GPU, else CPU."""
    gpus = detect_gpus()
    if gpus:
        return "mps" if gpus[0].get("kind") == "mps" else "cuda"
    return "cpu"


def prepare_clip(path: str) -> str:
    """
    CSM expects a 24 kHz mono reference. Convert anything else (44.1 kHz, stereo, too long) into a
    cached copy and return its path; return `path` unchanged when it already fits.
    """
    import soundfile as sf

    info = sf.info(path)
    if info.samplerate == SAMPLE_RATE and info.channels == 1 and info.duration <= MAX_VOICE_SECONDS:
        return path
    st = os.stat(path)
    key = hashlib.sha1(f"{os.path.abspath(path)}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:16]
    out_dir = os.path.join(_ROOT, "data", "voice_cache")
    out = os.path.join(out_dir, f"{key}.wav")
    if os.path.isfile(out):
        return out
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    mono = data.mean(axis=1)[: int(sr * MAX_VOICE_SECONDS)]
    if sr != SAMPLE_RATE:
        import torch
        import torchaudio.functional as AF
        mono = AF.resample(torch.from_numpy(mono), sr, SAMPLE_RATE).numpy()
    os.makedirs(out_dir, exist_ok=True)
    sf.write(out, mono, SAMPLE_RATE)
    return out


def _explain_load_error(e: Exception) -> TTSError:
    low = str(e).lower()
    if any(s in low for s in ("gated", "401", "403", "access to model", "restricted", "authorized", "token")):
        return TTSError(
            "Hugging Face needs your OK before it will download the voice model (sesame/csm-1b).",
            "Accept the terms at https://huggingface.co/sesame/csm-1b, create a Read token at "
            "https://huggingface.co/settings/tokens, and paste it in Settings > Voice.")
    if "out of memory" in low:
        return TTSError("Your GPU ran out of memory while loading the voice model.",
                        "Close other GPU-heavy apps (games, other AI tools) and retry, or use a Cloud GPU.")
    if any(s in low for s in ("connection", "resolve", "offline", "timed out", "max retries")):
        return TTSError("Couldn't download the voice model.",
                        "Check your internet connection. The first run downloads a few GB, later starts are offline.")
    return TTSError(f"The voice model failed to load: {str(e)[:200]}", "The server window has the full error.")


class LocalTTS:
    """CSM-1B on this machine, streamed at the codec-frame level (see audio/csm_stream.py)."""

    kind = "local"

    def __init__(self, device: str = "cuda", voice=None, progress=None,
                 checkpoint: str = os.path.join(_ROOT, "checkpoints", "jacobi_head.pt")):
        say = progress or (lambda msg: None)
        try:
            import torch
        except ImportError:
            raise TTSError("The voice engine isn't installed on this computer.",
                           "Re-run start.bat / start.sh, or switch Voice to Cloud GPU or "
                           "Browser voice in Settings.") from None
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise TTSError("No usable NVIDIA GPU was found on this computer.",
                           "Switch Voice to Cloud GPU or Browser voice in Settings. If you do have an "
                           "NVIDIA card, update its driver and re-run the start script.")
        if device == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise TTSError("This Mac's GPU (Metal) isn't available to PyTorch.",
                           "Update macOS and re-run start.sh, or switch Voice to Cloud GPU or "
                           "Browser voice in Settings.")
        if device == "mps":
            # CSM has custom ops without an MPS kernel yet; fall back to CPU for just those ops
            # instead of crashing outright. Slower for that one op, not for the whole model.
            os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        else:
            os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
        from audio.model import CSMAudioGenerator

        self.device = device
        say("Loading the voice model onto your GPU (the first run downloads a few GB)...")
        try:
            self.csm = CSMAudioGenerator("sesame/csm-1b", device=device)
        except Exception as e:
            raise _explain_load_error(e) from e

        if device.startswith("cuda"):
            if get_env("KAKI_USE_JACOBI") == "1":
                # The shipped head mispronounces (it produced the same wrong sentence for any input);
                # keep it opt-in until it is retrained and verified with an STT round-trip.
                self.csm.apply_jacobi_head(checkpoint)
            else:
                self.csm.apply_fast_depth()

        say("Tuning voice...")
        self.voice = None
        self.set_voice(*(voice or (None, None)))
        say("Warming up...")
        # Compile/warm kernels now so the first real request isn't slow.
        self.csm.generate_stream("Ready.", lambda b: None)
        self._log_vram("after model load")

    def set_voice(self, path: Optional[str], text: Optional[str] = None):
        """Condition every utterance on this clip (prefilled once). None -> the bundled persona."""
        if path is None:
            path, text = default_voice() or (None, None)
        if path is None:
            self.csm._default_ref = None
            self.csm._persona = None
            self.voice = None
            return
        self.csm.set_persona(prepare_clip(path), text)
        self.voice = (path, text)

    def synthesize_stream(self, text, emit, cancel):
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

    def preview(self, text, ref_path, ref_text, emit, cancel=None):
        """Speak `text` in another voice without touching the live one (its cached prefill stays intact)."""
        self.csm.generate_stream(text, emit, cancel, reference_audio_path=prepare_clip(ref_path),
                                 reference_text=ref_text or None)

    def info(self) -> dict:
        import torch
        out = {"device": self.device}
        if self.device.startswith("cuda") and torch.cuda.is_available():
            idx = torch.device(self.device).index or 0
            props = torch.cuda.get_device_properties(idx)
            out.update(gpu=props.name, vram_gb=round(props.total_memory / 1e9, 1),
                       vram_used_gb=round(torch.cuda.memory_reserved(idx) / 1e9, 1))
        elif self.device == "mps":
            apple = _apple_silicon_gpu()
            if apple:
                out.update(gpu=apple["name"], vram_gb=apple["vram_gb"])
        return out

    def _log_vram(self, label=""):
        import torch
        if torch.cuda.is_available():
            print(f"[VRAM] {label}: {torch.cuda.memory_allocated() / 1e9:.2f}GB allocated / "
                  f"{torch.cuda.memory_reserved() / 1e9:.2f}GB reserved")

    def close(self):
        import torch
        self.csm = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif self.device == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()


def _clip_payload(path: str) -> dict:
    if os.path.getsize(path) > MAX_VOICE_UPLOAD_BYTES:
        raise TTSError("That voice clip is too large to upload (16 MB max).", "Use a 5-20 second WAV.")
    with open(path, "rb") as f:
        return {"audio_b64": base64.b64encode(f.read()).decode("ascii")}


def _ndjson(resp, cancel=None):
    raw = resp.raw
    raw.decode_content = True
    while True:
        if cancel is not None and cancel.is_set():
            return
        line = raw.readline()
        if not line:
            return
        line = line.strip()
        if line:
            yield json.loads(line)


class RemoteTTS:
    """A GPU worker (gpu_worker.py) reached over HTTP(S). One request per sentence, audio streamed back."""

    kind = "remote"

    def __init__(self, url: str, token: str):
        from core.settings import normalize_worker_url

        self.url = normalize_worker_url(url)
        if not self.url:
            raise TTSError("Enter your GPU worker's address.", "gpu_worker.py prints it when it starts.")
        if not token:
            raise TTSError("Enter your GPU worker's token.", "gpu_worker.py prints it when it starts.")
        self.token = token
        self.http = requests.Session()     # keep-alive: one TLS handshake, not one per sentence
        self.voice = None
        self.last_info = {}

    def _headers(self):
        return {"Authorization": f"Bearer {self.token}", "Accept-Encoding": "identity"}

    def _check_status(self, r):
        if r.status_code == 401:
            raise TTSError("The GPU worker rejected the token.",
                           "Copy the token printed by gpu_worker.py (it's also saved in .worker_token on that machine).")
        if r.status_code == 404:
            raise TTSError("That address answered, but it isn't a Kaki GPU worker.",
                           "Check the address points at the worker's port (8001 by default).")
        if r.status_code == 503:
            raise TTSError("The GPU worker is still loading the voice model.", "Give it a minute.")
        if r.status_code >= 400:
            raise TTSError(f"The GPU worker returned an error ({r.status_code}).", "Its console has the details.")

    def check(self) -> dict:
        """GET /v1/info. Raises TTSError; returns the worker's info plus round-trip latency."""
        t0 = time.time()
        try:
            r = requests.get(f"{self.url}/v1/info", headers=self._headers(), timeout=(6, 15))
        except (requests.ConnectionError, requests.Timeout):
            raise TTSError(f"Can't reach a GPU worker at {self.url}.",
                           "Check the address, and that gpu_worker.py is running on the GPU machine "
                           "(its window prints the exact address to paste).") from None
        self._check_status(r)
        try:
            info = r.json()
        except ValueError:
            raise TTSError("That address answered, but it isn't a Kaki GPU worker.",
                           "Check the address points at the worker's port (8001 by default).") from None
        info["latency_ms"] = int((time.time() - t0) * 1000)
        self.last_info = info
        return info

    def _stream(self, route, body, emit, cancel):
        """POST to a streaming route and emit PCM as it arrives. Returns seconds to first audio, or None."""
        t0, first = time.time(), None
        try:
            resp = self.http.post(f"{self.url}{route}", json=body, headers=self._headers(), stream=True, timeout=(6, 60))
        except (requests.ConnectionError, requests.Timeout):
            raise TTSError("Lost the connection to the GPU worker.", "Check that it's still running.") from None
        try:
            self._check_status(resp)
            for ev in _ndjson(resp, cancel):
                kind = ev.get("type")
                if kind == "audio":
                    if first is None:
                        first = time.time() - t0
                    emit(base64.b64decode(ev["pcm"]))
                elif kind == "error":
                    raise TTSError(f"GPU worker: {ev.get('message') or 'synthesis failed'}")
                elif kind == "done":
                    break
        except (requests.ConnectionError, requests.exceptions.ChunkedEncodingError):
            if cancel is None or not cancel.is_set():
                raise TTSError("Lost the connection to the GPU worker mid-sentence.", "Check that it's still running.") from None
        finally:
            resp.close()       # on barge-in this drops the connection, which cancels work on the worker
        return first

    def synthesize_stream(self, text, emit, cancel):
        t0 = time.time()
        first = self._stream("/v1/tts/stream", {"text": text}, emit, cancel)
        if first is not None:
            print(f"[Remote CSM] '{text[:40]}' first audio {first:.2f}s (incl. network), done in {time.time() - t0:.2f}s")

    def preview(self, text, ref_path, ref_text, emit, cancel=None):
        """Speak `text` in another voice without touching the worker's live voice."""
        self._stream("/v1/tts/preview", {"text": text, "ref_text": ref_text or "", **_clip_payload(ref_path)}, emit, cancel)

    def set_voice(self, path: Optional[str], text: Optional[str] = None):
        """Upload the reference clip so the remote voice matches the local one. None -> worker default."""
        body = {"reset": True} if path is None else {"text": text or "", **_clip_payload(path)}
        try:
            r = requests.post(f"{self.url}/v1/voice", json=body, headers=self._headers(), timeout=(6, 180))
        except (requests.ConnectionError, requests.Timeout):
            raise TTSError("Couldn't send the voice clip to the GPU worker.", "Check that it's still running.") from None
        self._check_status(r)
        self.voice = (path, text) if path else None

    def info(self) -> dict:
        return dict(self.last_info)

    def close(self):
        self.http.close()


GOOGLE_TTS_ENGINES = ("auto", "gtts", "cloud", "gemini")
DEFAULT_GOOGLE_CLOUD_VOICE = "en-US-Neural2-F"
DEFAULT_GEMINI_TTS_MODEL = "gemini-3.8-flash-lite-tts"
DEFAULT_GEMINI_TTS_VOICE = "Kore"
GEMINI_TTS_FALLBACK_MODELS = ("gemini-3.8-flash-tts",)
GEMINI_TTS_GENERATE_FALLBACK_MODELS = (
    "gemini-2.5-flash-preview-tts",
    "gemini-3.1-flash-tts-preview",
    "gemini-2.5-pro-preview-tts",
)
GOOGLE_CLOUD_TTS_URL = "https://texttospeech.googleapis.com/v1/text:synthesize"
GEMINI_INTERACTIONS_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
SARVAM_TTS_URL = "https://api.sarvam.ai/text-to-speech"
DEFAULT_SARVAM_MODEL = "bulbul:v3"
DEFAULT_SARVAM_SPEAKER = "priya"
_PCM_CHUNK_BYTES = (SAMPLE_RATE * 2 * 3) // 10  # 14400 bytes (~0.3 s of 24 kHz int16 mono PCM)
_LANG_CODES = {
    "en": "en-US", "hi": "hi-IN", "te": "te-IN", "es": "es-ES",
    "fr": "fr-FR", "de": "de-DE", "ja": "ja-JP", "ko": "ko-KR", "pt": "pt-BR",
}
_VOICE_LANG_RE = re.compile(r"^([A-Za-z]{2,3}-[A-Za-z]{2})-")


def _detect_indic_lang(text: str) -> str:
    """Return 'te-IN' for Telugu script, 'hi-IN' for Devanagari, else ''."""
    for ch in text or "":
        code = ord(ch)
        if 0x0C00 <= code <= 0x0C7F:
            return "te-IN"
        if 0x0900 <= code <= 0x097F:
            return "hi-IN"
    return ""


def _resolve_sarvam_key() -> str:
    """Look up SARVAM_API_KEY from env first, then ~/AgentWorkspace/secrets.json (no restart needed)."""
    key = (get_env("SARVAM_API_KEY") or "").strip()
    if key:
        return key
    try:
        from tools.laptop import default_workspace_dir
        secrets_path = os.path.join(default_workspace_dir(), "secrets.json")
        if os.path.isfile(secrets_path):
            with open(secrets_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return str(data.get("SARVAM_API_KEY") or "").strip()
    except Exception:
        pass
    return ""


class SarvamTTS:
    """Sarvam AI Bulbul TTS backend (Indic-native, strong Telugu/Tenglish prosody)."""

    kind = "sarvam"

    def __init__(
        self,
        api_key: str,
        model: str = "",
        speaker: str = "",
        http: Optional[requests.Session] = None,
    ):
        self.api_key = (api_key or "").strip()
        if not self.api_key:
            raise TTSError("Sarvam TTS needs SARVAM_API_KEY.")
        self.model = (model or get_env("SARVAM_TTS_MODEL") or DEFAULT_SARVAM_MODEL).strip()
        self.speaker = (speaker or get_env("SARVAM_TTS_SPEAKER") or DEFAULT_SARVAM_SPEAKER).strip()
        self.http = http or requests.Session()
        self._owns_http = http is None

    def synthesize_stream(self, text: str, emit, cancel=None, lang_code: str = "te-IN"):
        clean = (text or "").strip()
        if not clean or (cancel is not None and cancel.is_set()):
            return
        body = {
            "text": clean,
            "target_language_code": lang_code or "te-IN",
            "model": self.model,
            "speaker": self.speaker,
            "speech_sample_rate": SAMPLE_RATE,
        }
        headers = {
            "api-subscription-key": self.api_key,
            "Content-Type": "application/json",
        }
        try:
            resp = self.http.post(SARVAM_TTS_URL, json=body, headers=headers, timeout=(6, 30))
        except (requests.ConnectionError, requests.Timeout):
            raise TTSError("Couldn't reach Sarvam AI TTS.") from None
        if resp.status_code >= 400:
            detail = (resp.text or "")[:200]
            raise TTSError(f"Sarvam AI TTS error ({resp.status_code}): {detail}")
        if cancel is not None and cancel.is_set():
            return
        try:
            audios = resp.json().get("audios") or []
        except ValueError:
            raise TTSError("Sarvam AI TTS returned an unreadable response.") from None
        if not audios or not audios[0]:
            raise TTSError("Sarvam AI TTS returned empty audio.")
        pcm = _wav_bytes_to_pcm24k(base64.b64decode(audios[0]))
        _emit_pcm_chunks(pcm, emit, cancel)

    def close(self):
        if self._owns_http:
            self.http.close()


def _emit_pcm_chunks(pcm: bytes, emit, cancel=None):
    """Emit raw 24 kHz int16 mono PCM bytes in ~0.3 s chunks, honoring cancellation."""
    if not pcm:
        return
    if len(pcm) % 2 == 1:
        pcm = pcm[:-1]
    for i in range(0, len(pcm), _PCM_CHUNK_BYTES):
        if cancel is not None and cancel.is_set():
            return
        emit(pcm[i : i + _PCM_CHUNK_BYTES])


def _decode_audio_to_pcm24k(audio_bytes: bytes) -> bytes:
    """Decode encoded audio bytes (e.g. MP3 or WAV) into raw 24 kHz int16 mono PCM using PyAV."""
    import io

    try:
        import av
    except ImportError:
        raise TTSError("PyAV isn't installed for decoding Google TTS audio.", "Run: pip install av") from None
    try:
        resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
        chunks = []
        with av.open(io.BytesIO(audio_bytes)) as container:
            if not container.streams.audio:
                raise TTSError("Google TTS returned audio with no decodable audio stream.")
            stream = container.streams.audio[0]
            for frame in container.decode(stream):
                for rframe in resampler.resample(frame):
                    chunks.append(rframe.to_ndarray().astype("<i2", copy=False).tobytes())
            for rframe in resampler.resample(None):
                chunks.append(rframe.to_ndarray().astype("<i2", copy=False).tobytes())
        return b"".join(chunks)
    except TTSError:
        raise
    except Exception as e:
        raise TTSError(f"Couldn't decode Google TTS audio: {str(e)[:200]}") from e


def _wav_bytes_to_pcm24k(wav_bytes: bytes) -> bytes:
    """Strip WAV header directly when already 24 kHz mono 16-bit PCM, else decode via PyAV."""
    import io
    import wave

    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            if wf.getnchannels() == 1 and wf.getsampwidth() == 2 and wf.getframerate() == SAMPLE_RATE:
                return wf.readframes(wf.getnframes())
    except (wave.Error, EOFError, OSError):
        pass
    return _decode_audio_to_pcm24k(wav_bytes)


def _cloud_language_code(voice: str, lang: str) -> str:
    m = _VOICE_LANG_RE.match((voice or "").strip())
    if m:
        return m.group(1)
    lang = (lang or "").strip()
    if "-" in lang or "_" in lang:
        return lang.replace("_", "-")
    return _LANG_CODES.get(lang.lower(), "en-US")


def _google_http_error(label: str, status: int, detail: str = "") -> TTSError:
    snippet = f": {detail[:200]}" if detail else ""
    if status in (401, 403):
        return TTSError(
            f"{label} rejected the API key ({status}){snippet}.",
            "Check your API key and confirm the Text-to-Speech / Gemini API is enabled for that project.",
        )
    if status == 429:
        return TTSError(
            f"{label} quota or rate limit exceeded ({status}){snippet}.",
            "Wait a moment, check your quota, or switch Engine to gTTS (free, no key).",
        )
    if status == 400:
        return TTSError(
            f"{label} rejected the request ({status}){snippet}.",
            "Check the voice name, language code, and model settings.",
        )
    if status >= 500:
        return TTSError(f"{label} had a server error ({status}){snippet}.", "Try again in a moment.")
    return TTSError(f"{label} returned an error ({status}){snippet}.")


def _sse_json_events(resp, cancel=None):
    """Yield parsed JSON objects from SSE `data:` lines immediately as they arrive."""
    raw = resp.raw
    raw.decode_content = True
    while True:
        if cancel is not None and cancel.is_set():
            return
        line = raw.readline()
        if not line:
            return
        text = line.decode("utf-8", errors="replace").strip()
        if not text.startswith("data:"):
            continue
        payload = text[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            yield json.loads(payload)
        except ValueError:
            continue


class GoogleTTS:
    """
    Google TTS backend with no GPU or PyTorch required.

    Engines:
      gtts    free Google Translate TTS via gTTS + PyAV decode to 24 kHz mono PCM (0 API tokens)
      cloud   Google Cloud Text-to-Speech REST API (LINEAR16 24 kHz PCM, X-Goog-Api-Key)
      gemini  Gemini Developer API streaming TTS (raw audio/l16 24 kHz PCM via v1beta/interactions)
      auto    picks 'cloud' when api_key is set, otherwise 'gtts'
    """

    kind = "google"

    def __init__(
        self,
        engine: str = "auto",
        voice: str = "",
        lang: str = "en",
        tld: str = "com",
        api_key: str = "",
        gemini_api_key: str = "",
        model: str = DEFAULT_GEMINI_TTS_MODEL,
        speaking_rate: float = 1.0,
    ):
        requested = (engine or "auto").strip().lower()
        if requested not in GOOGLE_TTS_ENGINES:
            raise TTSError(
                f"Unknown Google TTS engine '{requested}'.",
                f"Choose one of: {', '.join(GOOGLE_TTS_ENGINES)}.",
            )
        self.requested_engine = requested
        self.api_key = (api_key or "").strip()
        self.gemini_api_key = (gemini_api_key or "").strip()
        self.engine = ("cloud" if self.api_key else "gtts") if requested == "auto" else requested
        self.voice = (voice or "").strip()
        self.lang = (lang or "en").strip()
        self.tld = (tld or "com").strip()
        self.model = (model or DEFAULT_GEMINI_TTS_MODEL).strip()
        self.speaking_rate = min(4.0, max(0.25, float(speaking_rate or 1.0)))

        if self.engine == "gtts":
            missing = [pkg for mod, pkg in (("gtts", "gTTS"), ("av", "av")) if importlib.util.find_spec(mod) is None]
            if missing:
                raise TTSError(
                    f"Google TTS (gTTS) needs missing package(s): {', '.join(missing)}.",
                    f"Install them with: pip install {' '.join(missing)}",
                )
        elif self.engine == "cloud" and not self.api_key:
            raise TTSError(
                "Google Cloud TTS needs an API key.",
                "Set GOOGLE_TTS_API_KEY in .env or Settings > Voice, or switch Engine to gTTS (free, no key).",
            )
        elif self.engine == "gemini" and not (self.api_key or self.gemini_api_key):
            raise TTSError(
                "Gemini TTS needs a Gemini API key.",
                "Add your Gemini API key in Settings > Brain (or Settings > Voice), or switch Engine to gTTS (free, no key).",
            )

        self.http = requests.Session()
        self.ref_voice = None
        self.last_runtime_engine = ""
        self._model_cooldowns: dict = {}

    def set_voice(self, path: Optional[str], text: Optional[str] = None):
        self.ref_voice = (path, text) if path else None

    def synthesize_stream(self, text, emit, cancel=None):
        clean = (text or "").strip()
        if not clean or (cancel is not None and cancel.is_set()):
            return
        t0 = time.time()
        state = {"first": None, "samples": 0}

        def on_audio(pcm):
            if state["first"] is None:
                state["first"] = time.time() - t0
            state["samples"] += len(pcm) // 2
            emit(pcm)

        indic_lang = _detect_indic_lang(clean)
        sarvam_key = _resolve_sarvam_key()
        if sarvam_key and (indic_lang or (get_env("KAKI_SARVAM_ALL") or "").strip() == "1"):
            try:
                SarvamTTS(api_key=sarvam_key, http=self.http).synthesize_stream(
                    clean, on_audio, cancel, lang_code=indic_lang or "en-IN"
                )
                dur = state["samples"] / SAMPLE_RATE
                total = time.time() - t0
                if dur:
                    self.last_runtime_engine = f"sarvam ({indic_lang or 'en-IN'})"
                    print(
                        f"[Sarvam TTS/bulbul] '{clean[:40]}' first audio {state['first']:.2f}s, "
                        f"{dur:.1f}s audio in {total:.2f}s (RTF {total / dur:.2f})"
                    )
                return
            except Exception as exc:
                print(f"[Sarvam TTS/bulbul] failed ({exc!r}), falling back to {self.engine}")
                if cancel is not None and cancel.is_set():
                    return

        if self.engine == "gtts":
            self.last_runtime_engine = f"gTTS ({self.lang or 'en'})"
            self._synth_gtts(clean, on_audio, cancel)
        elif self.engine == "cloud":
            self.last_runtime_engine = f"google-cloud ({self.voice or DEFAULT_GOOGLE_CLOUD_VOICE})"
            self._synth_cloud(clean, on_audio, cancel)
        else:
            self._synth_gemini(clean, on_audio, cancel)

        dur = state["samples"] / SAMPLE_RATE
        total = time.time() - t0
        if dur:
            print(f"[Google TTS/{self.engine}] '{clean[:40]}' first audio {state['first']:.2f}s, {dur:.1f}s audio in {total:.2f}s (RTF {total / dur:.2f})")

    def _synth_gtts(self, text, emit, cancel, lang_override: str = ""):
        import io

        try:
            from gtts import gTTS

            lang = (lang_override or self.lang or "en").strip()
            buf = io.BytesIO()
            gTTS(text=text, lang=lang, tld=self.tld or "com").write_to_fp(buf)
            if cancel is not None and cancel.is_set():
                return
            pcm = _decode_audio_to_pcm24k(buf.getvalue())
            _emit_pcm_chunks(pcm, emit, cancel)
        except TTSError:
            raise
        except Exception as e:
            raise TTSError(
                f"Google TTS (gTTS) failed: {str(e)[:200]}",
                "Check your internet connection or switch to Cloud/Browser voice.",
            ) from e

    def _synth_cloud(self, text, emit, cancel):
        voice_name = self.voice or DEFAULT_GOOGLE_CLOUD_VOICE
        lang_code = _cloud_language_code(voice_name, self.lang)
        body = {
            "input": {"text": text},
            "voice": {"languageCode": lang_code, "name": voice_name},
            "audioConfig": {
                "audioEncoding": "LINEAR16",
                "sampleRateHertz": SAMPLE_RATE,
                "speakingRate": self.speaking_rate,
            },
        }
        headers = {"X-Goog-Api-Key": self.api_key, "Content-Type": "application/json"}
        try:
            resp = self.http.post(GOOGLE_CLOUD_TTS_URL, json=body, headers=headers, timeout=(6, 30))
        except (requests.ConnectionError, requests.Timeout):
            raise TTSError("Couldn't reach Google Cloud Text-to-Speech.", "Check your internet connection and retry.") from None
        if resp.status_code >= 400:
            detail = ""
            try:
                err = resp.json().get("error") or {}
                detail = err.get("message", "") if isinstance(err, dict) else str(err)
            except ValueError:
                detail = resp.text or ""
            raise _google_http_error("Google Cloud TTS", resp.status_code, detail)
        if cancel is not None and cancel.is_set():
            return
        try:
            audio_b64 = resp.json().get("audioContent") or ""
        except ValueError:
            raise TTSError("Google Cloud TTS returned an unreadable response.") from None
        if not audio_b64:
            raise TTSError("Google Cloud TTS returned empty audio.")
        pcm = _wav_bytes_to_pcm24k(base64.b64decode(audio_b64))
        _emit_pcm_chunks(pcm, emit, cancel)

    def _synth_gemini(self, text, emit, cancel):
        key = self.api_key or self.gemini_api_key
        voice_name = self.voice or DEFAULT_GEMINI_TTS_VOICE
        headers = {
            "x-goog-api-key": key,
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "Accept-Encoding": "identity",
        }
        models = []
        for m in (self.model, *GEMINI_TTS_FALLBACK_MODELS):
            if m and m not in models:
                models.append(m)

        last_err = None
        now_mono = time.monotonic()
        for model in models:
            if cancel is not None and cancel.is_set():
                return
            if self._model_cooldowns.get(model, 0.0) > now_mono:
                continue
            body = {
                "model": model,
                "input": [{"type": "user_input", "content": [{"type": "text", "text": text}]}],
                "response_format": {"type": "audio", "mime_type": "audio/l16", "sample_rate": SAMPLE_RATE},
                "generation_config": {"speech_config": [{"voice": voice_name}]},
                "stream": True,
            }
            try:
                resp = self.http.post(
                    GEMINI_INTERACTIONS_URL, json=body, headers=headers, stream=True, timeout=(6, 60)
                )
            except (requests.ConnectionError, requests.Timeout) as exc:
                last_err = TTSError(f"Couldn't reach Gemini TTS ({type(exc).__name__}).", "Check your internet connection and retry.")
                print(f"[Google TTS/gemini] {model} network error ({type(exc).__name__}), falling back...")
                continue
            try:
                if resp.status_code >= 400:
                    detail = ""
                    try:
                        err = resp.json().get("error") or {}
                        detail = err.get("message", "") if isinstance(err, dict) else str(err)
                    except ValueError:
                        detail = resp.text or ""
                    last_err = _google_http_error("Gemini TTS", resp.status_code, detail)
                    if resp.status_code == 429:
                        self._model_cooldowns[model] = time.monotonic() + 300.0
                    print(f"[Google TTS/gemini] {model} HTTP {resp.status_code}, falling back...")
                    continue
                pcm_buf = bytearray()
                for ev in _sse_json_events(resp, cancel):
                    if cancel is not None and cancel.is_set():
                        return
                    if ev.get("event_type") == "step.delta":
                        delta = ev.get("delta") or {}
                        if delta.get("type") == "audio" and delta.get("data"):
                            pcm_buf.extend(base64.b64decode(delta["data"]))
                if pcm_buf:
                    self.last_runtime_engine = f"gemini ({model} / {voice_name})"
                    _emit_pcm_chunks(bytes(pcm_buf), emit, cancel)
                    return
                print(f"[Google TTS/gemini] {model} returned empty audio, falling back...")
            finally:
                resp.close()

        # Fallback to Gemini generateContent neural TTS models (separate quota pool from interactions).
        for model in GEMINI_TTS_GENERATE_FALLBACK_MODELS:
            if cancel is not None and cancel.is_set():
                return
            if self._model_cooldowns.get(model, 0.0) > time.monotonic():
                continue
            gc_url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            gc_body = {
                "contents": [{"parts": [{"text": text}]}],
                "generationConfig": {
                    "responseModalities": ["AUDIO"],
                    "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice_name}}},
                },
            }
            try:
                resp = self.http.post(gc_url, params={"key": key}, json=gc_body, timeout=(6, 45))
            except (requests.ConnectionError, requests.Timeout) as exc:
                last_err = TTSError(f"Couldn't reach Gemini TTS ({type(exc).__name__}).", "Check your internet connection and retry.")
                print(f"[Google TTS/gemini] {model} network error ({type(exc).__name__}), falling back...")
                continue
            try:
                if resp.status_code >= 400:
                    detail = ""
                    try:
                        err = resp.json().get("error") or {}
                        detail = err.get("message", "") if isinstance(err, dict) else str(err)
                    except ValueError:
                        detail = resp.text or ""
                    last_err = _google_http_error("Gemini TTS", resp.status_code, detail)
                    if resp.status_code == 429:
                        self._model_cooldowns[model] = time.monotonic() + 300.0
                    print(f"[Google TTS/gemini] {model} HTTP {resp.status_code}, falling back...")
                    continue
                data = resp.json()
                parts = (((data.get("candidates") or [{}])[0].get("content") or {}).get("parts") or [])
                pcm_buf = bytearray()
                for part in parts:
                    inline = part.get("inlineData") if isinstance(part, dict) else None
                    if inline and inline.get("data"):
                        pcm_buf.extend(base64.b64decode(inline["data"]))
                if len(pcm_buf) % 2:
                    pcm_buf.pop()
                if pcm_buf:
                    self.last_runtime_engine = f"gemini ({model} / {voice_name})"
                    print(f"[Google TTS/gemini] using {model} ({voice_name})")
                    _emit_pcm_chunks(bytes(pcm_buf), emit, cancel)
                    return
                print(f"[Google TTS/gemini] {model} returned empty audio, falling back...")
            except Exception as exc:
                print(f"[Google TTS/gemini] {model} parse error ({type(exc).__name__}), falling back...")
                continue
            finally:
                resp.close()

        if cancel is None or not cancel.is_set():
            indic = _detect_indic_lang(text)
            fallback_lang = "te" if indic == "te-IN" else ("hi" if indic == "hi-IN" else (self.lang or "en"))
            self.last_runtime_engine = f"gTTS fallback ({fallback_lang})"
            print(f"[Google TTS/gemini] falling back to gTTS ({fallback_lang})")
            self._synth_gtts(text, emit, cancel, lang_override=fallback_lang)
            return
        if last_err is not None:
            raise last_err

    def preview(self, text, ref_path=None, ref_text=None, emit=None, cancel=None):
        self.synthesize_stream(text, emit, cancel)

    def info(self) -> dict:
        voice = self.voice or (
            DEFAULT_GOOGLE_CLOUD_VOICE if self.engine == "cloud"
            else DEFAULT_GEMINI_TTS_VOICE if self.engine == "gemini"
            else f"gTTS ({self.lang})"
        )
        out = {"engine": self.engine, "voice": voice, "lang": self.lang}
        if self.engine == "gemini":
            out["model"] = self.model
        return out

    def close(self):
        self.http.close()
