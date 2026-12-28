"""Unit and integration tests for the GoogleTTS backend and 'google' voice mode."""

import asyncio
import base64
import io
import json
import sys
import threading
import time
import types
import wave
from unittest.mock import MagicMock

import numpy as np
import pytest

from audio.pipeline import CSMPipeline
from audio.tts_backends import (
    GEMINI_INTERACTIONS_URL,
    GOOGLE_CLOUD_TTS_URL,
    SAMPLE_RATE,
    GoogleTTS,
    TTSError,
    _PCM_CHUNK_BYTES,
    _cloud_language_code,
    _decode_audio_to_pcm24k,
    _wav_bytes_to_pcm24k,
)
from core.engine import Engine
from core.settings import VOICE_MODES, Settings


def _make_mp3_bytes(duration_s: float = 0.7, freq: float = 440.0, rate: int = 24000) -> bytes:
    """Synthesize a valid in-memory MP3 using PyAV (no network required)."""
    import av

    buf = io.BytesIO()
    with av.open(buf, mode="w", format="mp3") as container:
        stream = container.add_stream("mp3", rate=rate)
        t = np.arange(int(rate * duration_s), dtype=np.float32) / rate
        samples = (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
        frame = av.AudioFrame.from_ndarray(samples.reshape(1, -1), format="fltp", layout="mono")
        frame.sample_rate = rate
        for pkt in stream.encode(frame):
            container.mux(pkt)
        for pkt in stream.encode(None):
            container.mux(pkt)
    return buf.getvalue()


def _make_wav_bytes(pcm: bytes, rate: int = SAMPLE_RATE, channels: int = 1, sampwidth: int = 2) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(rate)
        wf.writeframes(pcm)
    return buf.getvalue()


def test_decode_audio_to_pcm24k_from_mp3():
    mp3 = _make_mp3_bytes(duration_s=0.5, rate=22050)
    pcm = _decode_audio_to_pcm24k(mp3)
    assert len(pcm) > 0
    assert len(pcm) % 2 == 0
    # ~0.5 s at 24 kHz int16 mono = ~24000 bytes (allow codec padding tolerance)
    assert 16000 <= len(pcm) <= 32000


def test_gtts_synthesize_stream_chunks_and_cancel(monkeypatch):
    mp3 = _make_mp3_bytes(duration_s=1.0, rate=24000)

    class FakeGTTS:
        def __init__(self, text, lang="en", tld="com"):
            self.text = text
            self.lang = lang
            self.tld = tld

        def write_to_fp(self, fp):
            fp.write(mp3)

    import importlib.machinery

    fake_mod = types.ModuleType("gtts")
    fake_mod.__spec__ = importlib.machinery.ModuleSpec("gtts", None)
    fake_mod.gTTS = FakeGTTS
    monkeypatch.setitem(sys.modules, "gtts", fake_mod)

    tts = GoogleTTS(engine="gtts", lang="en", tld="co.in")
    chunks = []
    tts.synthesize_stream("Hello from Google TTS.", chunks.append)
    assert len(chunks) >= 2
    assert all(len(c) <= _PCM_CHUNK_BYTES and len(c) % 2 == 0 for c in chunks)
    total = sum(len(c) for c in chunks)
    assert total > _PCM_CHUNK_BYTES

    # Cancellation stops emission early.
    cancel = threading.Event()
    cancelled_chunks = []

    def stop_after_one(c):
        cancelled_chunks.append(c)
        cancel.set()

    tts.synthesize_stream("Stop after the first chunk.", stop_after_one, cancel=cancel)
    assert len(cancelled_chunks) == 1
    tts.close()


def test_cloud_tts_strips_wav_header_and_sends_key():
    raw_pcm = (np.arange(16000, dtype=np.int16) % 500).astype("<i2").tobytes()
    wav_bytes = _make_wav_bytes(raw_pcm, rate=SAMPLE_RATE)
    assert _wav_bytes_to_pcm24k(wav_bytes) == raw_pcm

    tts = GoogleTTS(engine="cloud", api_key="cloud-test-key", voice="en-US-Wavenet-D", lang="en", speaking_rate=1.1)
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"audioContent": base64.b64encode(wav_bytes).decode("ascii")}
    tts.http.post = MagicMock(return_value=mock_resp)

    chunks = []
    tts.synthesize_stream("Testing Cloud TTS.", chunks.append)
    assert b"".join(chunks) == raw_pcm
    assert all(len(c) <= _PCM_CHUNK_BYTES for c in chunks)

    url, kwargs = tts.http.post.call_args.args[0], tts.http.post.call_args.kwargs
    assert url == GOOGLE_CLOUD_TTS_URL
    assert kwargs["headers"]["X-Goog-Api-Key"] == "cloud-test-key"
    assert kwargs["json"]["voice"] == {"languageCode": "en-US", "name": "en-US-Wavenet-D"}
    assert kwargs["json"]["audioConfig"]["audioEncoding"] == "LINEAR16"
    assert kwargs["json"]["audioConfig"]["sampleRateHertz"] == SAMPLE_RATE
    assert kwargs["json"]["audioConfig"]["speakingRate"] == 1.1

    for code in (401, 403, 429):
        err_resp = MagicMock()
        err_resp.status_code = code
        err_resp.json.return_value = {"error": {"message": f"http {code}"}}
        tts.http.post = MagicMock(return_value=err_resp)
        with pytest.raises(TTSError):
            tts.synthesize_stream("Should fail.", chunks.append)
    tts.close()


def test_cloud_language_code_resolution():
    assert _cloud_language_code("te-IN-Standard-A", "en") == "te-IN"
    assert _cloud_language_code("en-US-Neural2-F", "en") == "en-US"
    assert _cloud_language_code("", "en_GB") == "en-GB"
    assert _cloud_language_code("", "te") == "te-IN"
    assert _cloud_language_code("", "unknown") == "en-US"


def test_gemini_tts_streaming_sse_and_key_fallback():
    pcm1 = np.full(4000, 100, dtype="<i2").tobytes()
    pcm2 = np.full(4000, -100, dtype="<i2").tobytes()
    sse_lines = [
        json.dumps({"event_type": "step.delta", "delta": {"type": "audio", "data": base64.b64encode(pcm1).decode()}}),
        json.dumps({"event_type": "step.delta", "delta": {"type": "text", "text": "ignore"}}),
        json.dumps({"event_type": "step.delta", "delta": {"type": "audio", "data": base64.b64encode(pcm2).decode()}}),
        "[DONE]",
    ]
    raw_bytes = "".join(f"data: {line}\n\n" for line in sse_lines).encode("utf-8")

    class FakeResp:
        status_code = 200
        raw = io.BytesIO(raw_bytes)
        closed = False

        def close(self):
            self.closed = True

    fake_resp = FakeResp()
    tts = GoogleTTS(engine="gemini", gemini_api_key="gem-fallback-key", voice="Aoede", model="gemini-3.8-flash-lite-tts")
    tts.http.post = MagicMock(return_value=fake_resp)

    chunks = []
    tts.synthesize_stream("Hello from Gemini TTS.", chunks.append)
    assert b"".join(chunks) == pcm1 + pcm2
    assert fake_resp.closed is True

    url, kwargs = tts.http.post.call_args.args[0], tts.http.post.call_args.kwargs
    assert url == GEMINI_INTERACTIONS_URL
    assert kwargs["headers"]["x-goog-api-key"] == "gem-fallback-key"
    assert kwargs["json"]["model"] == "gemini-3.8-flash-lite-tts"
    assert kwargs["json"]["generation_config"]["speech_config"] == [{"voice": "Aoede"}]
    assert kwargs["json"]["response_format"]["mime_type"] == "audio/l16"
    assert kwargs["json"]["stream"] is True
    assert tts.info()["model"] == "gemini-3.8-flash-lite-tts"
    tts.close()


def test_auto_engine_and_missing_key_errors():
    free = GoogleTTS(engine="auto")
    assert free.engine == "gtts"
    free.close()

    cloud = GoogleTTS(engine="auto", api_key="some-key")
    assert cloud.engine == "cloud"
    cloud.close()

    with pytest.raises(TTSError):
        GoogleTTS(engine="cloud", api_key="")
    with pytest.raises(TTSError):
        GoogleTTS(engine="gemini", api_key="", gemini_api_key="")
    with pytest.raises(TTSError):
        GoogleTTS(engine="bogus")


def test_settings_and_engine_google_mode(tmp_path):
    assert "google" in VOICE_MODES
    s = Settings(str(tmp_path / "settings.json"))
    s.update({
        "voice": {
            "mode": "google",
            "google_engine": "gtts",
            "google_lang": "en",
            "google_api_key": "AIzaSySecretKey123456",
            "google_speaking_rate": 1.25,
        }
    })
    pub = s.public()
    assert pub["voice"]["mode"] == "google"
    assert pub["voice"]["google_api_key"] == {"set": True, "hint": "••••3456"}
    assert "AIzaSySecretKey123456" not in json.dumps(pub)

    with pytest.raises(ValueError):
        s.update({"voice": {"google_engine": "invalid"}})
    with pytest.raises(ValueError):
        s.update({"voice": {"google_speaking_rate": 5.0}})

    # Engine starts google mode directly into ready even when onboarded is False.
    s2 = Settings(str(tmp_path / "settings2.json"))
    s2.update({"onboarded": False, "voice": {"mode": "google", "google_engine": "gtts", "google_lang": "en"}})
    eng = Engine(s2)
    try:
        eng.start()
        deadline = time.time() + 5.0
        while eng.voice_state["state"] == "loading" and time.time() < deadline:
            time.sleep(0.05)
        st = eng.status()
        assert st["voice"]["state"] == "ready", st["voice"]
        assert st["voice"]["mode"] == "google"
        assert st["voice"]["engine"] == "gtts"
    finally:
        if eng.tts is not None:
            eng.tts.close()
        eng.shutdown()


def test_pipeline_stream_reply_with_google_tts_and_tags(monkeypatch):
    mp3 = _make_mp3_bytes(duration_s=0.4, rate=24000)

    class FakeGTTS:
        def __init__(self, text, lang="en", tld="com"):
            self.text = text

        def write_to_fp(self, fp):
            fp.write(mp3)

    import importlib.machinery

    fake_mod = types.ModuleType("gtts")
    fake_mod.__spec__ = importlib.machinery.ModuleSpec("gtts", None)
    fake_mod.gTTS = FakeGTTS
    monkeypatch.setitem(sys.modules, "gtts", fake_mod)

    class FakeBrain:
        def __init__(self):
            self.memory = []

        def sentences(self, user_text, session_id, cancel):
            yield "Hi! [pause] Glad to help. [sigh]"

        def remember(self, session_id, user_text, spoken):
            self.memory.append((user_text, list(spoken)))

    tts = GoogleTTS(engine="gtts")
    pipeline = CSMPipeline(brain=FakeBrain(), tts=tts)

    async def collect():
        return [ev async for ev in pipeline.stream_reply("hi", "sess1234", threading.Event())]

    events = asyncio.run(collect())
    texts = [ev["text"] for ev in events if ev["type"] == "text"]
    audios = [ev for ev in events if ev["type"] == "audio"]
    silences = [ev for ev in audios if not np.frombuffer(ev["pcm"], "<i2").any()]
    assert texts == ["Hi! Glad to help."]
    assert len(audios) >= 3
    assert len(silences) == 2
    assert all(ev["sample_rate"] == SAMPLE_RATE for ev in audios)
    assert pipeline.brain.memory == [("hi", ["Hi! Glad to help."])]
    tts.close()


def test_gemini_tts_429_cascade_and_gtts_fallback(monkeypatch):
    pcm = np.full(2400, 123, dtype="<i2").tobytes()
    sse_ok = (
        f"data: {json.dumps({'event_type': 'step.delta', 'delta': {'type': 'audio', 'data': base64.b64encode(pcm).decode()}})}\n\n"
        "data: [DONE]\n\n"
    ).encode("utf-8")

    class FakeResp:
        def __init__(self, status_code, body=b""):
            self.status_code = status_code
            self.raw = io.BytesIO(body)
            self.text = body.decode("utf-8", errors="ignore")

        def json(self):
            return json.loads(self.text)

        def close(self):
            pass

    calls = []

    def fake_post(url, json=None, **kwargs):
        calls.append(json["model"])
        if json["model"] == "gemini-3.8-flash-lite-tts":
            return FakeResp(429, b'{"error":{"message":"rate limit"}}')
        return FakeResp(200, sse_ok)

    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    tts = GoogleTTS(engine="gemini", gemini_api_key="test-key", voice="Achernar", model="gemini-3.8-flash-lite-tts")
    tts.http.post = fake_post
    got = []
    tts.synthesize_stream("Hello fallback test", got.append)
    assert calls == ["gemini-3.8-flash-lite-tts", "gemini-3.8-flash-tts"]
    assert b"".join(got) == pcm

    # All Gemini models return 429 -> falls back to gTTS
    gtts_called = {}

    def fake_gtts(text, emit, cancel, lang_override=""):
        gtts_called["lang"] = lang_override
        emit(pcm)

    tts.http.post = lambda *a, **kw: FakeResp(429, b'{"error":{"message":"rate limit"}}')
    tts._synth_gtts = fake_gtts
    got2 = []
    tts.synthesize_stream("నమస్కారం ఎలా ఉన్నారు", got2.append)
    assert gtts_called["lang"] == "te"
    assert b"".join(got2) == pcm
    tts.close()


def test_sarvam_bulbul_auto_routes_telugu(monkeypatch):
    from audio.tts_backends import SARVAM_TTS_URL

    pcm = np.full(2400, 42, dtype="<i2").tobytes()
    wav_bytes = _make_wav_bytes(pcm, rate=SAMPLE_RATE)

    class FakeResp:
        def __init__(self, status_code, payload):
            self.status_code = status_code
            self._payload = payload
            self.raw = io.BytesIO(payload if isinstance(payload, bytes) else b"")
            self.text = ""

        def json(self):
            return self._payload

        def close(self):
            pass

    monkeypatch.setenv("SARVAM_API_KEY", "sarvam-test-key")
    posted = []

    def fake_post(url, json=None, headers=None, **kwargs):
        posted.append((url, json, headers))
        if url == SARVAM_TTS_URL:
            return FakeResp(200, {"audios": [base64.b64encode(wav_bytes).decode()]})
        sse = (
            f"data: {globals()['json'].dumps({'event_type': 'step.delta', 'delta': {'type': 'audio', 'data': base64.b64encode(pcm).decode()}})}\n\n"
            "data: [DONE]\n\n"
        ).encode("utf-8")
        return FakeResp(200, sse)

    tts = GoogleTTS(engine="gemini", gemini_api_key="gem-key", voice="Achernar", model="gemini-3.8-flash-lite-tts")
    tts.http.post = fake_post

    te_chunks = []
    tts.synthesize_stream("నమస్కారం, ఎలా ఉన్నారు?", te_chunks.append)
    assert posted[0][0] == SARVAM_TTS_URL
    assert posted[0][1]["target_language_code"] == "te-IN"
    assert posted[0][1]["model"] == "bulbul:v3"
    assert posted[0][1]["speaker"] == "priya"
    assert posted[0][2]["api-subscription-key"] == "sarvam-test-key"
    assert b"".join(te_chunks) == pcm

    en_chunks = []
    tts.synthesize_stream("Hello there!", en_chunks.append)
    assert posted[1][0] == GEMINI_INTERACTIONS_URL
    assert b"".join(en_chunks) == pcm
    tts.close()
