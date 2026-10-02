import importlib, io, os, sys, types
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pytest
import soundfile as sf
from fastapi import FastAPI
from fastapi.testclient import TestClient

from core import config
from tests.test_studio_store import WHATSAPP, keypair, license_for

config.load_env()
H = {"X-Kaki-Studio": "1"}


class FakeEngine:
    """
    No set_system_prompt: personality is owned by the CRM, not the engine (core/persona_bridge.py).
    If persona_routes ever calls it again, tests should fail loudly rather than silently pass.
    """

    def __init__(self):
        self.voice, self.busy, self.tts = "unset", False, object()
        self.voice_state = {"state": "ready"}

    def set_voice(self, path, text=None, when_idle=False):
        self.voice = (path, text, when_idle)

    def synthesize(self, text, ref_audio_path, ref_text):
        return np.zeros(4800, dtype="<i2").tobytes(), 24000


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("KAKI_STUDIO_DIR", str(tmp_path))
    monkeypatch.setenv("KAKI_STUDIO_TRANSCRIBE", "0")
    for var in ("KAKI_LICENSE", "KAKI_LICENSE_PUBLIC_KEY", "KAKI_ALLOWED_HOSTS"):
        monkeypatch.delenv(var, raising=False)
    engine = FakeEngine()
    monkeypatch.setitem(sys.modules, "core.engine", types.SimpleNamespace(engine=engine))
    routes = importlib.import_module("core.persona_routes")
    monkeypatch.setattr(routes, "_applied_key", None)
    app = FastAPI()
    app.include_router(routes.router)
    return types.SimpleNamespace(client=TestClient(app, base_url="http://localhost:8000"), engine=engine,
                                 dir=tmp_path, monkeypatch=monkeypatch)


def unlock(env, plan="creator"):
    key, public = keypair()
    env.monkeypatch.setenv("KAKI_LICENSE_PUBLIC_KEY", public)
    r = env.client.post("/api/studio/plan/license", json={"token": license_for(key, plan=plan)}, headers=H)
    assert r.status_code == 200, r.text


def speech_wav(seconds=10.0, sr=44100, stereo=True):
    t = np.arange(int(seconds * sr)) / sr
    envelope = np.abs(np.sin(2 * np.pi * 2.2 * t)) ** 0.5
    voice = 0.4 * envelope * np.sin(2 * np.pi * (140 + 30 * np.sin(2 * np.pi * 0.7 * t)) * t)
    voice += 0.002 * np.random.default_rng(0).standard_normal(len(t))
    data = np.stack([voice, voice], axis=1) if stereo else voice
    buf = io.BytesIO()
    sf.write(buf, data, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


# ---------------------------------------------------------------- guard

def test_writes_need_the_studio_header_and_same_origin(env):
    assert env.client.post("/api/studio/personas", json={"name": "A"}).status_code == 403
    r = env.client.post("/api/studio/personas", json={"name": "A"}, headers={**H, "Origin": "https://evil.example"})
    assert r.status_code == 403
    assert env.client.post("/api/studio/personas", json={"name": "A"},
                           headers={**H, "Origin": "http://localhost:8000"}).status_code == 200


def test_foreign_host_header_is_refused(env):
    other = TestClient(env.client.app, base_url="http://rebind.attacker.example:8000")
    assert other.get("/api/studio/personas").status_code == 403


# ---------------------------------------------------------------- personas + engine

def test_activating_a_persona_applies_voice_but_not_personality(env):
    """
    Voice goes to the engine immediately. Personality does NOT: it's owned by the CRM, which has
    no endpoint for it yet, so persona_bridge.push_persona reports "not synced" honestly instead
    of the Studio pretending the brain heard about the switch (or, worse, faking it via a text
    preface the CRM never agreed to).
    """
    c = env.client
    p = c.post("/api/studio/personas", json={"name": "Nova", "voice_id": "kaki-hushed"}, headers=H).json()
    r = c.post(f"/api/studio/personas/{p['id']}/activate", headers=H).json()
    assert r["applied"]["live"] and r["applied"]["personality_synced"] is False
    assert "aren't wired to the brain yet" in r["applied"]["note"]
    path, _text, when_idle = env.engine.voice
    assert path.endswith("kaki_sad.wav") and when_idle is True
    assert not hasattr(env.engine, "prompt")  # never called set_system_prompt

    # Factory Kaki has no brief to sync, so she reports synced (nothing needed doing).
    c.post("/api/studio/personas/kaki/activate", headers=H)
    state = c.get("/api/studio/state").json()
    assert state["applied"]["personality_synced"] is True and env.engine.voice[0] is None


def test_stale_save_is_a_409(env):
    c = env.client
    p = c.post("/api/studio/personas", json={"name": "Nova"}, headers=H).json()
    assert c.put(f"/api/studio/personas/{p['id']}", json={"tagline": "a", "base_version": 1}, headers=H).status_code == 200
    assert c.put(f"/api/studio/personas/{p['id']}", json={"tagline": "b", "base_version": 1}, headers=H).status_code == 409


def test_upload_sources_partial_success_and_brief_preview(env):
    c = env.client
    p = c.post("/api/studio/personas", json={"name": "Priya"}, headers=H).json()
    files = [("files", ("WhatsApp Chat.txt", WHATSAPP.encode(), "text/plain")),
             ("files", ("song.mp3", b"ID3", "audio/mpeg"))]
    r = c.post(f"/api/studio/personas/{p['id']}/sources", files=files, headers=H).json()
    assert len(r["added"]) == 1 and r["errors"][0]["filename"] == "song.mp3"
    sid = r["added"][0]["id"]
    assert c.patch(f"/api/studio/personas/{p['id']}/sources/{sid}", json={"speaker": "Sam"}, headers=H).json()["speaker"] == "Sam"
    brief = c.get(f"/api/studio/personas/{p['id']}/brief").json()
    assert not brief["native"] and "how Sam writes" in brief["brief"]


def test_export_then_import(env):
    c = env.client
    p = c.post("/api/studio/personas", json={"name": "Echo"}, headers=H).json()
    r = c.get(f"/api/studio/personas/{p['id']}/export")
    assert 'filename="Echo.kaki-persona.json"' in r.headers["content-disposition"]
    imported = c.post("/api/studio/personas/import", files={"file": ("e.json", r.content, "application/json")}, headers=H)
    assert imported.status_code == 200 and imported.json()["name"] == "Echo (imported)"


# ---------------------------------------------------------------- voices + paywall

def test_stock_voices_listed_and_sample_served(env):
    body = env.client.get("/api/studio/voices").json()
    ids = {v["id"]: v for v in body["stock"]}
    assert ids["kaki"]["available"] and "audio_path" not in ids["kaki"]
    assert body["clone"]["allowed"] is False
    r = env.client.get("/api/studio/voices/kaki/sample")
    assert r.status_code == 200 and r.content[:4] == b"RIFF"


def test_cloning_is_paywalled_on_the_server(env):
    r = env.client.post("/api/studio/voices/clone", headers=H,
                        files={"audio": ("me.wav", speech_wav(), "audio/wav")},
                        data={"name": "Me", "method": "upload", "consent_name": "Maitreya", "consent_confirmed": "true"})
    assert r.status_code == 402 and r.json()["detail"]["feature"] == "voice_clone"
    assert env.client.post("/api/studio/voices/consent", json={"name": "Maitreya"}, headers=H).status_code == 402


def test_live_clone_with_consent_phrase_then_lock_on_expiry(env):
    unlock(env)
    c = env.client
    ch = c.post("/api/studio/voices/consent", json={"name": "Maitreya"}, headers=H).json()
    assert "Maitreya" in ch["phrase"] and ch["script"]
    form = {"name": "My voice", "method": "live", "consent_name": "Maitreya", "consent_confirmed": "true",
            "challenge_id": ch["id"]}
    r = c.post("/api/studio/voices/clone", headers=H, files={"audio": ("rec.wav", speech_wav(), "audio/wav")}, data=form)
    assert r.status_code == 200, r.text
    voice = r.json()
    assert voice["quality"]["grade"] in ("excellent", "good", "fair") and voice["consent"]["method"] == "live"
    assert voice["transcript"].startswith(ch["phrase"])
    # The challenge is single-use.
    again = c.post("/api/studio/voices/clone", headers=H, files={"audio": ("rec.wav", speech_wav(), "audio/wav")}, data=form)
    assert again.status_code == 422

    p = c.post("/api/studio/personas", json={"name": "Me", "voice_id": voice["id"]}, headers=H).json()
    assert c.post(f"/api/studio/personas/{p['id']}/activate", headers=H).status_code == 200
    assert env.engine.voice[0].endswith("voice.wav")
    assert c.post(f"/api/studio/voices/{voice['id']}/preview", json={"text": "Hello"}, headers=H).status_code == 200

    # License removed: the cloned voice locks everywhere it is used.
    c.delete("/api/studio/plan/license", headers=H)
    assert c.post(f"/api/studio/personas/{p['id']}/activate", headers=H).status_code == 402
    assert c.post(f"/api/studio/voices/{voice['id']}/preview", json={"text": "Hello"}, headers=H).status_code == 402
    state = c.get("/api/studio/state").json()
    assert state["applied"]["voice_id"] == "kaki" and "Creator" in state["applied"]["note"]


def test_clone_rejects_bad_audio_and_missing_consent(env):
    unlock(env)
    c = env.client
    base = {"name": "V", "method": "upload", "consent_name": "Maitreya", "consent_confirmed": "true"}
    cases = [
        (b"not a wav at all" * 10, base),
        (speech_wav(seconds=2), base),
        (speech_wav() * 0 + b"RIFF\x00\x00\x00\x00WAVEjunk", base),
        (speech_wav(), {**base, "consent_confirmed": "false"}),
        (speech_wav(), {**base, "consent_name": "1"}),
    ]
    for audio, form in cases:
        r = c.post("/api/studio/voices/clone", headers=H, files={"audio": ("a.wav", audio, "audio/wav")}, data=form)
        assert r.status_code == 422, (form, r.text)


def test_long_upload_is_trimmed_and_resampled(env):
    unlock(env)
    r = env.client.post("/api/studio/voices/clone", headers=H,
                        files={"audio": ("long.wav", speech_wav(seconds=45, sr=48000), "audio/wav")},
                        data={"name": "Long", "method": "upload", "consent_name": "Maitreya",
                              "consent_confirmed": "true", "transcript": "whatever"})
    assert r.status_code == 200, r.text
    v = r.json()
    assert v["quality"]["trimmed"] and v["duration"] <= 20.0 and v["transcript"] is None
    info = sf.info(os.path.join(env.dir, "voices", v["id"], "voice.wav"))
    assert info.samplerate == 24000 and info.channels == 1


def test_clone_limit_per_plan(env, monkeypatch):
    unlock(env)
    from core import entitlements
    monkeypatch.setitem(entitlements.PLANS["creator"], "cloned_voices", 1)
    form = {"name": "V", "method": "upload", "consent_name": "Maitreya", "consent_confirmed": "true"}
    post = lambda: env.client.post("/api/studio/voices/clone", headers=H,
                                   files={"audio": ("a.wav", speech_wav(), "audio/wav")}, data=form)
    assert post().status_code == 200
    assert post().status_code == 402


def test_deleting_a_voice_moves_its_personas_to_kaki(env):
    unlock(env)
    c = env.client
    v = c.post("/api/studio/voices/clone", headers=H, files={"audio": ("a.wav", speech_wav(), "audio/wav")},
               data={"name": "V", "method": "upload", "consent_name": "Maitreya", "consent_confirmed": "true"}).json()
    p = c.post("/api/studio/personas", json={"name": "P", "voice_id": v["id"]}, headers=H).json()
    assert c.delete(f"/api/studio/voices/{v['id']}", headers=H).status_code == 200
    assert c.get(f"/api/studio/personas/{p['id']}").json()["voice_id"] == "kaki"
