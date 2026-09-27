"""
Voices for Jasmine Studio.

CSM speaks in the voice of whatever reference clip it is conditioned on, so a voice here is a
short clip (5-20 s, 24 kHz mono) plus its transcript.

    stock    listed in voices/catalog.json. Free for everyone. Jasmine ships with the repo; the
             designed voices are synthetic (see scripts/make_stock_voices.py), so no real
             person's voice is involved.
    cloned   made from the user's own recording or upload. Paid (entitlements.VOICE_CLONE) and
             consent-recorded: who attested, how (live or upload), and for live recordings the
             one-time consent phrase they read aloud. Creating, previewing and speaking with a
             cloned voice are all checked on the server, so an expired plan locks them too.
"""

import io
import json
import os
import re
import secrets
import shutil
import threading
import time
from math import gcd

import numpy as np

from core import entitlements, studio_fs
from core.config import get_env
from core.studio_fs import NotFound, StudioError

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CATALOG = os.path.join(REPO, "voices", "catalog.json")

SAMPLE_RATE = 24000
MIN_SECONDS = 4.0
MAX_SECONDS = 20.0          # longer references slow every uncached sentence and add little
MAX_RAW_SECONDS = 120.0
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
FRAME = SAMPLE_RATE // 50   # 20 ms analysis frames

STOCK_ID = re.compile(r"^[a-z0-9][a-z0-9-]{1,39}$")
CLONE_ID = re.compile(r"^v_[0-9a-f]{12}$")

CONSENT_STATEMENT = (
    "I am the person in this recording, or I have their explicit permission to create and use a "
    "synthetic version of their voice. I won't use it to impersonate, deceive or harass anyone."
)
READING_SCRIPT = (
    "The morning light spilled across the quiet kitchen. I poured a coffee, checked my messages, "
    "and smiled. Honestly? It's going to be a good day."
)
_CODE_WORDS = ("amber", "harbor", "velvet", "orbit", "cedar", "lantern", "meadow", "copper", "willow",
               "summit", "marble", "echo", "saffron", "falcon", "glacier", "indigo", "juniper", "nova")


class VoiceError(StudioError):
    pass


# ---------------------------------------------------------------- stock voices

_catalog_cache = {"mtime": None, "data": None}


def _catalog() -> list:
    try:
        mtime = os.path.getmtime(CATALOG)
    except OSError:
        return []
    if _catalog_cache["mtime"] != mtime:
        with open(CATALOG, "r", encoding="utf-8") as f:
            _catalog_cache.update(mtime=mtime, data=json.load(f).get("voices", []))
    return _catalog_cache["data"]


def _repo_file(rel):
    if not rel:
        return None
    full = os.path.abspath(os.path.join(REPO, rel))
    return full if os.path.commonpath([REPO, full]) == REPO else None


def _stock(entry) -> dict:
    audio = _repo_file(entry.get("audio"))
    transcript = entry.get("transcript")
    tfile = _repo_file(entry.get("transcript_file"))
    if tfile and os.path.isfile(tfile):
        with open(tfile, "r", encoding="utf-8") as f:
            transcript = f.read().strip()
    return {
        "id": entry["id"], "kind": "stock", "name": entry.get("name", entry["id"]),
        "description": entry.get("description", ""), "tags": entry.get("tags", []),
        "available": bool(audio and os.path.isfile(audio)), "locked": False,
        "audio_path": audio, "transcript": transcript or None,
    }


def stock_voices() -> list:
    return [_stock(e) for e in _catalog() if STOCK_ID.match(str(e.get("id", "")))]


# ---------------------------------------------------------------- cloned voices

def _clone_dir(vid, *parts):
    if not CLONE_ID.match(vid or ""):
        raise NotFound("No such voice.")
    return studio_fs.path("voices", vid, *parts)


def _cloned(meta, entitled) -> dict:
    return {
        "id": meta["id"], "kind": "cloned", "name": meta["name"], "description": "Your cloned voice",
        "tags": [meta["consent"]["method"]], "available": True, "locked": not entitled,
        "created_at": meta["created_at"], "duration": meta["duration"], "quality": meta["quality"],
        "consent": {k: meta["consent"][k] for k in ("name", "method", "at")},
        "audio_path": _clone_dir(meta["id"], "voice.wav"), "transcript": meta.get("transcript"),
    }


def cloned_voices() -> list:
    folder = studio_fs.path("voices")
    if not os.path.isdir(folder):
        return []
    entitled = entitlements.has_feature(entitlements.VOICE_CLONE)
    out = []
    for vid in os.listdir(folder):
        if CLONE_ID.match(vid):
            meta = studio_fs.read_json(_clone_dir(vid, "meta.json"))
            if meta:
                out.append(_cloned(meta, entitled))
    return sorted(out, key=lambda v: -v["created_at"])


def public(voice: dict) -> dict:
    """A voice as the UI sees it: no filesystem paths."""
    return {k: v for k, v in voice.items() if k not in ("audio_path",)}


def get(vid: str) -> dict:
    if CLONE_ID.match(vid or ""):
        meta = studio_fs.read_json(_clone_dir(vid, "meta.json"))
        if meta:
            return _cloned(meta, entitlements.has_feature(entitlements.VOICE_CLONE))
    else:
        for v in stock_voices():
            if v["id"] == vid:
                return v
    raise NotFound("No such voice.")


def resolve(vid: str) -> dict:
    """The voice, ready to speak with, or an error saying why it can't be used right now."""
    voice = get(vid)
    if voice["kind"] == "cloned":
        entitlements.require(entitlements.VOICE_CLONE)
    elif not voice["available"]:
        raise VoiceError(f"{voice['name']} hasn't been generated on this machine yet (scripts/make_stock_voices.py).")
    return voice


def delete_clone(vid: str):
    with studio_fs.lock:
        folder = _clone_dir(vid)
        if not os.path.isdir(folder):
            raise NotFound("No such voice.")
        shutil.rmtree(folder)


# ---------------------------------------------------------------- consent challenges

_challenges = {}
_challenges_lock = threading.Lock()
CHALLENGE_TTL = 15 * 60


def consent_challenge(name: str) -> dict:
    """A one-time phrase for a live recording, so the consent is spoken in the cloned voice itself."""
    name = _consent_name(name)
    words = [secrets.choice(_CODE_WORDS) for _ in range(2)]
    phrase = f"My name is {name}, and I agree to Jasmine creating a voice from my recordings. My code is {words[0]} {words[1]}."
    cid = secrets.token_urlsafe(12)
    now = time.time()
    with _challenges_lock:
        for k in [k for k, v in _challenges.items() if v["expires"] < now]:
            del _challenges[k]
        if len(_challenges) > 200:
            _challenges.clear()
        _challenges[cid] = {"name": name, "phrase": phrase, "expires": now + CHALLENGE_TTL}
    return {"id": cid, "phrase": phrase, "script": READING_SCRIPT, "statement": CONSENT_STATEMENT}


def _take_challenge(cid: str, name: str) -> dict:
    with _challenges_lock:
        ch = _challenges.pop(cid or "", None)
    if not ch or ch["expires"] < time.time():
        raise VoiceError("That consent phrase expired. Start the recording again.")
    if ch["name"].lower() != name.lower():
        raise VoiceError("The consent name doesn't match the phrase that was recorded.")
    return ch


def _consent_name(name) -> str:
    name = re.sub(r"\s+", " ", str(name or "")).strip()
    if not 2 <= len(name) <= 80 or not re.search(r"[^\W\d_]", name):
        raise VoiceError("Type the full name of the person whose voice this is.")
    return name


# ---------------------------------------------------------------- audio

def _frame_rms(audio):
    n = len(audio) // FRAME
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    return np.sqrt(np.mean(audio[: n * FRAME].reshape(n, FRAME) ** 2, axis=1))


def process_audio(data: bytes):
    """
    Validate and clean a WAV recording into a CSM reference clip. Returns (audio float32 @ 24 kHz,
    report). Browsers convert whatever the user has (mp3, m4a, webm...) to WAV before upload, so
    the server only ever parses one simple format.
    """
    if len(data) > MAX_UPLOAD_BYTES:
        raise VoiceError("That recording is too large. 10 to 20 seconds is all we need.")
    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise VoiceError("Send the recording as WAV audio.")
    import soundfile as sf

    try:
        audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except Exception:
        raise VoiceError("That audio couldn't be read.")
    if not 8000 <= sr <= 192000 or audio.shape[0] == 0:
        raise VoiceError("That audio has an unsupported sample rate.")
    if audio.shape[0] / sr > MAX_RAW_SECONDS:
        raise VoiceError("Keep recordings under 2 minutes; 10 to 20 seconds is ideal.")
    audio = np.nan_to_num(audio.mean(axis=1)).astype(np.float32)
    if sr != SAMPLE_RATE:
        from scipy.signal import resample_poly

        g = gcd(int(sr), SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // g, int(sr) // g).astype(np.float32)

    rms = _frame_rms(audio)
    if len(rms) < 10 or rms.max() < 0.003:
        raise VoiceError("We couldn't hear anyone speaking. Check the microphone and try again.")

    # Trim silence at both ends (keeping 160 ms of air), then cap the length at a quiet moment.
    active = np.flatnonzero(rms > max(rms.max() * 0.06, 0.0015))
    first, last = max(0, active[0] - 8), min(len(rms), active[-1] + 9)
    audio, rms = audio[first * FRAME: last * FRAME], rms[first:last]
    trimmed = False
    limit = int(MAX_SECONDS * 50)
    if len(rms) > limit:
        cut = limit - 100 + int(np.argmin(rms[limit - 100: limit]))
        audio, rms, trimmed = audio[: cut * FRAME], rms[:cut], True

    duration = len(audio) / SAMPLE_RATE
    if duration < MIN_SECONDS:
        raise VoiceError(f"We need at least {MIN_SECONDS:.0f} seconds of speech; 10 to 20 is ideal.")
    speech_ratio = float(np.mean(rms > max(rms.max() * 0.06, 0.0015)))
    if speech_ratio < 0.35:
        raise VoiceError("That recording is mostly silence. Try again and speak continuously.")

    noise = max(float(np.percentile(rms, 10)), 1e-5)
    speech = float(np.percentile(rms, 90))
    snr_db = round(20 * np.log10(max(speech, 1e-5) / noise), 1)
    peak = float(np.max(np.abs(audio)))
    clipping = float(np.mean(np.abs(audio) >= 0.99))

    tips = []
    if snr_db < 15:
        tips.append("There's background noise. A quieter room will sound more like you.")
    if clipping > 0.001:
        tips.append("Parts of the recording are distorted. Move a little further from the mic.")
    if peak < 0.1:
        tips.append("The recording is very quiet. Move closer to the mic.")
    if duration < 8:
        tips.append("Longer is better: aim for 10 to 20 seconds.")
    grade = "excellent" if not tips and snr_db >= 25 else "good" if len(tips) <= 1 and snr_db >= 12 else "fair"

    if peak > 0:
        audio = audio * (0.89 / peak)  # -1 dBFS
    report = {"duration": round(duration, 2), "snr_db": snr_db, "clipping": round(clipping, 4),
              "speech_ratio": round(speech_ratio, 2), "grade": grade, "tips": tips, "trimmed": trimmed}
    return audio.astype(np.float32), report


def wav_bytes(audio, sample_rate=SAMPLE_RATE) -> bytes:
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, audio, sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


_whisper = None
_whisper_lock = threading.Lock()


def _transcribe(audio) -> str:
    """Best-effort transcript of a 24 kHz clip (CSM clones more faithfully with one). None if unavailable."""
    if (get_env("JASMINE_STUDIO_TRANSCRIBE") or "1") == "0":
        return None
    global _whisper
    try:
        from faster_whisper import WhisperModel
        from scipy.signal import resample_poly

        with _whisper_lock:
            if _whisper is None:
                _whisper = WhisperModel("base", device="cpu", compute_type="int8")
            segments, _ = _whisper.transcribe(resample_poly(audio, 2, 3).astype(np.float32), beam_size=5)
            text = " ".join(s.text.strip() for s in segments).strip()
        return text[:1000] or None
    except Exception as e:
        print(f"[studio] transcription skipped: {e!r}")
        return None


# ---------------------------------------------------------------- cloning

def create_clone(name, data: bytes, method: str, consent_name: str, consent_confirmed: bool,
                 transcript: str = None, challenge_id: str = None) -> dict:
    entitlements.require(entitlements.VOICE_CLONE)
    plan = entitlements.current_plan()
    if len(cloned_voices()) >= plan["cloned_voices"]:
        raise entitlements.PaymentRequired(
            entitlements.VOICE_CLONE,
            f"Your {plan['label']} plan includes {plan['cloned_voices']} cloned voices. Delete one or upgrade.")

    name = re.sub(r"\s+", " ", str(name or "")).strip()[:40]
    if not name:
        raise VoiceError("Give the voice a name.")
    if method not in ("live", "upload"):
        raise VoiceError("Unknown recording method.")
    if consent_confirmed is not True:
        raise VoiceError("Confirm you have the speaker's consent to clone this voice.")
    consent_name = _consent_name(consent_name)
    challenge = _take_challenge(challenge_id, consent_name) if method == "live" else None

    audio, report = process_audio(data)
    if report["trimmed"]:
        transcript = None  # the text no longer matches the shortened clip
    elif method == "live":
        transcript = f"{challenge['phrase']} {READING_SCRIPT}"
    else:
        transcript = (str(transcript).strip()[:1000] or None) if transcript else None
    if not transcript:
        transcript = _transcribe(audio)

    now = int(time.time())
    meta = {
        "id": "v_" + secrets.token_hex(6), "name": name, "created_at": now,
        "duration": report["duration"], "quality": report, "transcript": transcript,
        "consent": {"name": consent_name, "method": method, "statement": CONSENT_STATEMENT, "at": now,
                    "phrase": challenge and challenge["phrase"]},
        "license": {"plan": plan["plan"], "licensed_to": plan["licensed_to"]},
    }
    with studio_fs.lock:
        studio_fs.write_bytes(_clone_dir(meta["id"], "voice.wav"), wav_bytes(audio))
        studio_fs.write_json(_clone_dir(meta["id"], "meta.json"), meta)
    return public(_cloned(meta, True))
