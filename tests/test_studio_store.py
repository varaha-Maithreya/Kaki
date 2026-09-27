import os, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from core import config, entitlements, personas, sources
from core.studio_fs import Conflict, NotFound, StudioError

config.load_env()

WHATSAPP = "\n".join([
    "12/03/2024, 09:14 - Priya: hey!! did you see the deck?",
    "12/03/2024, 09:15 - Sam: not yet, sending notes later",
    "12/03/2024, 09:15 - Priya: omg ok no rush 😂 but honestly the pricing slide is a mess",
    "12/03/2024, 09:16 - Priya: can we fix it before the call?",
    "12/03/2024, 09:17 - Sam: sure, what's wrong with it",
    "12/03/2024, 09:18 - Priya: haha where do I even start... the numbers don't add up!",
    "12/03/2024, 09:18 - Priya: also who picked that font?",
    "12/03/2024, 09:19 - Sam: guilty",
    "12/03/2024, 09:20 - Priya: lol ok love you but no",
    "<Media omitted>",
])


@pytest.fixture(autouse=True)
def studio_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("JASMINE_STUDIO_DIR", str(tmp_path))
    for var in ("JASMINE_LICENSE", "JASMINE_LICENSE_PUBLIC_KEY", "JASMINE_CHECKOUT_URL"):
        monkeypatch.delenv(var, raising=False)
    return tmp_path


def keypair():
    key = Ed25519PrivateKey.generate()
    public = key.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
    return key, public.decode()


def license_for(key, plan="creator", exp_in=3600, **claims):
    now = int(time.time())
    return jwt.encode({"iss": "jasmine-billing", "aud": "jasmine-studio", "sub": "cus_1", "plan": plan,
                       "iat": now, "exp": now + exp_in, **claims}, key, algorithm="EdDSA")


def hs256_signed_with(secret: str) -> str:
    """Algorithm-confusion forgery: HMAC over the token using the *public* key as the secret."""
    import base64, hashlib, hmac, json

    def b64(b):
        return base64.urlsafe_b64encode(b).rstrip(b"=").decode()
    now = int(time.time())
    head = b64(json.dumps({"alg": "HS256", "typ": "JWT"}).encode())
    body = b64(json.dumps({"iss": "jasmine-billing", "aud": "jasmine-studio", "sub": "x", "plan": "studio",
                           "iat": now, "exp": now + 60}).encode())
    sig = hmac.new(secret.encode(), f"{head}.{body}".encode(), hashlib.sha256).digest()
    return f"{head}.{body}.{b64(sig)}"


# ---------------------------------------------------------------- sources

def test_whatsapp_export_is_a_chat_with_the_persona_speaker_first():
    info = sources.analyse("WhatsApp Chat with Sam.txt", WHATSAPP)
    assert info["kind"] == "chat"
    assert [s["name"] for s in info["speakers"]] == ["Priya", "Sam"]
    assert info["speaker"] == "Priya"
    assert info["fingerprint"]["messages"] == 6
    assert any("question" in h.lower() or "energy" in h.lower() for h in info["habits"])


def test_choosing_the_other_speaker_changes_what_is_learned():
    sam = sources.analyse("chat.txt", WHATSAPP, speaker="Sam")
    assert sam["speaker"] == "Sam" and sam["fingerprint"]["messages"] == 3
    assert all("Priya" not in line for line in sam["samples"])


def test_prose_is_not_mistaken_for_a_chat():
    text = "Note: this is a guide.\n\nOur refund policy is simple. Customers can return items within 30 days.\n" * 3
    assert sources.parse_chat(text) == []
    assert sources.detect_kind("policy.md", text) != "chat"


def test_workflow_and_behaviour_detection():
    steps = "\n".join(f"{i}. Do thing {i}" for i in range(1, 8))
    assert sources.detect_kind("notes.md", steps) == "workflow"
    assert sources.detect_kind("tone-guide.md", "Be kind.") == "behaviour"


def test_chatgpt_style_json_becomes_speaker_lines():
    raw = ('[{"title": "t", "mapping": {"a": {"message": {"author": {"role": "user"}, '
           '"content": {"parts": ["how do I plan a launch?"]}}}, "b": {"message": {"author": {"role": "assistant"}, '
           '"content": {"parts": ["Start with the date."]}}}}}]')
    text = sources.extract("conversations.json", raw.encode())["text"]
    assert "user: how do I plan a launch?" in text and "assistant: Start with the date." in text


def test_extract_rejects_unknown_types_and_empty_files():
    with pytest.raises(sources.SourceError):
        sources.extract("song.mp3", b"ID3....")
    with pytest.raises(sources.SourceError):
        sources.extract("empty.txt", b"   \n  ")


def test_utf16_exports_decode():
    assert "hello" in sources.extract("chat.txt", "hello there friend".encode("utf-16"))["text"]


def test_pdf_text_extraction():
    pypdf = pytest.importorskip("pypdf")
    from io import BytesIO
    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = BytesIO()
    writer.write(buf)
    with pytest.raises(sources.SourceError):  # a blank page has no text; must fail cleanly, not crash
        sources.extract("blank.pdf", buf.getvalue())
    with pytest.raises(sources.SourceError):
        sources.extract("broken.pdf", b"%PDF-1.4 not really")


# ---------------------------------------------------------------- personas

def test_builtin_jasmine_exists_is_active_and_has_no_brief():
    listed = personas.list_personas()
    assert listed[0]["id"] == "jasmine" and listed[0]["active"] and listed[0]["factory"]
    assert personas.build_brief("jasmine") is None


def test_create_save_versions_and_conflicts():
    p = personas.create({"name": "Nova", "tagline": "Launch coach", "traits": {"energy": 90}})
    assert p["version"] == 1 and p["traits"]["energy"] == 90
    p2 = personas.update(p["id"], {"tagline": "Launch coach for founders"}, base_version=1)
    assert p2["version"] == 2
    with pytest.raises(Conflict):
        personas.update(p["id"], {"tagline": "stale tab"}, base_version=1)
    assert personas.update(p["id"], {"tagline": "Launch coach for founders"})["version"] == 2  # no-op save
    assert [v["version"] for v in personas.history(p["id"])] == [2, 1]
    assert personas.reset(p["id"])["tagline"] == "Launch coach"


def test_values_are_clamped_and_validated():
    p = personas.create({"name": "  X" * 100, "traits": {"warmth": 400, "wit": -3}, "hue": 725})
    assert len(p["name"]) <= 60 and p["traits"]["warmth"] == 100 and p["traits"]["wit"] == 0 and p["hue"] == 5
    with pytest.raises(StudioError):
        personas.create({"name": "   "})
    with pytest.raises(StudioError):
        personas.create({"name": "Bad voice", "voice_id": "../../etc"})
    with pytest.raises(NotFound):
        personas.get("../jasmine")


def test_editing_jasmine_produces_a_brief_and_factory_reset_removes_it():
    personas.update("jasmine", {"traits": {"wit": 10}})
    brief = personas.build_brief("jasmine")
    assert brief and "Very earnest." in brief
    personas.reset("jasmine")
    assert personas.build_brief("jasmine") is None


def test_brief_includes_learned_style_and_stays_within_budget():
    p = personas.create({"name": "Priya", "rules": {"do": "Double-check numbers.", "dont": "Use jargon."}})
    personas.add_source(p["id"], "WhatsApp Chat.txt", WHATSAPP.encode())
    personas.add_source(p["id"], "handbook.md", ("# Handbook\n" + "Refunds take 5 days. " * 4000).encode())
    brief = personas.build_brief(p["id"])
    assert "you are Priya" in brief and "Double-check numbers." in brief
    assert "learned from how Priya writes" in brief and "## From handbook.md" in brief
    assert len(brief) <= personas.MAX_BRIEF_CHARS


def test_active_persona_delete_falls_back_to_jasmine():
    p = personas.create({"name": "Temp"})
    personas.set_active(p["id"])
    assert personas.active_id() == p["id"]
    personas.delete(p["id"])
    assert personas.active_id() == "jasmine"
    with pytest.raises(StudioError):
        personas.delete("jasmine")


def test_drafts_cannot_be_activated():
    p = personas.create({"name": "Half done"}, draft=True)
    with pytest.raises(StudioError):
        personas.set_active(p["id"])
    personas.update(p["id"], {"draft": False})
    assert personas.set_active(p["id"]) == p["id"]


def test_export_import_round_trip_drops_cloned_voice():
    p = personas.create({"name": "Echo", "voice_id": "v_0123456789ab"})
    personas.add_source(p["id"], "chat.txt", WHATSAPP.encode())
    bundle = personas.export_bundle(p["id"])
    assert bundle["persona"]["voice_id"] == "jasmine"
    copy = personas.import_bundle(bundle)
    assert copy["name"] == "Echo (imported)" and len(copy["sources"]) == 1
    assert copy["sources"][0]["speaker"] == "Priya"
    with pytest.raises(StudioError):
        personas.import_bundle({"format": "something-else"})


def test_duplicate_copies_sources():
    p = personas.create({"name": "Base"})
    personas.add_source(p["id"], "chat.txt", WHATSAPP.encode())
    d = personas.duplicate(p["id"])
    assert d["name"] == "Base (copy)" and len(d["sources"]) == 1 and d["id"] != p["id"]


# ---------------------------------------------------------------- entitlements

def test_free_plan_without_configuration():
    plan = entitlements.current_plan()
    assert plan["plan"] == "free" and not plan["configured"] and entitlements.VOICE_CLONE not in plan["features"]
    with pytest.raises(entitlements.PaymentRequired):
        entitlements.require(entitlements.VOICE_CLONE)


def test_valid_license_unlocks_cloning(monkeypatch):
    key, public = keypair()
    monkeypatch.setenv("JASMINE_LICENSE_PUBLIC_KEY", public)
    plan = entitlements.install(license_for(key, name="Maitreya"))
    assert plan["plan"] == "creator" and plan["licensed_to"] == "Maitreya"
    entitlements.require(entitlements.VOICE_CLONE)
    assert entitlements.remove()["plan"] == "free"


def test_forged_expired_and_symmetric_licenses_are_rejected(monkeypatch):
    key, public = keypair()
    monkeypatch.setenv("JASMINE_LICENSE_PUBLIC_KEY", public)
    other, _ = keypair()
    for bad in (license_for(other), license_for(key, exp_in=-3600), license_for(key, plan="enterprise"),
                hs256_signed_with(public)):
        with pytest.raises(entitlements.LicenseError):
            entitlements.install(bad)
    assert entitlements.current_plan()["plan"] == "free"


def test_expired_stored_license_reports_error_and_locks(monkeypatch, studio_dir):
    key, public = keypair()
    monkeypatch.setenv("JASMINE_LICENSE_PUBLIC_KEY", public)
    (studio_dir / "license.jwt").write_text(license_for(key, exp_in=-3600))
    plan = entitlements.current_plan()
    assert plan["plan"] == "free" and "expired" in plan["error"]
