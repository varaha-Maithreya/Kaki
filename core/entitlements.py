"""
Plans and paid features for Jasmine Studio.

Voice cloning is paid, both to fund it and because a card on file is a real deterrent to cloning
someone's voice without their consent. It is unlocked only by a license token that the billing
service signs with an Ed25519 private key. This app holds only the public key
(JASMINE_LICENSE_PUBLIC_KEY), so it can check a license but can never mint one: there is no
shared secret to leak and no HS256 fallback to downgrade to.

A license is a JWT (alg EdDSA) with claims:
    iss "jasmine-billing"   aud "jasmine-studio"
    sub customer id         plan "creator" | "studio"
    iat, exp (both required; subscriptions expire and are re-issued on renewal)
    name / email (optional, shown in the UI)

Every paid action is checked here on the server, never only in the UI. Whoever runs the source
can still patch the check out, so for a hosted product the gate that matters is the hosted
server's.
"""

import os

import jwt

from core import studio_fs
from core.config import get_env
from core.studio_fs import StudioError

ISSUER = "jasmine-billing"
AUDIENCE = "jasmine-studio"
MAX_TOKEN_CHARS = 4096

VOICE_CLONE = "voice_clone"

PLANS = {
    "free": {"label": "Free", "features": [], "cloned_voices": 0},
    "creator": {"label": "Creator", "features": [VOICE_CLONE], "cloned_voices": 5},
    "studio": {"label": "Studio", "features": [VOICE_CLONE], "cloned_voices": 50},
}


class LicenseError(StudioError):
    pass


class PaymentRequired(Exception):
    """The action needs a paid plan. Maps to HTTP 402."""

    def __init__(self, feature: str, message: str):
        super().__init__(message)
        self.feature = feature


def _public_key():
    raw = (get_env("JASMINE_LICENSE_PUBLIC_KEY") or "").strip()
    if not raw:
        return None
    if "BEGIN" in raw:
        return raw.replace("\\n", "\n")  # .env files keep a PEM on one line with literal \n
    try:
        with open(raw, "r", encoding="utf-8") as f:
            return f.read()
    except OSError:
        return None


def _license_file() -> str:
    return studio_fs.path("license.jwt")


def _stored_token():
    env = (get_env("JASMINE_LICENSE") or "").strip()
    if env:
        return env, "env"
    token = studio_fs.read_text(_license_file()).strip()
    return (token, "studio") if token else (None, None)


def verify(token: str) -> dict:
    """Return the license claims, or raise LicenseError with a message fit for the user."""
    token = (token or "").strip()
    if not token or len(token) > MAX_TOKEN_CHARS:
        raise LicenseError("That doesn't look like a license key.")
    key = _public_key()
    if not key:
        raise LicenseError("Licensing isn't set up on this server (JASMINE_LICENSE_PUBLIC_KEY is missing).")
    try:
        claims = jwt.decode(
            token, key, algorithms=["EdDSA"], audience=AUDIENCE, issuer=ISSUER, leeway=60,
            options={"require": ["exp", "iat", "sub", "plan"]},
        )
    except jwt.ExpiredSignatureError:
        raise LicenseError("This license has expired. Renew it to keep using cloned voices.")
    except (jwt.InvalidTokenError, ValueError, TypeError):
        raise LicenseError("This license key isn't valid for this app.")
    if claims.get("plan") not in PLANS or claims["plan"] == "free":
        raise LicenseError("This license is for a plan this app doesn't know.")
    return claims


def _checkout_url():
    url = (get_env("JASMINE_CHECKOUT_URL") or "").strip()
    return url if url.startswith("https://") else None


def current_plan() -> dict:
    token, source = _stored_token()
    plan, claims, error = "free", None, None
    if token:
        try:
            claims = verify(token)
            plan = claims["plan"]
        except LicenseError as e:
            error = str(e)
    spec = PLANS[plan]
    return {
        "plan": plan,
        "label": spec["label"],
        "features": list(spec["features"]),
        "cloned_voices": spec["cloned_voices"],
        "licensed": claims is not None,
        "licensed_to": claims and (claims.get("name") or claims.get("email") or claims["sub"]),
        "expires_at": claims and claims["exp"],
        "source": source if claims else None,
        "error": error,
        "configured": _public_key() is not None,
        "checkout_url": _checkout_url(),
        "plans": [{"id": k, "label": v["label"], "features": v["features"], "cloned_voices": v["cloned_voices"]}
                  for k, v in PLANS.items()],
    }


def has_feature(feature: str) -> bool:
    return feature in current_plan()["features"]


def require(feature: str):
    if not has_feature(feature):
        raise PaymentRequired(feature, "Voice cloning is part of the Creator and Studio plans.")


def install(token: str) -> dict:
    claims = verify(token)
    with studio_fs.lock:
        studio_fs.write_text(_license_file(), token.strip())
    return current_plan() | {"installed_plan": claims["plan"]}


def remove() -> dict:
    with studio_fs.lock:
        try:
            os.remove(_license_file())
        except FileNotFoundError:
            pass
    return current_plan()

