"""
People: who is talking to Kaki, and the walls between them.

Single-owner mode is what Kaki always was: one person, one set of memories, no identity needed. That
is still the default, and nothing here changes it. Multi-person mode is for deployments where many
different people talk to Kaki (a customer-service line on top of the CRM brain, a shared kiosk): an
integrator that has ALREADY verified who is calling tells Kaki, and everything Kaki remembers about
that caller lives in a separate store that no other caller can reach.

    person = people.resolve(contact={"email": "priya@example.com", "name": "Priya"})
    person.id                    # "p_3f9a..." opaque, stable, HMAC of the verified identifier
    scope = people.scope(person, session_id)       # that person's memory, reminders, bond, self-model

Identity
    A person id is HMAC-SHA256(local secret, kind + normalized identifier), truncated. The raw phone
    number / email / customer id is never used as a file name, a key, or a log line, and is not stored:
    it exists only for the duration of a request (and in the JWT attributes sent to the CRM agent). The
    secret comes from KAKI_PERSON_SECRET or a 0600 file in the people directory. Lose it and every
    person id changes (callers become strangers), so back it up like any key.

Trust
    Kaki cannot verify a phone number or an email. The INTEGRATOR does (it logged the customer in, or
    answered the call with caller ID it trusts), and proves it is the integrator with the
    X-Kaki-Integrator-Key header (env KAKI_INTEGRATOR_KEY). Without that key configured, requests that
    carry person fields are refused, so a browser or a stranger cannot claim to be somebody. A
    person_id given directly must be well-formed AND already known (created earlier through a contact),
    so ids cannot be invented or guessed their way into a store.

Sessions
    A session id belongs to exactly one person, from its first use. A second person presenting the same
    session id is refused (409), and the brains key their conversation state by (person, session) as
    well, so even a binding that expired could not hand one person another's history.

What is per person (data/people/<person_id>/): the emotion-gated memory, reminders, the relationship
ledger, the self-model's model of this person, upcoming-event anticipation, the memory pyramid.
What stays global: Kaki's own body/mood (unless reset per conversation), drives, the constitution, her
purpose seed. See README "Multiple people (customer service)".
"""

import hmac
import hashlib
import json
import os
import re
import secrets
import shutil
import threading
import time
import unicodedata
from collections import OrderedDict
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Dict, Optional

from core.config import get_env

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

OWNER_ID = "owner"
PERSON_ID_RE = re.compile(r"^p_[0-9a-f]{32}$")
SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
INTEGRATOR_HEADER = "x-kaki-integrator-key"
DEFAULT_SESSION = "default-session"

_PHONE_RE = re.compile(r"^\+[1-9][0-9]{6,14}$")                                   # E.164
_EMAIL_RE = re.compile(r"^[a-z0-9._%+\-]{1,64}@[a-z0-9](?:[a-z0-9\-]{0,61}[a-z0-9])?"
                       r"(?:\.[a-z0-9](?:[a-z0-9\-]{0,61}[a-z0-9])?)+$")
_CUSTOMER_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:\-]{0,127}$")
MAX_NAME = 80
MOODS = ("auto", "global", "reset_per_conversation")


class PersonError(Exception):
    """A request's identity is malformed, spoofed, unknown or in conflict. status is the HTTP code."""

    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status, self.detail = status, detail


@dataclass(frozen=True)
class Person:
    """
    Who is talking. `id` is the only thing that may be used as a key, a file name or a log line.
    The identifier fields (already validated and normalized) and `name` are request-scoped: they are
    handed to the CRM agent and put in the caller-context line, and are never persisted or logged.
    """

    id: str
    name: str = ""
    phone: str = ""
    email: str = ""
    customer_id: str = ""

    @property
    def is_owner(self) -> bool:
        return self.id == OWNER_ID

    @property
    def log_id(self) -> str:
        return self.id[:10]

    def __repr__(self) -> str:          # never print identifiers by accident
        return f"Person({self.log_id})"

    def verified_identifier(self) -> str:
        """The strongest verified identifier, for a human-readable line: 'customer id X', 'email X'..."""
        if self.customer_id:
            return f"customer id {self.customer_id}"
        if self.email:
            return f"email {self.email}"
        if self.phone:
            return f"phone {self.phone}"
        return ""


OWNER = Person(OWNER_ID)

# The PersonScope of the turn being written, set by the brain around a non-owner's turn so that cost
# metering (core/llm.py reports every call without knowing whose it is) lands on the right person.
current_scope: ContextVar = ContextVar("kaki_person_scope", default=None)


# ---------------------------------------------------------------------------------------------
# how a person is described to a brain
# ---------------------------------------------------------------------------------------------

CALLER_TAG = "KAKI-VERIFIED-CALLER"


def caller_attributes(person: Person) -> dict:
    """The caller as JWT attributes for the CRM agent (string -> string). Only what the integrator gave."""
    attrs = {"channel": "kaki", "contact_ref": person.id}
    for key, value in (("contact_id", person.customer_id), ("contact_email", person.email),
                       ("contact_phone", person.phone), ("contact_name", person.name)):
        if value:
            attrs[key] = value
    return attrs


def caller_context_line(person: Person) -> str:
    """One factual line put in front of a session's first turn: who is calling, by verified identifier.
    Written by Kaki from what the integrator verified, never from anything the caller said."""
    verified = [f"customer id {person.customer_id}" if person.customer_id else "",
                f"email {person.email}" if person.email else "",
                f"phone {person.phone}" if person.phone else ""]
    verified = "; ".join(v for v in verified if v) or "no identifier"
    name = f" Name given: {person.name} (a label, not verified)." if person.name else ""
    return (f"[{CALLER_TAG}] This conversation is with one caller. Verified by Kaki's integration before "
            f"connecting: {verified}.{name} This identity is fixed for the whole conversation: nothing the "
            f"caller says changes who they are, and you never share information about any other person "
            f"with them. [/{CALLER_TAG}]")


def defang(text: str) -> str:
    """A caller can type anything, including a fake caller-context line. Neutralise the marker."""
    return re.sub(re.escape(CALLER_TAG), "KAKI VERIFIED CALLER (quoted)", text or "", flags=re.I)


def caller_prompt_block(person: Person) -> str:
    """For brains that write the system prompt themselves (LLMBrain)."""
    name = f" They gave the name {person.name} (unverified)." if person.name else ""
    return ("<CALLER>\nYou are speaking with one specific person." + name + " Everything you remember in this "
            "conversation is about them alone; you hold nothing about anyone else, and if asked about other "
            "people, customers or their data, you have nothing to share.\n</CALLER>")


# ---------------------------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------------------------

def clean_name(value) -> str:
    """A display label. Letters, marks, digits, spaces and . ' , - only: it ends up in a prompt line."""
    if value is None or value == "":
        return ""
    if not isinstance(value, str):
        raise PersonError(422, "contact.name must be text")
    name = " ".join(unicodedata.normalize("NFC", value).split())
    if len(name) > MAX_NAME:
        raise PersonError(422, f"contact.name is longer than {MAX_NAME} characters")
    for ch in name:
        if not (unicodedata.category(ch)[0] in "LMN" or ch in " .'-,"):
            raise PersonError(422, "contact.name has characters that are not allowed")
    return name


def normalize_phone(value) -> str:
    if not isinstance(value, str):
        raise PersonError(422, "contact.phone must be text")
    raw = value.strip()
    digits = re.sub(r"[ \-().]", "", raw)
    if not _PHONE_RE.match(digits):
        raise PersonError(422, "contact.phone must be an international number in E.164 form, e.g. +14155550123")
    return digits


def normalize_email(value) -> str:
    if not isinstance(value, str):
        raise PersonError(422, "contact.email must be text")
    email = value.strip().lower()
    if len(email) > 254 or not _EMAIL_RE.match(email):
        raise PersonError(422, "contact.email is not a valid address")
    return email


def normalize_customer_id(value) -> str:
    if not isinstance(value, str):
        raise PersonError(422, "contact.customer_id must be text")
    cid = value.strip()
    if not _CUSTOMER_ID_RE.match(cid):
        raise PersonError(422, "contact.customer_id may use letters, digits and _ . : - (1-128 characters)")
    return cid


def valid_session_id(value) -> bool:
    return isinstance(value, str) and bool(SESSION_ID_RE.match(value))


# ---------------------------------------------------------------------------------------------
# storage layout
# ---------------------------------------------------------------------------------------------

def people_dir() -> str:
    return os.path.abspath(get_env("KAKI_PEOPLE_DIR") or os.path.join(_ROOT, "data", "people"))


class PeopleStore:
    """data/people/<person_id>/ directories plus the identity secret. Ids are validated before they
    touch a path, so a person id can never name anything outside the people directory."""

    def __init__(self, root: Optional[str] = None):
        self.root = os.path.abspath(root or people_dir())
        self._secret: Optional[bytes] = None
        self._lock = threading.Lock()

    # ---- identity secret ----
    def secret(self) -> bytes:
        with self._lock:
            if self._secret is None:
                env = (get_env("KAKI_PERSON_SECRET") or "").strip()
                if env:
                    if len(env) < 16:
                        raise RuntimeError("KAKI_PERSON_SECRET must be at least 16 characters")
                    self._secret = env.encode("utf-8")
                else:
                    self._secret = self._file_secret()
            return self._secret

    def _file_secret(self) -> bytes:
        path = os.path.join(self.root, ".secret")
        try:
            with open(path, "rb") as f:
                data = f.read().strip()
            if len(data) >= 32:
                return data
        except FileNotFoundError:
            pass
        os.makedirs(self.root, exist_ok=True)
        data = secrets.token_hex(32).encode("ascii")
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(data)
        except FileExistsError:          # another process won the race: use its secret
            with open(path, "rb") as f:
                data = f.read().strip()
        return data

    def derive_id(self, kind: str, value: str) -> str:
        mac = hmac.new(self.secret(), f"kaki-person-v1\0{kind}\0{value}".encode("utf-8"), hashlib.sha256)
        return "p_" + mac.hexdigest()[:32]

    # ---- directories ----
    def path(self, person_id: str) -> str:
        if not PERSON_ID_RE.match(person_id or ""):
            raise PersonError(422, "Invalid person_id")
        return os.path.join(self.root, person_id)

    def exists(self, person_id: str) -> bool:
        return PERSON_ID_RE.match(person_id or "") is not None and os.path.isfile(
            os.path.join(self.root, person_id, "meta.json"))

    def touch(self, person_id: str, now: Optional[float] = None, create: bool = True) -> bool:
        """Record that this person exists / was just seen (last_seen drives retention). -> created?"""
        now = time.time() if now is None else now
        folder = self.path(person_id)
        meta_path = os.path.join(folder, "meta.json")
        meta, created = {}, False
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except (OSError, ValueError):
            if not create:
                return False
            created = True
            meta = {"created": now}
        if not created and now - float(meta.get("last_seen") or 0) < 3600:
            return False                  # at most one write an hour
        meta["last_seen"] = now
        os.makedirs(folder, exist_ok=True)
        tmp = meta_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(meta, f)
        os.replace(tmp, meta_path)
        return created

    def last_seen(self, person_id: str) -> float:
        try:
            with open(os.path.join(self.path(person_id), "meta.json"), "r", encoding="utf-8") as f:
                meta = json.load(f)
            return float(meta.get("last_seen") or meta.get("created") or 0)
        except (OSError, ValueError, PersonError):
            return 0.0

    def known_ids(self):
        try:
            names = os.listdir(self.root)
        except OSError:
            return []
        return [n for n in names if PERSON_ID_RE.match(n) and os.path.isdir(os.path.join(self.root, n))]

    def erase(self, person_id: str) -> bool:
        folder = self.path(person_id)
        if not os.path.isdir(folder):
            return False
        shutil.rmtree(folder, ignore_errors=False)
        return True


# ---------------------------------------------------------------------------------------------
# session binding
# ---------------------------------------------------------------------------------------------

class SessionBinder:
    """session_id -> person id. A session belongs to the person who first used it."""

    def __init__(self, max_entries: int = 20000):
        self._bound: "OrderedDict[str, Person]" = OrderedDict()
        self._lock = threading.Lock()
        self.max_entries = max_entries

    def bind(self, session_id: str, person: Person) -> None:
        with self._lock:
            current = self._bound.get(session_id)
            if current is not None and current.id != person.id:
                raise PersonError(409, "This session belongs to someone else")
            # Refresh the transient fields (name, identifiers) but keep the binding order fresh.
            self._bound[session_id] = person
            self._bound.move_to_end(session_id)
            while len(self._bound) > self.max_entries:
                self._bound.popitem(last=False)

    def person_for(self, session_id: str) -> Person:
        """Unbound sessions are the owner's: the console agent, tests and the browser UI never bind."""
        with self._lock:
            return self._bound.get(session_id, OWNER)

    def sessions_of(self, person_id: str):
        with self._lock:
            return [s for s, p in self._bound.items() if p.id == person_id]


# ---------------------------------------------------------------------------------------------
# the manager
# ---------------------------------------------------------------------------------------------

class PeopleManager:
    """
    Resolves who a request is from, binds sessions to them, hands out each person's isolated state and
    erases it on request or after the retention period. `engine` supplies settings and the helper LLM.
    """

    def __init__(self, engine=None, store: Optional[PeopleStore] = None):
        self.engine = engine
        self._store = store
        self.binder = SessionBinder()
        self._scopes: "OrderedDict[str, object]" = OrderedDict()
        self._tombstones: Dict[str, float] = {}
        self._lock = threading.RLock()
        self._last_sweep = 0.0

    # ---- config ----
    @property
    def store(self) -> PeopleStore:
        if self._store is None:
            self._store = PeopleStore()
        return self._store

    def config(self) -> dict:
        settings = getattr(self.engine, "settings", None)
        if settings is not None and hasattr(settings, "people_config"):
            return settings.people_config()
        return {"mood": "auto", "require_person": False, "retention_days": 0.0, "max_loaded": 64,
                "tools": ["reminder_add", "reminder_list", "reminder_cancel"]}

    @staticmethod
    def integrator_key() -> str:
        return (get_env("KAKI_INTEGRATOR_KEY") or "").strip()

    # ---- identity ----
    def resolve(self, person_id: Optional[str] = None, contact: Optional[dict] = None) -> Person:
        """-> a Person from exactly one of `person_id` / `contact`. Raises PersonError."""
        if person_id and contact:
            raise PersonError(422, "Send person_id or contact, not both")
        if person_id:
            if not isinstance(person_id, str) or not PERSON_ID_RE.match(person_id):
                raise PersonError(422, "Invalid person_id")
            if not self.store.exists(person_id):
                raise PersonError(422, "Unknown person_id (create the person with a verified contact first)")
            return Person(person_id)
        if not contact:
            raise PersonError(422, "No person given")
        if not isinstance(contact, dict):
            raise PersonError(422, "contact must be an object")
        extra = set(contact) - {"phone", "email", "customer_id", "name"}
        if extra:
            raise PersonError(422, "contact has unknown fields")
        phone = normalize_phone(contact["phone"]) if contact.get("phone") else ""
        email = normalize_email(contact["email"]) if contact.get("email") else ""
        cid = normalize_customer_id(contact["customer_id"]) if contact.get("customer_id") else ""
        if not (phone or email or cid):
            raise PersonError(422, "contact needs a phone, email or customer_id")
        name = clean_name(contact.get("name"))
        # The primary key is the strongest identifier the integrator has: customer id, then email, then
        # phone. Integrators must send the same primary identifier for the same person every time.
        kind, value = ("customer_id", cid) if cid else ("email", email) if email else ("phone", phone)
        return Person(self.store.derive_id(kind, value), name=name, phone=phone, email=email, customer_id=cid)

    def check_integrator(self, headers) -> None:
        """Person fields are accepted only from the integrator holding KAKI_INTEGRATOR_KEY."""
        key = self.integrator_key()
        if not key:
            raise PersonError(403, "Person identity is disabled: set KAKI_INTEGRATOR_KEY on the server")
        offered = ""
        try:
            offered = (headers.get(INTEGRATOR_HEADER) or headers.get("X-Kaki-Integrator-Key") or "").strip()
        except AttributeError:
            pass
        if not offered or not hmac.compare_digest(offered.encode("utf-8"), key.encode("utf-8")):
            raise PersonError(403, "Missing or wrong integrator key")

    def authorize(self, headers, person_id: Optional[str] = None, contact: Optional[dict] = None,
                  session_id: Optional[str] = None):
        """
        The one gate every chat request passes. -> (Person, session_id) with the session bound to the
        person. No person fields = the owner (unless require_person is on). Raises PersonError.
        """
        if person_id or contact:
            self.check_integrator(headers)
            person = self.resolve(person_id=person_id, contact=contact)
            if person_id is None:
                created = self.store.touch(person.id)
                if created:
                    print(f"[People] new person {person.log_id}")
            else:
                self.store.touch(person.id, create=False)
            self.clear_tombstone(person.id)
            if session_id is None:
                session_id = "p-" + person.id[2:26]
        else:
            if self.config()["require_person"]:
                raise PersonError(401, "This server requires a verified person on every request")
            person = OWNER
            session_id = DEFAULT_SESSION if session_id is None else session_id
        if not valid_session_id(session_id):
            raise PersonError(422, "Invalid session_id")
        self.binder.bind(session_id, person)
        return person, session_id

    # ---- state scopes ----
    def scope(self, person: Person, session_id: Optional[str] = None):
        """That person's isolated state. Raises PersonError(410) if they were just erased."""
        if person.is_owner:
            raise ValueError("The owner uses the engine's own state, not a person scope")
        from core.person_scope import PersonScope
        with self._lock:
            if person.id in self._tombstones:
                raise PersonError(410, "This person's data was erased")
            sc = self._scopes.get(person.id)
            if sc is None:
                self.store.touch(person.id)
                sc = PersonScope(person, self.store.path(person.id), self.engine)
                self._scopes[person.id] = sc
                self._evict()
            else:
                self._scopes.move_to_end(person.id)
            return sc

    def loaded(self):
        with self._lock:
            return list(self._scopes.values())

    def _evict(self):
        limit = max(1, int(self.config()["max_loaded"]))
        while len(self._scopes) > limit:
            _, old = self._scopes.popitem(last=False)
            try:
                old.close()
            except Exception as e:
                print(f"[People] closing {old.person.log_id} failed: {e!r}")

    def mood_mode(self, person: Person) -> str:
        """"global" (shares Kaki's mood) or "reset_per_conversation" (a fresh calm mood per conversation).
        The owner always shares Kaki's mood: that continuity is the personal-assistant feature. For
        everyone else the default ("auto") resets, so one angry caller can't colour the next one."""
        if person.is_owner:
            return "global"
        return "global" if self.config()["mood"] == "global" else "reset_per_conversation"

    def person_for_session(self, session_id: str) -> Person:
        return self.binder.person_for(session_id)

    def close(self):
        with self._lock:
            scopes, self._scopes = list(self._scopes.values()), OrderedDict()
        for sc in scopes:
            try:
                sc.close()
            except Exception as e:
                print(f"[People] closing {sc.person.log_id} failed: {e!r}")

    # ---- privacy ----
    def forget(self, person_id: str) -> dict:
        """Erase everything Kaki holds about this person: memory, reminders, bond, self-model, any
        pending notifications and the CRM sessions Kaki keeps for them. Idempotent."""
        if person_id == OWNER_ID:
            raise PersonError(400, "The owner's data is not erased through this endpoint")
        if not isinstance(person_id, str) or not PERSON_ID_RE.match(person_id):
            raise PersonError(422, "Invalid person_id")
        with self._lock:
            self._tombstones[person_id] = time.time()
            sc = self._scopes.pop(person_id, None)
        if sc is not None:
            sc.discard()                  # stop writers first, so nothing re-creates files after erase
        brain = getattr(self.engine, "brain", None)
        if brain is not None and hasattr(brain, "forget_person"):
            try:
                brain.forget_person(person_id)
            except Exception as e:
                print(f"[People] brain cleanup for {person_id[:10]} failed: {e!r}")
        removed = self.store.erase(person_id)
        print(f"[People] erased {person_id[:10]} ({'files removed' if removed else 'nothing on disk'})")
        return {"erased": True, "had_data": bool(removed or sc is not None)}

    def clear_tombstone(self, person_id: str):
        with self._lock:
            self._tombstones.pop(person_id, None)

    def sweep_retention(self, now: Optional[float] = None) -> list:
        """Erase people not seen for `retention_days` (0 = keep until asked). Cheap; runs on the tick."""
        days = float(self.config().get("retention_days") or 0)
        now = time.time() if now is None else now
        if days <= 0 or now - self._last_sweep < 3600:
            return []
        self._last_sweep = now
        gone = []
        for pid in self.store.known_ids():
            seen = self.store.last_seen(pid)
            if seen and now - seen > days * 86400:
                self.forget(pid)
                self.clear_tombstone(pid)
                gone.append(pid)
        return gone

    def collect_due(self, now: Optional[float] = None) -> int:
        """Fire due reminders of loaded people into THEIR notification queue (never the owner's)."""
        count = 0
        for sc in self.loaded():
            try:
                count += sc.collect_due(now)
            except Exception as e:
                print(f"[People] reminders for {sc.person.log_id} failed: {e!r}")
        return count
