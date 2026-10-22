"""
Kaki's skill library: tools she builds for herself, kept because she can SEE that they worked.

When a script Kaki wrote (core/subagents.py, the run_python_task tool) runs and she can confirm it
did its job, she saves it as a named skill: description, input schema, code, a quick self-test,
where it came from, how often it worked and failed, when it was last used. The next request that
fits runs the saved skill directly as a tool: no code-writing model call. A skill that stops
working can be patched (a new version; every old version stays in the history) and is rolled back
automatically if the patch turns out worse. Recurring jobs run saved skills straight from the
scheduler, without waking any language model unless the output needs judgment.

    kit = SkillKit(agent, path=..., registry=lambda: registry, inner=lambda: inner_life)
    kit.tools()                                  # skills_* tools plus one skill_<name> tool per skill
    kit.learner.consider(task, code, result)     # after a script ran: keep it if it can be verified
    kit.scheduler.tick()                         # from the engine's background tick

VERIFICATION, NOT APPROVAL, decides whether a skill is kept. Kaki confirms a run from her own senses:

    exit code            the script finished cleanly (no timeout, no traceback)
    output check         it produced output (or files) shaped like the output she expects
    self-test            run again in a throwaway sandbox (nothing copied out), it gives the same shape
    read-back            for anything that acts on the world, she reads the state back afterwards with
                         her own read-only tools (a Home Assistant entity, a calendar, an MQTT or ROS
                         topic) and compares it with what the action should have produced

If those confirm it, the skill is kept without asking anybody. A script that reaches outside the
sandbox (network, e-mail, devices) is only confirmed by a read-back: repeating it as a "test" would
repeat the action. If she has no way to confirm (no sensor, no read-back, nothing to check), and only
then, she asks the person (the ordinary pending-approval queue: approving "skills_keep" is the
answer). If a check fails, nothing is saved. Every run records how it was verified.

This does NOT change the approval gate. Running code and acting on the physical world still wait for
the person (tools/registry.py ApprovalGate and its auto_approve rules, e.g. "skill_*"); a saved skill
is just code Kaki has already seen work. Skills are the owner's: callers (core/people.py) can neither
create nor run them, and a scheduled job only runs the exact version the person approved.
"""

import ast
import difflib
import hashlib
import json
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Dict, List, Optional

from core.people import current_scope
from core.subagents import SkillError
from tools.registry import Tool, ToolError, ToolResult, validate_args

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
NAME_RE = re.compile(r"^[a-z][a-z0-9_]{2,39}$")
MAX_SKILLS = 200
MAX_HISTORY = 20
MAX_RUNS = 20
MAX_CODE_CHARS = 20000
MATCH_THRESHOLD = 0.55               # token overlap (Dice) for a request to count as "this skill"
CANDIDATE_TTL_S = 7 * 24 * 3600      # an unconfirmed candidate is forgotten after this
DEFAULT_GEN_TOKENS = 800.0           # what writing a fresh script usually costs, if unknown
CREDIT_EVERY_S = 3600.0              # one frugality credit per skill per hour (no farming by repetition)
ROLLBACK_TOLERANCE = 0.15
MIN_JOB_MINUTES = 5

# Imports that mean the script acts outside its sandbox: repeating it as a "test" would repeat the action.
_EXTERNAL_MODULES = {"requests", "urllib", "urllib3", "http", "httpx", "aiohttp", "socket", "ssl", "smtplib",
                     "ftplib", "telnetlib", "paho", "email_sender", "websocket", "websockets", "imaplib", "poplib"}

_STOP = set("""a an the and or but if then so to of in on at for with from by about into over after before is are was
were be been am do does did have has had i you he she it we they me my your this that these those what which who when
where why how can could would should will please just really very also too not no yes ok kaki some any all more most
make made get got run use using need want show tell give let""".split())


def default_path() -> str:
    return os.environ.get("KAKI_SKILLS_PATH") or os.path.join(_ROOT, "data", "skills.json")


def code_hash(code: str) -> str:
    return hashlib.sha256((code or "").encode("utf-8")).hexdigest()[:16]


def tokens_of(text: str) -> set:
    return {w for w in re.findall(r"[^\W\d_]{3,}", (text or "").lower()) if w not in _STOP}


def slugify(text: str, taken=()) -> str:
    words = [w for w in re.findall(r"[a-z]{3,}", (text or "").lower()) if w not in _STOP][:4]
    base = "_".join(words) or "skill"
    base = ("s_" + base if not base[0].isalpha() else base)[:34].rstrip("_")
    if len(base) < 3:
        base = "skill"
    name, n = base, 2
    while name in taken:
        name = f"{base}_{n}"
        n += 1
    return name


def is_owner_context() -> bool:
    """Skills belong to the owner: false while a caller's turn (core/people.py) is being answered."""
    return current_scope.get() is None


# ---------------------------------------------------------------------------------------------
# What a script reads from ARGS becomes its input schema; what it printed becomes its output check.
# ---------------------------------------------------------------------------------------------

_PY_TYPES = {str: "string", bool: "boolean", int: "integer", float: "number", list: "array", dict: "object"}


def infer_input_schema(code: str) -> dict:
    """ARGS['x'] is a required input, ARGS.get('x', default) an optional one (typed by its default)."""
    props: Dict[str, dict] = {}
    required: List[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {"type": "object", "properties": {}}
    for node in ast.walk(tree):
        if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == "ARGS"
                and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str)):
            key = node.slice.value
            props.setdefault(key, {})
            if key not in required:
                required.append(key)
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get"
              and isinstance(node.func.value, ast.Name) and node.func.value.id == "ARGS" and node.args
              and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)):
            key = node.args[0].value
            prop = props.setdefault(key, {})
            if len(node.args) > 1 and isinstance(node.args[1], ast.Constant):
                kind = _PY_TYPES.get(type(node.args[1].value))
                if kind and "type" not in prop:
                    prop["type"] = kind
                if kind in ("integer", "number"):
                    prop["type"] = "number" if kind == "number" or prop.get("type") == "number" else "integer"
    schema = {"type": "object", "properties": props}
    if required:
        schema["required"] = required
    return schema


def reaches_outside(code: str) -> bool:
    """True when the script imports something that acts outside the sandbox (network, e-mail, devices)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(a.name.split(".")[0] in _EXTERNAL_MODULES for a in node.names):
                return True
        elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] in _EXTERNAL_MODULES:
            return True
    return False


def output_signature(text: str) -> List[str]:
    """The words of an output (numbers and short tokens ignored): its shape, stable across runs."""
    return sorted({w for w in re.findall(r"[^\W\d_]{3,}", (text or "").lower())})[:60]


def signature_matches(expected: List[str], text: str, floor: float = 0.5) -> bool:
    exp = set(expected or [])
    if not exp:
        return bool((text or "").strip())
    got = set(output_signature(text))
    return len(exp & got) / len(exp) >= floor


# ---------------------------------------------------------------------------------------------
# The skill record
# ---------------------------------------------------------------------------------------------

@dataclass
class Skill:
    name: str
    description: str
    code: str
    input_schema: dict = field(default_factory=lambda: {"type": "object", "properties": {}})
    self_test: dict = field(default_factory=dict)      # {"signature": [...], "contains": [...], "nonempty": True}
    verify: Optional[dict] = None                      # read-back: {"tool", "arguments", "expect"}
    provenance: dict = field(default_factory=dict)
    version: int = 1
    successes: int = 0
    failures: int = 0
    unverified: int = 0
    created: float = 0.0
    updated: float = 0.0
    last_used: float = 0.0
    last_credit: float = 0.0
    gen_tokens: float = DEFAULT_GEN_TOKENS
    external: bool = False
    status: str = "active"                              # active | retired
    patched: bool = False                               # this version came from a patch (rollback watches it)
    baseline: Optional[float] = None                    # success rate of the version it replaced
    restored_from: int = 0
    requests: List[str] = field(default_factory=list)   # phrasings that led to / used this skill
    history: List[dict] = field(default_factory=list)   # every earlier version, never deleted by a patch
    runs: List[dict] = field(default_factory=list)      # recent runs and how each was verified
    last_failure: dict = field(default_factory=dict)    # {"detail", "args"} of the latest failed run

    @property
    def code_hash(self) -> str:
        return code_hash(self.code)

    @property
    def rate(self) -> Optional[float]:
        total = self.successes + self.failures
        return self.successes / total if total else None

    def match_tokens(self) -> set:
        return tokens_of(" ".join([self.name.replace("_", " "), self.description] + self.requests[-5:]))

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, d: dict) -> "Skill":
        known = {k: v for k, v in (d or {}).items() if k in cls.__dataclass_fields__}
        return cls(**known)

    def public(self) -> dict:
        return {"name": self.name, "description": self.description, "version": self.version,
                "successes": self.successes, "failures": self.failures, "unverified": self.unverified,
                "last_used": self.last_used, "status": self.status, "external": self.external,
                "verified_by": (self.runs[-1].get("methods") if self.runs else []),
                "provenance": dict(self.provenance)}


@dataclass
class SkillJob:
    id: str
    skill: str
    args: dict = field(default_factory=dict)
    every_minutes: int = 0
    daily_at: str = ""                                  # "HH:MM", local time
    wake: str = "never"                                 # never | on_failure | on_alert | always
    alert_regex: str = ""
    approved_hash: str = ""
    approved_version: int = 0
    created: float = 0.0
    last_run: float = 0.0
    last_status: str = ""
    last_detail: str = ""
    enabled: bool = True
    needs_reapproval: bool = False
    deferred: bool = False

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, d: dict) -> "SkillJob":
        return cls(**{k: v for k, v in (d or {}).items() if k in cls.__dataclass_fields__})


# ---------------------------------------------------------------------------------------------
# The library: skills, unconfirmed candidates and scheduled jobs, in one small JSON file
# ---------------------------------------------------------------------------------------------

class SkillLibrary:
    def __init__(self, path: Optional[str] = None, clock: Callable[[], float] = time.time, autosave: bool = True):
        self.path, self.clock, self.autosave = path or default_path(), clock, autosave
        self._lock = threading.RLock()
        self._skills: Dict[str, Skill] = {}
        self._candidates: Dict[str, dict] = {}          # id -> {"skill": dict, "created": ts, "reason": str}
        self._jobs: Dict[str, SkillJob] = {}
        self.listeners: List[Callable[[], None]] = []
        self._load()

    # ---- ownership ----
    @staticmethod
    def _owner_only(action: str):
        if not is_owner_context():
            raise SkillError(f"Skills belong to the owner; callers can't {action}.")

    # ---- persistence ----
    def _load(self):
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except FileNotFoundError:
            return
        except (OSError, ValueError) as e:
            print(f"[Skills] ignoring unreadable {self.path}: {e!r}")
            return
        for name, d in (data.get("skills") or {}).items():
            try:
                self._skills[name] = Skill.from_dict(d)
            except TypeError:
                continue
        self._candidates = {k: v for k, v in (data.get("candidates") or {}).items() if isinstance(v, dict)}
        for jid, d in (data.get("jobs") or {}).items():
            try:
                self._jobs[jid] = SkillJob.from_dict(d)
            except TypeError:
                continue

    def _save(self):
        if not self.autosave:
            return
        data = {"version": 1, "skills": {n: s.to_dict() for n, s in self._skills.items()},
                "candidates": self._candidates, "jobs": {j: x.to_dict() for j, x in self._jobs.items()}}
        try:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=1, ensure_ascii=False, default=str)
            os.replace(tmp, self.path)
        except OSError as e:
            print(f"[Skills] save failed: {e!r}")

    def _changed(self):
        self._save()
        for cb in list(self.listeners):
            try:
                cb()
            except Exception as e:
                print(f"[Skills] listener failed: {e!r}")

    # ---- reading ----
    def names(self) -> List[str]:
        with self._lock:
            return list(self._skills)

    def get(self, name: str) -> Optional[Skill]:
        if not is_owner_context():
            return None
        with self._lock:
            return self._skills.get(str(name))

    def list(self, include_retired: bool = False) -> List[Skill]:
        if not is_owner_context():
            return []
        with self._lock:
            return [s for s in self._skills.values() if include_retired or s.status == "active"]

    def find(self, task: str) -> Optional[Skill]:
        """The saved skill a request is about, by wording overlap. None when nothing fits well enough."""
        want = tokens_of(task)
        if len(want) < 2:
            return None
        best, best_score = None, 0.0
        for s in self.list():
            have = s.match_tokens()
            shared = want & have
            if len(shared) < 2:
                continue
            score = 2 * len(shared) / (len(want) + len(have))
            score += 0.02 * min(5, s.successes) - 0.05 * min(4, s.failures)       # proven skills win ties
            if score > best_score:
                best, best_score = s, score
        return best if best is not None and best_score >= MATCH_THRESHOLD else None

    def unique_name(self, task: str) -> str:
        with self._lock:
            return slugify(task, taken=set(self._skills))

    # ---- writing skills ----
    def add(self, skill: Skill) -> Skill:
        self._owner_only("create skills")
        if not NAME_RE.match(skill.name):
            raise SkillError(f"'{skill.name}' isn't a valid skill name.")
        if len(skill.code) > MAX_CODE_CHARS:
            raise SkillError("That script is too long to keep as a skill.")
        with self._lock:
            if skill.name in self._skills and self._skills[skill.name].status == "active":
                raise SkillError(f"A skill called '{skill.name}' already exists.")
            if len([s for s in self._skills.values() if s.status == "active"]) >= MAX_SKILLS:
                raise SkillError("The skill library is full. Retire a skill first.")
            now = self.clock()
            skill.created = skill.created or now
            skill.updated = now
            self._skills[skill.name] = skill
        self._changed()
        return skill

    def retire(self, name: str) -> bool:
        self._owner_only("retire skills")
        with self._lock:
            s = self._skills.get(name)
            if s is None or s.status == "retired":
                return False
            s.status = "retired"
            s.updated = self.clock()
            for j in self._jobs.values():
                if j.skill == name:
                    j.enabled = False
        self._changed()
        return True

    def record_run(self, name: str, status: str, methods: List[str], detail: str = "", scheduled: bool = False,
                   args: Optional[dict] = None) -> Optional[Skill]:
        """One run finished: counts, last used and how it was verified. status: verified|failed|unverifiable."""
        self._owner_only("run skills")
        with self._lock:
            s = self._skills.get(name)
            if s is None:
                return None
            now = self.clock()
            s.last_used = now
            if status == "verified":
                s.successes += 1
            elif status == "failed":
                s.failures += 1
                s.last_failure = {"detail": (detail or "")[:1500], "args": dict(args or {}), "at": now}
            else:
                s.unverified += 1
            s.runs = (s.runs + [{"at": now, "status": status, "methods": list(methods), "version": s.version,
                                 "scheduled": bool(scheduled), "detail": (detail or "")[:200]}])[-MAX_RUNS:]
        self._changed()
        return s

    def credit_due(self, name: str) -> bool:
        """At most one frugality credit per skill per CREDIT_EVERY_S."""
        with self._lock:
            s = self._skills.get(name)
            now = self.clock()
            if s is None or now - s.last_credit < CREDIT_EVERY_S:
                return False
            s.last_credit = now
            return True

    # ---- versions ----
    def _snapshot(self, s: Skill, outcome: str, reason: str) -> dict:
        return {"version": s.version, "code": s.code, "description": s.description, "input_schema": s.input_schema,
                "self_test": s.self_test, "verify": s.verify, "successes": s.successes, "failures": s.failures,
                "retired_at": self.clock(), "outcome": outcome, "reason": reason[:300]}

    def _next_version(self, s: Skill) -> int:
        return max([s.version] + [h.get("version", 0) for h in s.history]) + 1

    def patch(self, name: str, new_code: str, reason: str, self_test: Optional[dict] = None,
              gen_tokens: float = 0.0) -> Skill:
        """A new version. The old one goes to the history with its record; the new one starts at zero and is
        watched: if it does worse than what it replaced, maybe_rollback() puts the old code back."""
        self._owner_only("patch skills")
        with self._lock:
            s = self._skills.get(name)
            if s is None or s.status != "active":
                raise SkillError(f"There is no active skill called '{name}'.")
            if len(new_code) > MAX_CODE_CHARS:
                raise SkillError("That patch is too long.")
            prev_rate = s.rate if (s.successes + s.failures) >= 2 else None
            s.history = (s.history + [self._snapshot(s, "superseded", reason)])[-MAX_HISTORY:]
            s.version = self._next_version(s)
            s.code = new_code
            s.input_schema = infer_input_schema(new_code)
            if self_test is not None:
                s.self_test = self_test
            s.external = reaches_outside(new_code)
            s.successes = s.failures = s.unverified = 0
            s.baseline, s.patched, s.restored_from = prev_rate, True, 0
            s.last_failure = {}
            if gen_tokens:
                s.gen_tokens = float(gen_tokens)
            s.updated = self.clock()
        self._changed()
        return s

    def rollback(self, name: str, to_version: Optional[int] = None, reason: str = "rolled back") -> Skill:
        """Put an earlier version's code back (as a NEW version number: nothing is ever erased)."""
        self._owner_only("roll skills back")
        with self._lock:
            s = self._skills.get(name)
            if s is None:
                raise SkillError(f"There is no skill called '{name}'.")
            candidates = [h for h in s.history if h.get("code") != s.code]
            if to_version is not None:
                candidates = [h for h in candidates if h.get("version") == to_version]
            if not candidates:
                raise SkillError("There is no earlier version to go back to.")
            target = candidates[-1]
            s.history = (s.history + [self._snapshot(s, "rolled_back", reason)])[-MAX_HISTORY:]
            s.restored_from = int(target.get("version", 0))
            s.version = self._next_version(s)
            s.code = target["code"]
            s.description = target.get("description", s.description)
            s.input_schema = target.get("input_schema") or infer_input_schema(s.code)
            s.self_test = target.get("self_test") or s.self_test
            s.verify = target.get("verify", s.verify)
            s.external = reaches_outside(s.code)
            s.successes, s.failures, s.unverified = int(target.get("successes", 0)), int(target.get("failures", 0)), 0
            s.baseline, s.patched = None, False
            s.updated = self.clock()
        self._changed()
        return s

    def maybe_rollback(self, name: str) -> Optional[Skill]:
        """After a run of a patched version: if it is doing worse than the version it replaced, undo the patch."""
        with self._lock:
            s = self._skills.get(name)
            if s is None or not s.patched or not s.history:
                return None
            total = s.successes + s.failures
            if total < 2:
                return None
            worse = (s.successes == 0) if s.baseline is None else (s.rate < s.baseline - ROLLBACK_TOLERANCE)
            if not worse:
                return None
            version = s.version
        return self.rollback(name, reason=f"version {version} did worse than the one before it")

    # ---- candidates (waiting for the person, only when nothing could confirm them) ----
    def add_candidate(self, skill: Skill, reason: str) -> str:
        self._owner_only("create skills")
        with self._lock:
            now = self.clock()
            self._candidates = {k: v for k, v in self._candidates.items() if now - v.get("created", 0) < CANDIDATE_TTL_S}
            cid = uuid.uuid4().hex[:8]
            self._candidates[cid] = {"skill": skill.to_dict(), "created": now, "reason": reason}
        self._changed()
        return cid

    def candidates(self) -> Dict[str, dict]:
        if not is_owner_context():
            return {}
        with self._lock:
            return dict(self._candidates)

    def keep_candidate(self, cid: str, how: str = "user_confirmed") -> Skill:
        self._owner_only("create skills")
        with self._lock:
            entry = self._candidates.pop(cid, None)
        if entry is None:
            raise SkillError("That skill candidate has expired or was already handled.")
        skill = Skill.from_dict(entry["skill"])
        skill.runs = (skill.runs + [{"at": self.clock(), "status": "verified", "methods": [how], "version": skill.version,
                                     "scheduled": False, "detail": "kept after the person confirmed it"}])[-MAX_RUNS:]
        return self.add(skill)

    def drop_candidate(self, cid: str) -> bool:
        with self._lock:
            gone = self._candidates.pop(cid, None) is not None
        if gone:
            self._changed()
        return gone

    # ---- jobs ----
    def add_job(self, job: SkillJob) -> SkillJob:
        self._owner_only("schedule skills")
        with self._lock:
            self._jobs[job.id] = job
        self._changed()
        return job

    def jobs(self) -> List[SkillJob]:
        with self._lock:
            return list(self._jobs.values())

    def remove_job(self, job_id: str) -> bool:
        self._owner_only("schedule skills")
        with self._lock:
            gone = self._jobs.pop(job_id, None) is not None
        if gone:
            self._changed()
        return gone

    def save(self):
        self._save()


# ---------------------------------------------------------------------------------------------
# Verification: Kaki's own senses
# ---------------------------------------------------------------------------------------------

@dataclass
class Verdict:
    status: str                                   # verified | failed | unverifiable
    methods: List[str] = field(default_factory=list)
    detail: str = ""

    @property
    def verified(self) -> bool:
        return self.status == "verified"

    @property
    def failed(self) -> bool:
        return self.status == "failed"

    def how(self) -> str:
        return ", ".join(self.methods) or "nothing"


def _dig(value, path: str):
    for part in path.split("."):
        if isinstance(value, dict) and part in value:
            value = value[part]
        else:
            return None
    return value


def _placeholders(value, args: dict):
    """'$name' in a read-back spec means the run's own argument 'name'."""
    if isinstance(value, str) and value.startswith("$") and value[1:] in args:
        return args[value[1:]]
    if isinstance(value, dict):
        return {k: _placeholders(v, args) for k, v in value.items()}
    if isinstance(value, list):
        return [_placeholders(v, args) for v in value]
    return value


def _same(got, want) -> bool:
    if isinstance(want, bool) or isinstance(got, bool):
        return str(got).lower() == str(want).lower()
    if isinstance(want, (int, float)) and not isinstance(want, bool):
        try:
            return abs(float(got) - float(want)) < 1e-6
        except (TypeError, ValueError):
            return False
    return str(got).strip().lower() == str(want).strip().lower()


class Verifier:
    """Decides, from what Kaki can observe, whether a run did its job."""

    def __init__(self, registry: Callable[[], object] = lambda: None, sleep: Callable[[float], None] = time.sleep,
                 attempts: int = 3, delay: float = 0.6):
        self.registry, self.sleep, self.attempts, self.delay = registry, sleep, max(1, attempts), delay

    # ---- read-back through a read-only tool ----
    def readback(self, spec: Optional[dict], args: Optional[dict] = None) -> tuple:
        """-> ("ok" | "mismatch" | "unavailable", detail). Needs a registered, read-only tool."""
        if not spec or not isinstance(spec, dict) or not spec.get("tool"):
            return "unavailable", "no read-back was specified"
        registry = self.registry()
        tool = registry.get(spec["tool"]) if registry is not None else None
        if tool is None:
            return "unavailable", f"the tool '{spec['tool']}' isn't available"
        if tool.requires_approval:
            return "unavailable", f"'{spec['tool']}' changes things, so it can't be used to look"
        args = args or {}
        arguments = _placeholders(spec.get("arguments") or {}, args)
        expect = _placeholders(spec.get("expect") or {}, args)
        last = ""
        for attempt in range(self.attempts):
            res = registry.execute({"name": spec["tool"], "arguments": arguments})
            if not res.ok:
                last = res.content[:200]
                if attempt + 1 < self.attempts:
                    self.sleep(self.delay)
                    continue
                return "unavailable", f"couldn't read it back: {last}"
            try:
                data = json.loads(res.content)
            except ValueError:
                data = res.content
            problems = []
            for path, want in expect.items():
                if path == "contains":
                    if str(want).lower() not in str(res.content).lower():
                        problems.append(f"expected to find '{want}'")
                    continue
                got = _dig(data, path) if isinstance(data, dict) else None
                if got is None or not _same(got, want):
                    problems.append(f"{path} is {got!r}, expected {want!r}")
            if not problems:
                return "ok", f"{spec['tool']} shows {expect}" if expect else f"{spec['tool']} answered"
            last = "; ".join(problems)
            if attempt + 1 < self.attempts:
                self.sleep(self.delay)             # devices can take a moment to report their new state
        return "mismatch", last

    # ---- a run ----
    def check_run(self, skill: Skill, result, args: Optional[dict] = None,
                  rerun: Optional[Callable[[], object]] = None) -> Verdict:
        """
        result: a core.sandbox.SandboxResult. rerun: when given (a new skill, or a patch), runs the same
        script again in a throwaway sandbox for the self-test.
        """
        methods: List[str] = []
        if getattr(result, "refused", ""):
            return Verdict("failed", ["exit_code"], f"it didn't run: {result.refused}")
        if getattr(result, "timed_out", False):
            return Verdict("failed", ["exit_code"], "it timed out")
        if result.returncode not in (0, None):
            return Verdict("failed", ["exit_code"], f"it exited with code {result.returncode}: "
                                                    f"{(result.stderr or '').strip()[-300:]}")
        if "Traceback (most recent call last)" in (result.stderr or ""):
            return Verdict("failed", ["exit_code"], (result.stderr or "").strip()[-300:])
        methods.append("exit_code")

        text = (result.stdout or "").strip()
        files = tuple(getattr(result, "outputs", ()) or ())
        has_output = bool(text or files)
        test = skill.self_test or {}
        contains = [str(c) for c in (test.get("contains") or [])]
        if contains:
            missing = [c for c in contains if c.lower() not in text.lower()]
            if missing:
                return Verdict("failed", methods, f"the output should mention {missing[0]!r} and doesn't")
            methods.append("output_check")
        elif has_output:
            if text and test.get("signature") and not signature_matches(test["signature"], text):
                return Verdict("failed", methods, "the output doesn't look like what this skill produces")
            methods.append("output_check")

        readback_ok = False
        if skill.verify:
            state, detail = self.readback(skill.verify, args)
            if state == "mismatch":
                return Verdict("failed", methods, f"I looked afterwards and it isn't right: {detail}")
            if state == "ok":
                methods.append(f"readback:{skill.verify.get('tool')}")
                readback_ok = True

        self_tested = False
        if rerun is not None and not skill.external and has_output:
            try:
                again = rerun()
            except SkillError as e:
                return Verdict("failed", methods, f"the self-test couldn't run: {e}")
            second = self.check_run(Skill(name=skill.name, description="", code=skill.code,
                                          self_test={"signature": output_signature(text), "contains": contains}),
                                    again, args)
            if second.failed:
                return Verdict("failed", methods, f"the self-test didn't pass: {second.detail}")
            if second.verified:
                methods.append("self_test")
                self_tested = True

        if readback_ok:
            return Verdict("verified", methods, "read back and matched")
        if skill.external:
            return Verdict("unverifiable", methods,
                           "it acts outside the sandbox and I have no way to look at the result afterwards")
        if not has_output:
            return Verdict("unverifiable", methods, "it printed nothing and wrote nothing, so there's nothing to check")
        if rerun is not None and not self_tested:
            return Verdict("unverifiable", methods, "I couldn't repeat it to check it")
        return Verdict("verified", methods, "exit code, output and self-test agree" if self_tested
                       else "it ran cleanly and its output looks right")


# ---------------------------------------------------------------------------------------------
# Running a saved skill
# ---------------------------------------------------------------------------------------------

@dataclass
class SkillRun:
    skill: str
    verdict: Verdict
    output: str
    version: int
    rolled_back_to: int = 0

    @property
    def ok(self) -> bool:
        return not self.verdict.failed


class SkillRunner:
    def __init__(self, library: SkillLibrary, agent, verifier: Verifier, inner: Callable[[], object] = lambda: None):
        self.library, self.agent, self.verifier, self.inner = library, agent, verifier, inner

    def run(self, skill: Skill, args: Optional[dict] = None, scheduled: bool = False) -> SkillRun:
        """Run a saved skill in the sandbox (no code-writing model call) and verify it."""
        args = dict(args or {})
        problem = validate_args(skill.input_schema, args)
        if problem:
            raise SkillError(f"Bad inputs for skill '{skill.name}': {problem}")
        version = skill.version
        try:
            result = self.agent.run_code_result(skill.code, args)
        except SkillError as e:
            verdict, output = Verdict("failed", [], str(e)), str(e)
        else:
            verdict, output = self.verifier.check_run(skill, result, args), result.as_text()
        updated = self.library.record_run(skill.name, verdict.status, verdict.methods, verdict.detail,
                                          scheduled=scheduled, args=args)
        run = SkillRun(skill.name, verdict, output, version)
        if updated is not None:
            undone = self.library.maybe_rollback(skill.name)
            if undone is not None:
                run.rolled_back_to = undone.restored_from
        if verdict.verified and not scheduled:
            self._credit_reuse(skill)
        return run

    def _credit_reuse(self, skill: Skill):
        """Reusing a skill that worked spared a code-writing call: frugality, rewarded once an hour per skill."""
        inner = self.inner()
        if inner is None or not self.library.credit_due(skill.name):
            return
        try:
            inner.on_skill_reuse(skill.gen_tokens or DEFAULT_GEN_TOKENS)
        except Exception as e:
            print(f"[Skills] reuse credit failed: {e!r}")


# ---------------------------------------------------------------------------------------------
# Learning a skill from a script that just ran
# ---------------------------------------------------------------------------------------------

@dataclass
class LearnOutcome:
    kind: str        # saved | existing | not_saved | needs_confirmation | declined | off
    message: str
    skill: Optional[Skill] = None


class SkillLearner:
    def __init__(self, library: SkillLibrary, verifier: Verifier, agent, ask: Optional[Callable] = None,
                 enabled: bool = True):
        """ask(candidate_id, skill, reason) -> True (the person confirmed now), False (declined) or None
        (asked; the answer comes later through the skills_keep approval). Called ONLY when nothing could
        verify the script."""
        self.library, self.verifier, self.agent, self.ask, self.enabled = library, verifier, agent, ask, enabled

    def consider(self, task: str, code: str, result, args: Optional[dict] = None, verify: Optional[dict] = None,
                 expect_contains: Optional[List[str]] = None, name: Optional[str] = None) -> LearnOutcome:
        if not self.enabled:
            return LearnOutcome("off", "")
        if not is_owner_context():
            return LearnOutcome("not_saved", "")                    # callers never create skills
        args = dict(args or {})
        for s in self.library.list():
            if s.code == code:
                return LearnOutcome("existing", f"(Already saved as skill '{s.name}'.)", s)
        if getattr(result, "refused", "") or getattr(result, "timed_out", False) or result.returncode not in (0, None):
            return LearnOutcome("not_saved", "")
        text = (result.stdout or "").strip()
        skill = Skill(
            name=name if (name and NAME_RE.match(name) and name not in self.library.names()) else self.library.unique_name(task),
            description=" ".join(str(task or "").split())[:200] or "A saved script",
            code=code, input_schema=infer_input_schema(code),
            self_test={"signature": output_signature(text), "contains": [str(c)[:80] for c in (expect_contains or [])][:5],
                       "nonempty": True},
            verify=verify if isinstance(verify, dict) and verify.get("tool") else None,
            provenance={"origin": "generated", "request": str(task or "")[:300], "at": time.time(),
                        "sandbox": getattr(result, "backend", ""), "args": args},
            external=reaches_outside(code), requests=[str(task or "")[:200]],
            gen_tokens=float(getattr(self.agent, "last_draft_tokens", 0) or DEFAULT_GEN_TOKENS))

        def rerun():
            return self.agent.run_code_result(code, args, collect=False)

        verdict = self.verifier.check_run(skill, result, args, rerun=rerun)
        if verdict.failed:
            return LearnOutcome("not_saved", f"(Not saved as a skill: {verdict.detail}.)")
        if verdict.verified:
            skill.runs = [{"at": time.time(), "status": "verified", "methods": verdict.methods, "version": 1,
                           "scheduled": False, "detail": verdict.detail}]
            skill.successes = 1
            skill.last_used = time.time()
            self.library.add(skill)
            return LearnOutcome("saved", f"(Saved as skill '{skill.name}', confirmed by {verdict.how()}.)", skill)
        # Nothing could confirm it. Only now does she ask.
        cid = self.library.add_candidate(skill, verdict.detail)
        answer = self.ask(cid, skill, verdict.detail) if self.ask else None
        if answer is True:
            kept = self.library.keep_candidate(cid)
            return LearnOutcome("saved", f"(Saved as skill '{kept.name}' after you confirmed it.)", kept)
        if answer is False:
            self.library.drop_candidate(cid)
            return LearnOutcome("declined", "(Not saved as a skill.)")
        return LearnOutcome("needs_confirmation",
                            f"(I could not confirm that worked: {verdict.detail}. I've asked whether to keep it as a skill.)",
                            skill)


# ---------------------------------------------------------------------------------------------
# Scheduled jobs: saved skills on a timer, without waking a language model
# ---------------------------------------------------------------------------------------------

class SkillScheduler:
    def __init__(self, library: SkillLibrary, runner: SkillRunner, notify: Optional[Callable[[dict], None]] = None,
                 judge: Optional[Callable] = None, frugal: Callable[[], dict] = lambda: {},
                 clock: Callable[[], float] = time.time, max_per_tick: int = 2):
        """judge(job, skill, run) is the ONLY path that may involve a language model; it is called when the
        job's `wake` policy says the output needs judgment. Without it, nothing wakes anyone."""
        self.library, self.runner, self.notify, self.judge = library, runner, notify, judge
        self.frugal, self.clock, self.max_per_tick = frugal, clock, max_per_tick
        self._lock = threading.Lock()

    @staticmethod
    def _due(job: SkillJob, now: float) -> bool:
        if job.every_minutes:
            return now - (job.last_run or job.created) >= job.every_minutes * 60
        if job.daily_at:
            try:
                hh, mm = (int(x) for x in job.daily_at.split(":"))
            except ValueError:
                return False
            today = datetime.fromtimestamp(now).replace(hour=hh, minute=mm, second=0, microsecond=0).timestamp()
            return now >= today and job.last_run < today
        return False

    def _tell(self, kind: str, text: str, **extra):
        if self.notify:
            try:
                self.notify({"type": kind, "text": text, **extra})
            except Exception as e:
                print(f"[Skills] notify failed: {e!r}")

    def tick(self, now: Optional[float] = None) -> List[dict]:
        """Run the jobs that are due. -> a short record per job that ran (or was held back)."""
        if not self._lock.acquire(blocking=False):
            return []
        done: List[dict] = []
        try:
            now = self.clock() if now is None else now
            for job in self.library.jobs():
                if len([d for d in done if d.get("ran")]) >= self.max_per_tick:
                    break
                if not job.enabled or not self._due(job, now):
                    continue
                skill = self.library.get(job.skill)
                if skill is None or skill.status != "active":
                    job.enabled = False
                    job.last_status, job.last_detail = "stopped", "the skill is gone"
                    self.library.save()
                    continue
                if skill.code_hash != job.approved_hash:
                    if not job.needs_reapproval:
                        job.needs_reapproval = True
                        job.last_status = "needs_reapproval"
                        self.library.save()
                        self._tell("skill_alert", f"The skill '{skill.name}' changed since you approved scheduling it, so I "
                                                  "paused its job. Ask me to schedule it again if you're happy with it.",
                                   skill=skill.name)
                    done.append({"job": job.id, "ran": False, "held": "needs_reapproval"})
                    continue
                if job.wake != "never" and self.frugal().get("defer_background"):
                    job.deferred = True              # work that needs a model can wait until the budget recovers
                    done.append({"job": job.id, "ran": False, "held": "deferred"})
                    continue
                job.deferred = False
                try:
                    run = self.runner.run(skill, job.args, scheduled=True)
                except SkillError as e:
                    run = SkillRun(skill.name, Verdict("failed", [], str(e)), str(e), skill.version)
                job.last_run = now
                job.last_status = run.verdict.status
                job.last_detail = (run.verdict.detail or run.output)[:300]
                self.library.save()
                alert = bool(job.alert_regex) and bool(re.search(job.alert_regex, run.output or "", re.I))
                if not run.verdict.verified:
                    self._tell("skill_alert", f"Scheduled skill '{skill.name}' "
                                              f"{'failed' if run.verdict.failed else 'ran but I could not confirm it worked'}: "
                                              f"{run.verdict.detail}", skill=skill.name)
                needs_judgment = (job.wake == "always" or (job.wake == "on_failure" and not run.verdict.verified)
                                  or (job.wake == "on_alert" and (alert or not run.verdict.verified)))
                if needs_judgment and self.judge is not None:
                    try:
                        self.judge(job, skill, run)
                    except Exception as e:
                        print(f"[Skills] judging '{skill.name}' failed: {e!r}")
                done.append({"job": job.id, "ran": True, "status": run.verdict.status, "judged": needs_judgment})
            return done
        finally:
            self._lock.release()


# ---------------------------------------------------------------------------------------------
# The kit: everything the engine and the tool layer need
# ---------------------------------------------------------------------------------------------

def _diff(old: str, new: str) -> str:
    lines = list(difflib.unified_diff(old.splitlines(), new.splitlines(), "current", "patched", lineterm="", n=2))
    return "\n".join(lines)[:3000]


class SkillKit:
    def __init__(self, agent, path: Optional[str] = None, registry: Callable[[], object] = lambda: None,
                 inner: Callable[[], object] = lambda: None, ask: Optional[Callable] = None,
                 notify: Optional[Callable[[dict], None]] = None, judge: Optional[Callable] = None,
                 frugal: Callable[[], dict] = lambda: {}, max_tools: int = 24, enabled: bool = True,
                 clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep,
                 library: Optional[SkillLibrary] = None):
        self.agent, self.enabled, self.max_tools = agent, enabled, max(0, int(max_tools))
        self.library = library or SkillLibrary(path, clock)
        self.verifier = Verifier(registry, sleep)
        self.runner = SkillRunner(self.library, agent, self.verifier, inner)
        self.learner = SkillLearner(self.library, self.verifier, agent, ask, enabled)
        self.scheduler = SkillScheduler(self.library, self.runner, notify, judge, frugal, clock)
        self.clock = clock
        self.registry = registry

    # ---- running as a tool ----
    def run_tool(self, name: str, args: dict) -> ToolResult:
        skill = self.library.get(name)
        if skill is None or skill.status != "active":
            return ToolResult(False, f"There is no saved skill called '{name}'.")
        try:
            run = self.runner.run(skill, args)
        except SkillError as e:
            return ToolResult(False, str(e))
        tag = f"skill '{skill.name}' v{run.version}"
        if run.rolled_back_to:
            tag += f"; I also undid its last patch (back to the code of v{run.rolled_back_to})"
        if run.verdict.failed:
            return ToolResult(False, f"{run.output}\n[{tag} FAILED its check: {run.verdict.detail}. "
                                     f"skills_patch can try to repair it.]")
        if run.verdict.verified:
            return ToolResult(True, f"{run.output}\n[{tag}: confirmed by {run.verdict.how()}]")
        return ToolResult(True, f"{run.output}\n[{tag} ran, but I couldn't confirm it worked: {run.verdict.detail}]")

    def reusable_for(self, task: str) -> Optional[Skill]:
        return self.library.find(task) if self.enabled else None

    # ---- tools ----
    def skill_tool(self, skill: Skill) -> Tool:
        name = skill.name
        stats = f"v{skill.version}, worked {skill.successes}x" + (f", failed {skill.failures}x" if skill.failures else "")
        return Tool(
            f"skill_{name}",
            f"Saved skill ({stats}): {skill.description} Runs a script you already wrote and verified, in the "
            "sandbox. Prefer it to writing new code.",
            lambda a, n=name: self.run_tool(n, a),
            skill.input_schema if skill.input_schema.get("type") == "object" else {"type": "object", "properties": {}},
            requires_approval=True, approval_key=lambda a, n=name: n, source="skill",
            describe=lambda a, n=name: self._describe_run(n, a))

    def _describe_run(self, name: str, args: dict) -> str:
        s = self.library.get(name)
        if s is None:
            return f"Run saved skill {name}"
        shown = {k: v for k, v in (args or {}).items() if not str(k).startswith("_")}
        return (f"Run saved skill '{s.name}' (v{s.version}, worked {s.successes}x, failed {s.failures}x)"
                + (f" with {json.dumps(shown, default=str)[:300]}" if shown else "") + ":\n" + s.code[:1500])

    def dynamic_tools(self) -> List[Tool]:
        ranked = sorted(self.library.list(), key=lambda s: (s.last_used, s.successes), reverse=True)
        return [self.skill_tool(s) for s in ranked[:self.max_tools]]

    def sync(self, registry) -> None:
        """Make the registry offer exactly the skills the library holds now (called when it changes)."""
        registry.unregister_source("skill")
        if not self.enabled or not is_owner_context():
            return
        for t in self.dynamic_tools():
            try:
                registry.register(t, replace=True)
            except ValueError as e:
                print(f"[Skills] couldn't offer {t.name}: {e}")

    def tools(self) -> List[Tool]:
        if not self.enabled:
            return []
        return self.static_tools() + self.dynamic_tools()

    def static_tools(self) -> List[Tool]:
        lib = self.library

        def listing(args):
            skills = lib.list()
            if not skills:
                return "No saved skills yet. A script I write that I can confirm worked is saved automatically."
            lines = []
            for s in sorted(skills, key=lambda s: -s.last_used)[:50]:
                how = ",".join(s.runs[-1]["methods"]) if s.runs else "-"
                lines.append(f"skill_{s.name} v{s.version}: {s.description[:90]} (worked {s.successes}x, failed {s.failures}x"
                             f"{', unconfirmed ' + str(s.unverified) + 'x' if s.unverified else ''}; last check: {how})")
            pending = lib.candidates()
            if pending:
                lines.append(f"{len(pending)} script(s) wait for your OK to be kept (I couldn't confirm them myself).")
            return "\n".join(lines)

        def prepare_patch(args):
            s = lib.get(args["skill"])
            if s is None or s.status != "active":
                raise ToolError(f"There is no saved skill called '{args['skill']}'.")
            failure = (s.last_failure or {}).get("detail") or args.get("problem") or ""
            if not failure:
                raise ToolError("That skill hasn't failed, so there's nothing to patch.",
                                "Say what's wrong with 'problem' if you want it changed anyway.")
            try:
                patched = self.agent.draft_patch(s.description, s.code, failure)
            except SkillError as e:
                raise ToolError(str(e)) from None
            return {**args, "_code": patched, "_tokens": float(getattr(self.agent, "last_draft_tokens", 0) or 0)}

        def do_patch(args):
            s = lib.get(args["skill"])
            if s is None:
                raise ToolError("That skill is gone.")
            run_args = dict(args.get("args") or (s.last_failure or {}).get("args") or {})
            patched = args["_code"]
            candidate = Skill(name=s.name, description=s.description, code=patched, verify=s.verify,
                              self_test={"contains": (s.self_test or {}).get("contains", [])},
                              external=reaches_outside(patched), input_schema=infer_input_schema(patched))
            try:
                result = self.agent.run_code_result(patched, run_args, collect=False)
            except SkillError as e:
                raise ToolError(f"The patch can't run: {e}") from None
            text = (result.stdout or "").strip()
            candidate.self_test["signature"] = output_signature(text)

            def rerun():
                return self.agent.run_code_result(patched, run_args, collect=False)
            verdict = self.verifier.check_run(candidate, result, run_args, rerun=rerun)
            if not verdict.verified:
                return ToolResult(False, f"The patch didn't pass ({verdict.status}: {verdict.detail}), so skill "
                                         f"'{s.name}' stays at v{s.version}.")
            done = lib.patch(s.name, patched, reason=(s.last_failure or {}).get("detail", "")[:200] or "patched",
                             self_test=candidate.self_test, gen_tokens=args.get("_tokens") or 0)
            return (f"Patched skill '{done.name}' to v{done.version}, confirmed by {verdict.how()}. "
                    f"v{done.history[-1]['version']} is kept in its history, and I'll undo the patch if it does worse.")

        def rollback(args):
            s = lib.rollback(args["skill"], args.get("version"), reason="rolled back on request")
            return f"Skill '{s.name}' now runs the code of v{s.restored_from} again (as v{s.version}); nothing was erased."

        def retire(args):
            return "Retired." if lib.retire(args["skill"]) else "I couldn't find that skill."

        def keep(args):
            skill = lib.keep_candidate(args["candidate"])
            return f"Kept as skill '{skill.name}'."

        def schedule(args):
            s = lib.get(args["skill"])
            if s is None or s.status != "active":
                raise ToolError(f"There is no saved skill called '{args['skill']}'.")
            every, at = int(args.get("every_minutes") or 0), str(args.get("daily_at") or "").strip()
            if bool(every) == bool(at):
                raise ToolError("Give either every_minutes or daily_at (HH:MM), not both.")
            if every and not (MIN_JOB_MINUTES <= every <= 7 * 24 * 60):
                raise ToolError(f"Jobs can repeat from every {MIN_JOB_MINUTES} minutes to every 7 days.")
            if at and not re.match(r"^([01]?\d|2[0-3]):[0-5]\d$", at):
                raise ToolError("daily_at should look like 07:30.")
            run_args = dict(args.get("args") or {})
            problem = validate_args(s.input_schema, run_args)
            if problem:
                raise ToolError(f"Bad inputs for the skill: {problem}")
            regex = str(args.get("alert_regex") or "")[:200]
            if regex:
                try:
                    re.compile(regex)
                except re.error:
                    raise ToolError("alert_regex isn't a valid pattern.") from None
            job = SkillJob(id=uuid.uuid4().hex[:8], skill=s.name, args=run_args, every_minutes=every, daily_at=at,
                           wake=args.get("wake") or "never", alert_regex=regex, approved_hash=s.code_hash,
                           approved_version=s.version, created=self.clock(), last_run=self.clock() if every else 0.0)
            lib.add_job(job)
            return (f"Scheduled skill '{s.name}' v{s.version} "
                    + (f"every {every} minutes" if every else f"daily at {at}") + f" (job {job.id}). It runs in the sandbox "
                    + ("without waking me" if job.wake == "never" else f"and wakes me only {job.wake.replace('_', ' ')}") + ".")

        def unschedule(args):
            return "Job removed." if lib.remove_job(args["job"]) else "I couldn't find that job."

        def jobs(args):
            items = lib.jobs()
            if not items:
                return "No scheduled skill jobs."
            return "\n".join(f"{j.id}: skill_{j.skill} " + (f"every {j.every_minutes} min" if j.every_minutes else f"daily at {j.daily_at}")
                             + f" [{'paused: needs re-approval' if j.needs_reapproval else ('on' if j.enabled else 'off')}]"
                             + (f" last: {j.last_status}" if j.last_status else "") for j in items)

        skill_name = {"type": "string", "description": "The skill's name, without the skill_ prefix"}
        return [
            Tool("skills_list", "List your saved skills with how often each worked and how the last run was checked.",
                 listing, {"type": "object", "properties": {}}, requires_approval=False, source="skills"),
            Tool("skills_patch", "Repair a saved skill that just failed. Writes a patch, shows it for approval, and "
                                 "installs it as a new version only if it passes the same checks. The old version stays in "
                                 "the history.", do_patch,
                 {"type": "object", "properties": {"skill": skill_name, "args": {"type": "object"},
                                                   "problem": {"type": "string"}}, "required": ["skill"]},
                 requires_approval=True, prepare=prepare_patch, source="skills", approval_key=lambda a: a.get("skill", ""),
                 describe=lambda a: (f"Patch saved skill '{a.get('skill')}' and run the patch once to check it. Change:\n"
                                     + _diff((lib.get(a.get('skill', '')).code if lib.get(a.get('skill', '')) else ""),
                                             a.get("_code", "")))),
            Tool("skills_rollback", "Put an earlier version of a skill back (as a new version; nothing is erased).",
                 rollback, {"type": "object", "properties": {"skill": skill_name, "version": {"type": "integer"}},
                            "required": ["skill"]}, requires_approval=False, source="skills"),
            Tool("skills_retire", "Stop using a saved skill (it stays in the file, with its history).", retire,
                 {"type": "object", "properties": {"skill": skill_name}, "required": ["skill"]},
                 requires_approval=True, source="skills", approval_key=lambda a: a.get("skill", ""),
                 describe=lambda a: f"Retire saved skill '{a.get('skill')}'"),
            Tool("skills_keep", "Keep a script as a skill. Only the person's approval does this: it is how they confirm "
                                "something you could not confirm yourself.", keep,
                 {"type": "object", "properties": {"candidate": {"type": "string"}}, "required": ["candidate"]},
                 requires_approval=True, source="skills",
                 describe=lambda a: self._describe_candidate(a.get("candidate", ""))),
            Tool("skills_schedule", "Run a saved skill on a timer (every N minutes or daily at HH:MM) straight from the "
                                    "scheduler, without waking a language model. wake: never (default), on_failure, "
                                    "on_alert (with alert_regex), always.", schedule,
                 {"type": "object", "properties": {
                     "skill": skill_name, "args": {"type": "object"}, "every_minutes": {"type": "integer"},
                     "daily_at": {"type": "string"}, "wake": {"type": "string",
                                                              "enum": ["never", "on_failure", "on_alert", "always"]},
                     "alert_regex": {"type": "string"}}, "required": ["skill"]},
                 requires_approval=True, source="skills", approval_key=lambda a: a.get("skill", ""),
                 describe=lambda a: self._describe_schedule(a)),
            Tool("skills_unschedule", "Remove a scheduled skill job by id.", unschedule,
                 {"type": "object", "properties": {"job": {"type": "string"}}, "required": ["job"]},
                 requires_approval=False, source="skills"),
            Tool("skills_jobs", "List scheduled skill jobs.", jobs, {"type": "object", "properties": {}},
                 requires_approval=False, source="skills"),
        ]

    def _describe_candidate(self, cid: str) -> str:
        entry = self.library.candidates().get(cid)
        if not entry:
            return f"Keep skill candidate {cid} (it may have expired)"
        s = entry["skill"]
        return (f"Keep this script as a reusable skill '{s['name']}'? It ran, but I couldn't confirm it did what you "
                f"wanted ({entry.get('reason', 'nothing to check')}).\n{s['code'][:1500]}")

    def _describe_schedule(self, a: dict) -> str:
        s = self.library.get(a.get("skill", ""))
        when = f"every {a.get('every_minutes')} minutes" if a.get("every_minutes") else f"daily at {a.get('daily_at')}"
        return (f"Run saved skill '{a.get('skill')}' {when}, unattended, in the sandbox"
                + (f" (v{s.version}; only this exact code runs, a patch pauses the job):\n{s.code[:1500]}" if s else ""))


def build_skill_kit(agent, config: Optional[dict] = None, **kwargs) -> SkillKit:
    """A SkillKit from Settings.tool_config()['skills'] ({"enabled", "path", "max_tools"})."""
    config = config or {}
    return SkillKit(agent, path=config.get("path") or None, enabled=bool(config.get("enabled", True)),
                    max_tools=config.get("max_tools", 24), **kwargs)
